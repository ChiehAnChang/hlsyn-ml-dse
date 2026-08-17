"""統一 HLSyn 的 MLflow 設定、寫入與查詢行為。

所有 notebook 經此模組使用同一 SQLite backend 與 artifact root，並以穩定 tags
查詢 final runs，避免依賴脆弱的執行順序或硬編碼 run ID。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd

from hlsyn.config import ProjectConfig


MODEL_FAMILY_TO_DISPLAY_NAME = {
    "DummyRegressor": "Dummy",
    "Ridge": "Ridge",
    "RandomForestRegressor": "Random Forest",
    "XGBRegressor": "XGBoost",
}
MLFLOW_SERVER_ARTIFACT_ROOT_ENV = "_MLFLOW_SERVER_ARTIFACT_ROOT"


def configure_mlflow(config: ProjectConfig, experiment_key: str):
    """Select the single configured backend and one named experiment."""
    config.mlflow_database.parent.mkdir(parents=True, exist_ok=True)
    artifact_root = config.mlflow_artifact_root
    artifact_root.mkdir(parents=True, exist_ok=True)

    expected_artifact_location = artifact_root.as_uri()
    # SQLite store 初始化時會自動建立 Default experiment；先指定其 canonical root，
    # 否則 MLflow 會依目前工作目錄另外建立 notebooks/mlruns/0。
    os.environ[MLFLOW_SERVER_ARTIFACT_ROOT_ENV] = expected_artifact_location
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    experiment_name = config.experiment_name(experiment_key)
    experiment = mlflow.get_experiment_by_name(experiment_name)

    # 已存在的 experiment 若指向別處就 fail fast，防止歷史再次分裂。
    if experiment is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=expected_artifact_location,
        )
    elif experiment.artifact_location.rstrip("/") != (
        expected_artifact_location.rstrip("/")
    ):
        raise ValueError(
            f"Experiment {experiment_name!r} uses "
            f"{experiment.artifact_location!r}, expected the canonical "
            f"artifact root {expected_artifact_location!r}."
        )

    return mlflow.set_experiment(experiment_name)


def make_dataset_inputs(
    *,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target: str,
    source: Path,
    name_prefix: str,
) -> tuple[Any, Any]:
    """Create MLflow lineage objects for the exact train/test partitions."""
    # lineage snapshot 要含 target，但不改動呼叫端持有的 feature DataFrame。
    train_frame = X_train.copy()
    train_frame[target] = y_train
    test_frame = X_test.copy()
    test_frame[target] = y_test

    train_dataset = mlflow.data.from_pandas(
        train_frame,
        source=str(source),
        targets=target,
        name=f"{name_prefix}_train",
    )
    test_dataset = mlflow.data.from_pandas(
        test_frame,
        source=str(source),
        targets=target,
        name=f"{name_prefix}_test",
    )
    return train_dataset, test_dataset


def log_dataset_inputs(train_dataset: Any, test_dataset: Any) -> None:
    """Attach train/test lineage to the active run."""
    mlflow.log_input(train_dataset, context="training")
    mlflow.log_input(test_dataset, context="testing")


def log_sklearn_pipeline(
    *,
    config: ProjectConfig,
    pipeline: Any,
    model_key: str,
    artifact_name: str,
    input_example: pd.DataFrame,
) -> None:
    """Log a fitted pipeline using the project serialization policy."""
    serialization = config.serialization
    model_format = (
        serialization["xgboost_format"]
        if model_key == "xgboost"
        else serialization["default_format"]
    )
    arguments: dict[str, Any] = {
        "sk_model": pipeline,
        "name": artifact_name,
        "input_example": input_example,
        "serialization_format": model_format,
    }
    if model_format == "skops":
        arguments["skops_trusted_types"] = serialization[
            "skops_trusted_types"
        ]
    mlflow.sklearn.log_model(**arguments)


def log_artifact_to_run(run_id: str, path: Path) -> None:
    """Attach a generated figure to an already-finished run."""
    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(path), artifact_path="figures")


def latest_model_metrics(
    *,
    experiment_name: str,
    workflow_stage: str,
    evaluation: str,
) -> pd.DataFrame:
    """Return the newest finished final run for every expected model family."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"MLflow experiment not found: {experiment_name!r}.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.workflow_stage = '{workflow_stage}' AND "
            f"tags.evaluation = '{evaluation}'"
        ),
        output_format="pandas",
    )
    runs = runs.loc[runs["status"].eq("FINISHED")].copy()
    runs["Model"] = runs["tags.model_family"].map(
        MODEL_FAMILY_TO_DISPLAY_NAME
    )
    runs = runs.loc[runs["Model"].notna()].copy()
    # 每個 model family 只保留最新 finished final run，tuning child runs 已被 tag 排除。
    latest = (
        runs.sort_values("start_time", ascending=False)
        .drop_duplicates("Model", keep="first")
        .copy()
    )

    expected = set(MODEL_FAMILY_TO_DISPLAY_NAME.values())
    missing = expected - set(latest["Model"])
    if missing:
        raise ValueError(
            f"{experiment_name!r} is missing final runs for {sorted(missing)}."
        )

    metric_columns = ["metrics.mae", "metrics.rmse", "metrics.r2"]
    if latest[metric_columns].isna().any().any():
        raise ValueError(f"{experiment_name!r} has incomplete final metrics.")

    order = {"Dummy": 0, "Ridge": 1, "Random Forest": 2, "XGBoost": 3}
    return (
        latest[
            [
                "Model",
                "run_id",
                "start_time",
                "metrics.mae",
                "metrics.rmse",
                "metrics.r2",
            ]
        ]
        .rename(
            columns={
                "run_id": "MLflow Run ID",
                "start_time": "Start Time",
                "metrics.mae": "MAE",
                "metrics.rmse": "RMSE",
                "metrics.r2": "R²",
            }
        )
        .sort_values("Model", key=lambda values: values.map(order))
        .reset_index(drop=True)
    )


def latest_finished_run(
    *,
    experiment_name: str,
    tags: dict[str, str],
) -> pd.Series:
    """Load the newest finished run matching stable semantic tags."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"MLflow experiment not found: {experiment_name!r}.")

    tag_filter = " AND ".join(
        f"tags.{key} = '{value}'" for key, value in tags.items()
    )
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=tag_filter,
        output_format="pandas",
    )
    runs = runs.loc[runs["status"].eq("FINISHED")].copy()
    if runs.empty:
        raise ValueError(
            f"No finished run in {experiment_name!r} matched {tags!r}."
        )
    return runs.sort_values("start_time", ascending=False).iloc[0]


def best_params_from_run(
    run: pd.Series,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Restore typed best parameters from MLflow's string columns."""
    restored: dict[str, Any] = {}

    for name, specification in search_space.items():
        column = f"params.best_{name}"
        if column not in run.index or pd.isna(run[column]):
            raise KeyError(f"MLflow run is missing {column!r}.")

        # MLflow params 儲存為字串，需依原 search-space schema 還原型別。
        raw_value = run[column]
        parameter_type = specification["type"]
        if parameter_type == "int":
            restored[name] = int(float(raw_value))
        elif parameter_type == "float":
            restored[name] = float(raw_value)
        elif parameter_type == "categorical":
            choices = specification["choices"]
            restored[name] = next(
                choice for choice in choices if str(choice) == str(raw_value)
            )
        else:
            raise ValueError(f"Unsupported parameter type: {parameter_type!r}.")

    return restored
