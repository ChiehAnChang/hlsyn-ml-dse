"""建立模型、執行 Optuna 調參，並追蹤最終 regression fit。

本模組接收已切分資料與未 fit 的 preprocessor，將 tuning trial 寫為 MLflow
child runs，再以最佳參數重訓一次並回傳 test prediction、metrics 與 run ID。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from hlsyn.config import ProjectConfig
from hlsyn.modeling.evaluate import regression_metrics
from hlsyn.tracking.mlflow_utils import (
    log_dataset_inputs,
    log_sklearn_pipeline,
    make_dataset_inputs,
)


MODEL_FAMILIES = {
    "dummy": "DummyRegressor",
    "ridge": "Ridge",
    "random_forest": "RandomForestRegressor",
    "xgboost": "XGBRegressor",
}
DISPLAY_NAMES = {
    "dummy": "Dummy",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
ARTIFACT_NAMES = {
    "dummy": "dummy_regressor",
    "ridge": "ridge",
    "random_forest": "random_forest",
    "xgboost": "xgboost",
}


@dataclass
class ModelResult:
    """Outputs from one final fitted model."""

    model_key: str
    pipeline: Pipeline
    predictions: np.ndarray
    metrics: dict[str, float]
    run_id: str
    best_params: dict[str, Any]
    best_cv_mae: float | None


def build_estimator(
    model_config: dict[str, Any],
    *,
    seed: int,
    parameters: dict[str, Any] | None = None,
):
    """Build one configured estimator and inject the single global seed."""
    model_key = str(model_config["name"])
    constructor_arguments = dict(model_config.get("defaults", {}))
    constructor_arguments.update(parameters or {})

    # 所有隨機模型只接受全域 seed，model YAML 不得另外定義 random_state。
    if model_key == "dummy":
        return DummyRegressor(**constructor_arguments)
    if model_key == "ridge":
        return Ridge(**constructor_arguments)
    if model_key == "random_forest":
        return RandomForestRegressor(
            **constructor_arguments,
            random_state=seed,
        )
    if model_key == "xgboost":
        return xgb.XGBRegressor(
            **constructor_arguments,
            random_state=seed,
        )
    raise ValueError(f"Unsupported model: {model_key!r}.")


def build_pipeline(
    *,
    preprocessor: Any,
    model_config: dict[str, Any],
    seed: int,
    parameters: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a fresh preprocessing and estimator pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            (
                "model",
                build_estimator(
                    model_config,
                    seed=seed,
                    parameters=parameters,
                ),
            ),
        ]
    )


def sample_hyperparameters(
    trial: optuna.Trial,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Sample one proposal from a YAML-defined Optuna search space."""
    sampled: dict[str, Any] = {}

    for name, specification in search_space.items():
        parameter_type = specification["type"]
        if parameter_type == "float":
            sampled[name] = trial.suggest_float(
                name,
                float(specification["low"]),
                float(specification["high"]),
                step=specification.get("step"),
                log=bool(specification.get("log", False)),
            )
        elif parameter_type == "int":
            sampled[name] = trial.suggest_int(
                name,
                int(specification["low"]),
                int(specification["high"]),
                step=int(specification.get("step", 1)),
                log=bool(specification.get("log", False)),
            )
        elif parameter_type == "categorical":
            sampled[name] = trial.suggest_categorical(
                name,
                specification["choices"],
            )
        else:
            raise ValueError(
                f"Unsupported search-space type for {name!r}: "
                f"{parameter_type!r}."
            )

    return sampled


def tune_pipeline_with_optuna(
    *,
    model_config: dict[str, Any],
    preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: Any,
    seed: int,
    target: str,
    evaluation: str,
    groups: pd.Series | None = None,
) -> optuna.Study:
    """Tune on training folds only and log each trial as a child run."""
    tuning = model_config["tuning"]
    sampler_name = str(tuning.get("sampler", "tpe")).lower()
    if sampler_name != "tpe":
        raise ValueError(f"Only the TPE sampler is supported, got {sampler_name!r}.")

    model_key = str(model_config["name"])
    model_family = MODEL_FAMILIES[model_key]
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=f"{model_family}_{target}_{evaluation}",
    )

    def objective(trial: optuna.Trial) -> float:
        parameters = sample_hyperparameters(trial, tuning["search_space"])
        trial_pipeline = build_pipeline(
            preprocessor=preprocessor,
            model_config=model_config,
            seed=seed,
            parameters=parameters,
        )

        # Trial 使用 nested run，保留與外層 final run 的可查詢關係。
        with mlflow.start_run(
            run_name=f"{model_family}_trial_{trial.number:03d}",
            nested=True,
        ):
            mlflow.set_tags(
                {
                    "target": target,
                    "evaluation": evaluation,
                    "workflow_stage": "tuning_trial",
                    "model_family": model_family,
                }
            )
            mlflow.log_params(
                {
                    "trial_number": trial.number,
                    "cv_folds": int(tuning["cv_folds"]),
                    "tuning_scoring": tuning["scoring"],
                    **parameters,
                }
            )

            scoring_arguments: dict[str, Any] = {
                "estimator": trial_pipeline,
                "X": X_train,
                "y": y_train,
                "cv": cv,
                "scoring": tuning["scoring"],
                "n_jobs": 1,
                "error_score": "raise",
            }
            # GroupKFold 必須收到 kernel groups；一般 KFold 則不帶此參數。
            if groups is not None:
                scoring_arguments["groups"] = groups

            fold_mae = -np.asarray(
                cross_val_score(**scoring_arguments),
                dtype=float,
            )
            mean_mae = float(fold_mae.mean())
            mlflow.log_metrics(
                {
                    "cv_mae_mean": mean_mae,
                    "cv_mae_std": float(fold_mae.std(ddof=0)),
                }
            )
        return mean_mae

    study.optimize(
        objective,
        n_trials=int(tuning["n_trials"]),
        show_progress_bar=False,
    )
    return study


def run_regression_experiment(
    *,
    config: ProjectConfig,
    model_config: dict[str, Any],
    preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    source_path: Path,
    target: str,
    evaluation: str,
    workflow_stage: str,
    notebook: str,
    common_params: dict[str, Any],
    cv: Any | None = None,
    groups: pd.Series | None = None,
) -> ModelResult:
    """Tune when enabled, fit once, evaluate once, and track the final run."""
    model_key = str(model_config["name"])
    model_family = MODEL_FAMILIES[model_key]
    tuning = model_config.get("tuning", {"enabled": False})
    dataset_prefix = f"hlsyn_{evaluation}_{target}"
    train_dataset, test_dataset = make_dataset_inputs(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        target=target,
        source=source_path,
        name_prefix=dataset_prefix,
    )

    with mlflow.start_run(run_name=f"{model_key}_final") as run:
        mlflow.set_tags(
            {
                "target": target,
                "evaluation": evaluation,
                "workflow_stage": workflow_stage,
                "notebook": notebook,
                "model_family": model_family,
                "tuning": "optuna_tpe" if tuning.get("enabled") else "none",
            }
        )
        scalar_defaults = {
            f"default_{key}": value
            for key, value in model_config.get("defaults", {}).items()
            if not isinstance(value, (dict, list))
        }
        mlflow.log_params(
            {
                **common_params,
                **scalar_defaults,
                "random_seed": config.seed,
                "tuning_enabled": bool(tuning.get("enabled", False)),
            }
        )
        log_dataset_inputs(train_dataset, test_dataset)

        best_params: dict[str, Any] = {}
        best_cv_mae: float | None = None
        if tuning.get("enabled", False):
            if cv is None:
                raise ValueError(f"{model_key} tuning requires a CV splitter.")
            mlflow.log_params(
                {
                    "tuning_sampler": tuning.get("sampler", "tpe"),
                    "tuning_trials": int(tuning["n_trials"]),
                    "tuning_cv": type(cv).__name__,
                    "tuning_cv_folds": int(tuning["cv_folds"]),
                    "tuning_scoring": tuning["scoring"],
                }
            )
            study = tune_pipeline_with_optuna(
                model_config=model_config,
                preprocessor=preprocessor,
                X_train=X_train,
                y_train=y_train,
                cv=cv,
                seed=config.seed,
                target=target,
                evaluation=evaluation,
                groups=groups,
            )
            best_params = dict(study.best_params)
            best_cv_mae = float(study.best_value)
            mlflow.log_params(
                {f"best_{key}": value for key, value in best_params.items()}
            )
            mlflow.log_metric("best_cv_mae", best_cv_mae)
            mlflow.log_dict(
                {"best_params": best_params, "best_cv_mae": best_cv_mae},
                f"tuning/{model_key}_best.json",
            )

        # 調參只看 training folds；最佳參數最後才 fit 全 training set 並測一次。
        pipeline = build_pipeline(
            preprocessor=preprocessor,
            model_config=model_config,
            seed=config.seed,
            parameters=best_params,
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, predictions)
        mlflow.log_metrics(metrics)
        log_sklearn_pipeline(
            config=config,
            pipeline=pipeline,
            model_key=model_key,
            artifact_name=ARTIFACT_NAMES[model_key],
            input_example=X_test.head(5),
        )
        run_id = run.info.run_id

    return ModelResult(
        model_key=model_key,
        pipeline=pipeline,
        predictions=np.asarray(predictions),
        metrics=metrics,
        run_id=run_id,
        best_params=best_params,
        best_cv_mae=best_cv_mae,
    )
