"""建立避免資料洩漏的 HLSyn 特徵表與 preprocessing pipeline。

輸入為真實 design DataFrame 與設定中的欄位規則；輸出為建模 cohort 或尚未
fit 的 ``ColumnTransformer``，讓每個 CV fold 只學習自己的統計量。
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def configuration_columns(
    frame: pd.DataFrame,
    prefixes: Sequence[str],
) -> list[str]:
    """Select HLS configuration knobs by their schema-defined prefixes."""
    return [column for column in frame if column.startswith(tuple(prefixes))]


def prepare_regression_dataset(
    design_frame: pd.DataFrame,
    *,
    validity_column: str,
    latency_target: str,
    resource_target: str,
    metadata_columns: Sequence[str],
    feature_prefixes: Sequence[str],
) -> pd.DataFrame:
    """Build the valid, positive-latency modeling table used by Notebooks 03–05."""
    # 無效或非正 latency design 不屬於既定 regression cohort。
    cohort = design_frame.loc[
        design_frame[validity_column]
        & design_frame[latency_target].gt(0)
    ].copy()
    features = configuration_columns(cohort, feature_prefixes)
    ordered_columns = [
        *metadata_columns,
        *features,
        latency_target,
        resource_target,
    ]
    return cohort.loc[:, ordered_columns].reset_index(drop=True)


def build_preprocessor(
    features: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build the established mixed-type preprocessing pipeline."""
    numeric_columns = (
        features.select_dtypes(include="number").columns.tolist()
    )
    categorical_columns = [
        column for column in features if column not in numeric_columns
    ]

    # Imputer/scaler 必須留在 Pipeline 內，避免在 train/test split 前 fit。
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0.0,
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    # 結構性缺值保留為類別；未知類別在外層測試集不應讓 transform 失敗。
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                    keep_empty_features=True,
                ),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_columns, categorical_columns
