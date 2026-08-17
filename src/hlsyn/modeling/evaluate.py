"""提供 HLSyn regression 的一致評估口徑。

輸入為原始尺度的真值與預測值；輸出固定包含 MAE、RMSE 與 R-squared。
"""

from __future__ import annotations

from typing import Any

from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return MAE, RMSE, and R-squared in the target's original scale."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
