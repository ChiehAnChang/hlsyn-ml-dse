"""建立 HLSyn 共用診斷圖與一致的 figure 輸出。

輸入為評估陣列或 DSE DataFrame；輸出為 Matplotlib figure，並由單一 helper
建立目錄、套用穩定 DPI 與 tight bounding box。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(figure: Any, path: str | Path) -> Path:
    """Save one figure with the project's stable rendering settings."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return output_path


def predicted_vs_actual_figure(
    y_true: Any,
    y_pred: Any,
    *,
    title: str,
) -> tuple[Any, int]:
    """Create a log-scale predicted-versus-actual latency diagnostic."""
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    # 對數座標無法呈現非正值；明確回傳排除數量供 notebook 揭露。
    positive = (actual > 0) & (predicted > 0)
    actual_plot = actual[positive]
    predicted_plot = predicted[positive]
    excluded = int(len(actual) - positive.sum())
    lower = min(actual_plot.min(), predicted_plot.min())
    upper = max(actual_plot.max(), predicted_plot.max())

    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual_plot, predicted_plot, alpha=0.35, s=18)
    axis.plot([lower, upper], [lower, upper], linestyle="--", linewidth=1.5)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Actual latency (cycles, log scale)")
    axis.set_ylabel("Predicted latency (cycles, log scale)")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    return figure, excluded


def design_space_figure(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Any:
    """Create a latency-resource scatter plot."""
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(frame[x], frame[y], alpha=0.4)
    axis.set_yscale("log")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    return figure


def pareto_figure(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    pareto_column: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Any:
    """Plot all candidates with one sorted Pareto frontier."""
    # 沿 x 排序只為正確連接 frontier，不影響 Pareto 判定本身。
    frontier = frame.loc[frame[pareto_column]].sort_values(x)
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.scatter(frame[x], frame[y], alpha=0.3, label="All candidates")
    axis.scatter(
        frontier[x],
        frontier[y],
        s=70,
        marker="o",
        label="Pareto-optimal",
    )
    axis.plot(frontier[x], frontier[y], linewidth=1.5)
    axis.set_yscale("log")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    axis.legend()
    return figure


def budget_curve_figure(curve: pd.DataFrame, *, title: str) -> Any:
    """Plot evaluation fraction against actual Pareto recall."""
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.plot(
        curve["evaluation_fraction"],
        curve["actual_pareto_recall"],
        marker="o",
        label="ML-assisted prioritization",
    )
    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random-selection expectation",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Fraction of candidate designs evaluated")
    axis.set_ylabel("Actual Pareto recall")
    axis.set_title(title)
    axis.legend()
    return figure
