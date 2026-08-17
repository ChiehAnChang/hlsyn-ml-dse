"""計算 Pareto front、Pareto rank 與硬體評估預算曲線。

所有 objective 都以最小化為定義；輸入為候選設計 DataFrame，輸出為 mask、
rank 或逐層實際 Pareto recall。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def pareto_mask_minimize(
    frame: pd.DataFrame,
    objective_columns: Sequence[str],
) -> np.ndarray:
    """Return a mask for non-dominated rows when every objective is minimized."""
    values = frame.loc[:, objective_columns].to_numpy()
    is_pareto = np.ones(len(values), dtype=bool)

    for index, point in enumerate(values):
        # 若另一點所有目標都不差，且至少一個目標更好，當前點即被支配。
        dominated = np.all(values <= point, axis=1) & np.any(
            values < point,
            axis=1,
        )
        if dominated.any():
            is_pareto[index] = False

    return is_pareto


def pareto_ranks_minimize(
    frame: pd.DataFrame,
    objective_columns: Sequence[str],
) -> pd.Series:
    """Assign successive non-dominated layers, starting at rank one."""
    remaining = frame.index.copy()
    ranks = pd.Series(index=frame.index, dtype="Int64")
    rank = 1

    # 每輪剝除目前 non-dominated front，下一輪即為下一個 Pareto layer。
    while len(remaining):
        remaining_frame = frame.loc[remaining]
        front = pareto_mask_minimize(remaining_frame, objective_columns)
        front_index = remaining_frame.index[front]
        ranks.loc[front_index] = rank
        remaining = remaining[~remaining.isin(front_index)]
        rank += 1

    return ranks


def build_budget_curve(
    frame: pd.DataFrame,
    *,
    rank_column: str,
    actual_pareto_column: str,
) -> pd.DataFrame:
    """Measure actual Pareto recovery as predicted layers are evaluated."""
    records = []
    total = len(frame)
    actual_total = int(frame[actual_pareto_column].sum())
    max_rank = int(frame[rank_column].max())

    # 依預測 rank 逐層擴大昂貴實測集合，量化成本與真實 front 回收率。
    for rank in range(1, max_rank + 1):
        selected = frame[rank_column].le(rank)
        selected_count = int(selected.sum())
        recovered = int((selected & frame[actual_pareto_column]).sum())
        records.append(
            {
                "max_pareto_rank": rank,
                "n_selected": selected_count,
                "evaluation_fraction": selected_count / total,
                "actual_pareto_recovered": recovered,
                "actual_pareto_recall": (
                    recovered / actual_total if actual_total else 0.0
                ),
            }
        )

    return pd.DataFrame(records)


def evaluate_kernel_prioritization(
    frame: pd.DataFrame,
    *,
    predicted_objectives: Sequence[str],
    actual_objectives: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annotate one kernel and return its evaluation-budget curve."""
    evaluated = frame.copy()
    evaluated["predicted_pareto"] = pareto_mask_minimize(
        evaluated,
        predicted_objectives,
    )
    evaluated["actual_pareto"] = pareto_mask_minimize(
        evaluated,
        actual_objectives,
    )
    evaluated["predicted_pareto_rank"] = pareto_ranks_minimize(
        evaluated,
        predicted_objectives,
    )
    budget = build_budget_curve(
        evaluated,
        rank_column="predicted_pareto_rank",
        actual_pareto_column="actual_pareto",
    )
    return evaluated, budget
