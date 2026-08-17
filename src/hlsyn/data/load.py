"""載入、檢查並扁平化真實 HLSyn design JSON。

輸入為版本/核心 JSON 路徑；輸出為 schema 摘要或保留來源識別欄位的 DataFrame。
本模組不猜測欄位，也不進行特徵工程。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def load_design_json(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load one kernel/version design JSON mapping."""
    design_path = Path(path)
    with design_path.open(encoding="utf-8") as design_file:
        document = json.load(design_file)

    if not isinstance(document, dict):
        raise TypeError(f"Expected a mapping in {design_path}.")
    return document


def discover_design_files(design_root: str | Path) -> list[Path]:
    """Return every version/kernel JSON file in deterministic order."""
    return sorted(Path(design_root).glob("v*/*.json"))


def inspect_design_files(
    design_files: Iterable[Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize row counts and observed schemas for every design file."""
    file_rows: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []

    for path in design_files:
        designs = load_design_json(path)
        first_design = next(iter(designs.values()))
        valid_count = sum(bool(design["valid"]) for design in designs.values())

        # 每個檔案內逐筆比對 schema，不能只用第一筆推定整個檔案一致。
        top_level_schemas = {
            frozenset(design.keys()) for design in designs.values()
        }
        point_schemas = {
            frozenset(design["point"].keys()) for design in designs.values()
        }
        resource_schemas = {
            frozenset(design["res_util"].keys()) for design in designs.values()
        }

        file_rows.append(
            {
                "version": path.parent.name,
                "kernel": path.stem,
                "design_points": len(designs),
                "valid": valid_count,
                "invalid": len(designs) - valid_count,
            }
        )
        schema_rows.append(
            {
                "version": path.parent.name,
                "kernel": path.stem,
                "top_level_schema_count": len(top_level_schemas),
                "point_schema_count": len(point_schemas),
                "resource_schema_count": len(resource_schemas),
                "top_level_schema": tuple(sorted(first_design.keys())),
                "point_schema": tuple(sorted(first_design["point"].keys())),
                "resource_schema": tuple(
                    sorted(first_design["res_util"].keys())
                ),
            }
        )

    return pd.DataFrame(file_rows), pd.DataFrame(schema_rows)


def flatten_design_files(design_files: Iterable[Path]) -> pd.DataFrame:
    """Flatten all nested design points while preserving source identity."""
    rows: list[dict[str, Any]] = []

    for path in design_files:
        designs = load_design_json(path)
        for configuration, design in designs.items():
            # 展開巢狀設定與資源欄位，同時保留 version/kernel/configuration 血緣。
            rows.append(
                {
                    "version": path.parent.name,
                    "kernel": path.stem,
                    "configuration": configuration,
                    "valid": design["valid"],
                    "perf": design["perf"],
                    **design["point"],
                    **design["res_util"],
                }
            )

    return pd.DataFrame(rows)
