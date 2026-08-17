"""HLSyn 專案唯一的設定載入與路徑解析入口。

輸入為專案根目錄附近的任意路徑；輸出為已解析的 ``ProjectConfig``，並保證
random seed 只存在於 ``configs/project.yaml``。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


CONFIG_RELATIVE_PATH = Path("configs/project.yaml")
SEED_KEYS = {"random_seed", "random_state"}


def find_project_root(start: str | Path | None = None) -> Path:
    """Find the repository root from a notebook, script, or project root."""
    search_start = Path(start or Path.cwd()).expanduser().resolve()

    # 先由呼叫位置向上找，讓 notebooks 與命令列共用相同解析規則。
    for candidate in (search_start, *search_start.parents):
        if (candidate / CONFIG_RELATIVE_PATH).is_file():
            return candidate

    # editable install 可能從專案外呼叫，因此再以套件位置作為可靠 fallback。
    package_root = Path(__file__).resolve().parents[2]
    if (package_root / CONFIG_RELATIVE_PATH).is_file():
        return package_root

    raise FileNotFoundError(
        f"Could not locate {CONFIG_RELATIVE_PATH} from {search_start}."
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        document = yaml.safe_load(config_file)

    if not isinstance(document, dict):
        raise TypeError(
            f"Expected a mapping in {path}, got {type(document).__name__}."
        )

    return document


def _find_keys(value: Any, keys: set[str], prefix: str = "") -> list[str]:
    matches: list[str] = []

    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in keys:
                matches.append(path)
            matches.extend(_find_keys(child, keys, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            matches.extend(_find_keys(child, keys, f"{prefix}[{index}]"))

    return matches


@dataclass(frozen=True)
class ProjectConfig:
    """Resolved global, split, and model configuration."""

    root: Path
    settings: dict[str, Any]
    splits: dict[str, dict[str, Any]]
    models: dict[str, dict[str, Any]]

    @property
    def seed(self) -> int:
        return int(self.settings["project"]["random_seed"])

    @property
    def data(self) -> dict[str, Any]:
        return self.settings["data"]

    @property
    def model_sequence(self) -> tuple[str, ...]:
        return tuple(self.settings["modeling"]["sequence"])

    def path(self, key: str) -> Path:
        configured = Path(self.settings["paths"][key]).expanduser()

        # 驗證流程可把整棵 data/ 導向暫存目錄，不改動正式資料。
        data_override = os.getenv("HLSYN_DATA_DIR")
        if data_override and configured.parts and configured.parts[0] == "data":
            configured = Path(data_override).expanduser().joinpath(
                *configured.parts[1:]
            )

        if configured.is_absolute():
            return configured.resolve()
        return (self.root / configured).resolve()

    def split(self, name: str) -> dict[str, Any]:
        return self.splits[name]["split"]

    def model(self, name: str) -> dict[str, Any]:
        return self.models[name]["model"]

    def experiment_name(self, key: str) -> str:
        return str(self.settings["mlflow"]["experiments"][key])

    @property
    def mlflow_database(self) -> Path:
        configured = Path(self.settings["mlflow"]["database"]).expanduser()
        if configured.is_absolute():
            return configured.resolve()
        return (self.root / configured).resolve()

    @property
    def mlflow_tracking_uri(self) -> str:
        environment_uri = os.getenv("MLFLOW_TRACKING_URI")
        configured_uri = self.settings["mlflow"].get("tracking_uri")
        if environment_uri:
            return environment_uri
        if configured_uri:
            return str(configured_uri)
        return f"sqlite:///{self.mlflow_database.as_posix()}"

    @property
    def mlflow_artifact_root(self) -> Path:
        override = os.getenv("MLFLOW_ARTIFACT_ROOT")
        configured = Path(
            override or self.settings["mlflow"]["artifact_root"]
        ).expanduser()
        if configured.is_absolute():
            return configured.resolve()
        return (self.root / configured).resolve()

    @property
    def serialization(self) -> dict[str, Any]:
        return self.settings["mlflow"]["serialization"]


@lru_cache(maxsize=None)
def _load_project_config(root: Path) -> ProjectConfig:
    load_dotenv(root / ".env")

    settings = _load_yaml(root / CONFIG_RELATIVE_PATH)
    split_documents = {
        path.stem: _load_yaml(path)
        for path in sorted((root / "configs/splits").glob("*.yaml"))
    }
    model_documents = {
        path.stem: _load_yaml(path)
        for path in sorted((root / "configs/models").glob("*.yaml"))
    }

    duplicate_seed_locations = []
    # split/model YAML 不得偷偷覆寫 seed，否則同一次實驗會失去可重現性。
    for name, document in split_documents.items():
        duplicate_seed_locations.extend(
            f"configs/splits/{name}.yaml:{match}"
            for match in _find_keys(document, SEED_KEYS)
        )
    for name, document in model_documents.items():
        duplicate_seed_locations.extend(
            f"configs/models/{name}.yaml:{match}"
            for match in _find_keys(document, SEED_KEYS)
        )

    if duplicate_seed_locations:
        raise ValueError(
            "The global random seed may only be defined in "
            "configs/project.yaml; remove: "
            + ", ".join(duplicate_seed_locations)
        )

    return ProjectConfig(
        root=root,
        settings=settings,
        splits=split_documents,
        models=model_documents,
    )


def load_project_config(start: str | Path | None = None) -> ProjectConfig:
    """Load all project configuration through one canonical interface."""
    return _load_project_config(find_project_root(start))
