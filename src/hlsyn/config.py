"""Utilities for loading YAML experiment configuration."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return its top-level mapping.

    Args:
        path: Path to a YAML configuration file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        TypeError: If the YAML document is not a mapping.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise TypeError(f"Expected a mapping in {config_path}, got {type(config).__name__}")

    return config
