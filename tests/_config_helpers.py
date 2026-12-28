"""Test-only convenience helpers built on public Biocounter configuration APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from biocounter.core.config import (
    ConfigValues,
    load_config_file,
    save_config_file,
)
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG


def make_config(**overrides: Any) -> ConfigValues:
    return DEFAULT_CONFIG.with_values(overrides) if overrides else DEFAULT_CONFIG


def config_from_dict(data: Any) -> ConfigValues:
    return ConfigValues.from_dict(CONFIG_SCHEMA, data)


def load_config(path: str | Path) -> ConfigValues:
    return load_config_file(path, CONFIG_SCHEMA)


def save_config(config: ConfigValues, path: str | Path) -> None:
    save_config_file(config, path)
