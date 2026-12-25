"""Configuration loading and project paths."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml


def root() -> Path:
    """Project root: $SANAD_HOME if set, otherwise the first parent holding configs/sanad.yaml."""
    if home := os.environ.get("SANAD_HOME"):
        return Path(home)
    for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]:
        if (p / "configs" / "sanad.yaml").exists():
            return p
    raise FileNotFoundError("configs/sanad.yaml not found; set SANAD_HOME")


@lru_cache
def cfg() -> dict:
    return yaml.safe_load((root() / "configs" / "sanad.yaml").read_text())


def path(key: str, *parts: str) -> Path:
    return root().joinpath(cfg()["paths"][key], *parts)
