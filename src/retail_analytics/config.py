"""Load config.yaml once and expose it with absolute paths."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    def path(self, key: str) -> Path:
        """Absolute path for an entry under `paths:` in config.yaml."""
        return PROJECT_ROOT / self.raw["paths"][key]

    def raw_file(self, key: str) -> Path:
        """Absolute path of a source file listed under `raw_files:`."""
        return self.path("raw_dir") / self.raw["raw_files"][key]

    @property
    def churn(self) -> dict[str, Any]:
        return self.raw["churn"]

    @property
    def clv(self) -> dict[str, Any]:
        return self.raw["clv"]

    @property
    def business(self) -> dict[str, Any]:
        return self.raw["business"]


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> Config:
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
