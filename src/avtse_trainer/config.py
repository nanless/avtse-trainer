"""Hierarchical YAML configuration loader with dot-notation CLI overrides (`key.subkey=val`)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class TrainerConfig:
    """Typed hierarchical configuration wrapper for `avtse-trainer`."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def get(self, dotted_key: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(cur, Mapping) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set_dotted(self, dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".")
        cur = self.data
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def load_trainer_config(
    config_path: str | Path | None = None,
    overrides: Sequence[str] | None = None,
) -> TrainerConfig:
    base_raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    if config_path is not None:
        p = Path(config_path)
        user_raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        merged = _deep_merge(base_raw, user_raw)
    else:
        merged = base_raw

    cfg = TrainerConfig(merged)
    for ov in overrides or ():
        if "=" not in ov:
            raise ValueError(f"Expected override in 'section.key=value' format, got: {ov!r}")
        k, raw_v = ov.split("=", 1)
        cfg.set_dotted(k.strip(), yaml.safe_load(raw_v))
    return cfg
