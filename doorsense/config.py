"""Config loading with defaults and deep merge."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "source": 0,
    "process_every_n": 1,
    "model": {"weights": "yolo26n.pt", "imgsz": 960, "conf": 0.35, "iou": 0.5, "device": None, "half": False},
    "tracker": {"config": "botsort_reid.yaml"},
    "geometry": {
        "anchor": "center",
        "line_a": [[0.15, 0.42], [0.85, 0.42]],
        "line_b": [[0.15, 0.58], [0.85, 0.58]],
        "a_to_b": "IN",
        "zone": [[0.10, 0.30], [0.90, 0.30], [0.90, 0.70], [0.10, 0.70]],
    },
    "gate": {"max_gap_s": 6.0, "margin_px": 25, "deadband_px": 3},
    "dwell": {"exit_grace_s": 1.0, "min_session_s": 0.5, "loiter_alert_s": 60},
    "identity": {"stitch": True, "max_gap_s": 2.0, "max_dist_frac": 0.08},
    "occupancy": {"initial": 0, "max_capacity": 0},
    "alerts": {"webhook_url": None, "cooldown_s": 30},
    "privacy": {"blur_snapshots": False},
    "output": {"dir": "output", "save_video": None, "heatmap_every_s": 60, "snapshot_quality": 90},
    "display": {"show": True, "draw_zone": True, "draw_trails": True},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def to_namespace(d: Any) -> Any:
    if isinstance(d, dict):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in d.items()})
    return d


def load_raw(path: str | Path | None) -> dict:
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_config(path: str | Path | None = "config.yaml", overrides: dict | None = None) -> SimpleNamespace:
    merged = deep_merge(DEFAULTS, load_raw(path))
    if overrides:
        merged = deep_merge(merged, overrides)
    return to_namespace(merged)
