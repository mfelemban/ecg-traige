"""Configuration loading and path helpers."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500          # internal sampling rate (Hz)
DUR = 10.0        # seconds per page


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Config(dict):
    def path(self, section: str, key: str) -> Path:
        v = Path(self[section][key])
        return v if v.is_absolute() else Path(self["root"]) / v


def load(path: str | os.PathLike | None = None, overrides: list[str] | None = None, experiment: str | None = None) -> Config:
    """Load configs/default.yaml, then an optional experiment file, then optional key=value overrides
    (dotted keys, YAML values), e.g. ['train.epochs=1', 'root=/tmp/x']."""
    base = yaml.safe_load(open(REPO / "configs" / "default.yaml"))
    if path:
        base = _merge(base, yaml.safe_load(open(path)))
    if experiment:
        ep = Path(experiment)
        if not ep.exists():
            ep = REPO / "configs" / "experiments" / f"{experiment}.yaml"
        base = _merge(base, yaml.safe_load(open(ep)))
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        d = base
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    env_root = os.environ.get("ECGTRIAGE_ROOT")
    if env_root:
        base["root"] = env_root
    return Config(base)


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def dump_json(obj, path: Path):
    ensure(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=float))
