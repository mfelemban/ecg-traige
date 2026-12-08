"""Shared I/O helpers for the revision experiments.

File formats (all CSV, UTF-8):

manifest  : one row per image
            image_id, record_id, patient_id, source, split, set, variant, image_path
            split   in {train, val, test, dev}
            set     name of the evaluation set for test rows (e.g. genecg_test, code15_test,
                    ptbxl_f10_eik, ptbxl_f10_inhouse, chapman, genecg_f10); empty for train/val
            variant A / B for GenECG, empty otherwise
labels    : image_id + one column per SCP code; 1 = present, 0 = absent,
            empty = code not annotated by this source
predictions: image_id + one column per SCP code holding the raw LOGIT (before sigmoid)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else HERE / "config" / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = (path.parent / cfg.get("base_dir", "..")).resolve()
    cfg["_base"] = base
    return cfg


def p(cfg: dict, key: str) -> Path:
    """Resolve a path from config['paths'] relative to base_dir."""
    v = cfg["paths"][key]
    q = Path(v)
    return q if q.is_absolute() else (cfg["_base"] / q)


def out_dir(cfg: dict, *parts: str) -> Path:
    d = p(cfg, "results").joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_manifest(cfg: dict) -> pd.DataFrame:
    m = pd.read_csv(p(cfg, "manifest"), dtype=str).fillna("")
    need = {"image_id", "record_id", "patient_id", "source", "split", "set", "variant"}
    miss = need - set(m.columns)
    if miss:
        raise ValueError(f"manifest is missing columns: {sorted(miss)}")
    if m["image_id"].duplicated().any():
        raise ValueError("manifest has duplicated image_id values")
    # The 35-case benchmark was drawn from PTB-XL fold 10 and used to develop the rules: its records are removed
    # from the fold-10 test sets so that test results contain no development case (R2 review).
    excl = cfg.get("exclude_benchmark_records_from", [])
    if excl:
        bm = set(m.loc[m.set == "benchmark35", "record_id"])
        drop = m.set.isin(excl) & m.record_id.isin(bm)
        m.loc[drop, "set"] = ""
    return m


def read_labels(cfg: dict, codes: list[str]) -> pd.DataFrame:
    y = pd.read_csv(p(cfg, "labels"), dtype={"image_id": str}).set_index("image_id")
    missing = [c for c in codes if c not in y.columns]
    if missing:
        raise ValueError(f"labels file lacks code columns: {missing}")
    return y[codes].astype(float)  # NaN = not annotated


def read_logits(path: str | os.PathLike, codes: list[str]) -> pd.DataFrame:
    s = pd.read_csv(path, dtype={"image_id": str}).set_index("image_id")
    missing = [c for c in codes if c not in s.columns]
    if missing:
        raise ValueError(f"{path}: missing code columns {missing}")
    return s[codes].astype(float)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_calibration(cfg: dict, model: str | None = None) -> dict:
    """Temperature (and optional per-class thresholds) fitted by e02 on the validation split."""
    f = out_dir(cfg) / f"calibration_{model or cfg['final_model']}.json"
    if f.exists():
        return json.loads(f.read_text())
    return {"temperature": 1.0, "thresholds": None}


def probs_from_logits(logits: pd.DataFrame, cal: dict) -> pd.DataFrame:
    return sigmoid(logits / float(cal.get("temperature", 1.0)))


def codes_from_config(cfg: dict) -> list[str]:
    codes = cfg["codes"]
    if isinstance(codes, str):  # path to a one-column file
        codes = [c.strip() for c in Path(p(cfg, "codes_file")).read_text().split() if c.strip()]
    if len(codes) != len(set(codes)):
        raise ValueError("duplicate codes in config")
    return codes


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
    print(f"wrote {path}")


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    return f"{x:.{nd}f}"
