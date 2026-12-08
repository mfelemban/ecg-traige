"""E2 - Temperature scaling (and optional per-class thresholds) fitted on the VALIDATION split only
(R1.2, R3.2). Writes results/calibration_<model>.json, used by e03/e04, and Table S8.

Usage: python e02_calibration.py [--model NAME] [--per-class-thresholds]
"""
import argparse

import numpy as np
from scipy.optimize import minimize_scalar

from common import (codes_from_config, load_config, out_dir, p, read_labels, read_logits,
                    read_manifest, save_json, sigmoid)
from metrics import ece


def bce(y, s, eps=1e-7):
    m = ~np.isnan(y)
    y, s = y[m], np.clip(s[m], eps, 1 - eps)
    return float(-np.mean(y * np.log(s) + (1 - y) * np.log(1 - s)))


def brier(y, s):
    m = ~np.isnan(y)
    return float(np.mean((s[m] - y[m]) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--per-class-thresholds", action="store_true",
                    help="also choose per-code thresholds maximizing F1 on validation")
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    model = a.model or cfg["final_model"]
    m = read_manifest(cfg)
    val_ids = m[m.split == "val"].image_id
    test_ids = set(m[m.split == "test"].image_id)
    assert not (set(val_ids) & test_ids), "validation and test images overlap"

    logits = read_logits(p(cfg, "predictions_dir") / f"{model}.csv", codes)
    Y = read_labels(cfg, codes)
    ids = [i for i in val_ids if i in logits.index and i in Y.index]
    if not ids:
        raise SystemExit("no validation predictions found - export logits for the val split first")
    L, Yv = logits.loc[ids].values, Y.loc[ids].values

    r = minimize_scalar(lambda lt: bce(Yv, sigmoid(L / np.exp(lt))), bounds=(-3, 3), method="bounded")
    T = float(np.exp(r.x))
    s0, s1 = sigmoid(L), sigmoid(L / T)
    out = {"model": model, "fitted_on": "val", "n_val_images": len(ids), "temperature": T,
           "val_bce_before": bce(Yv, s0), "val_bce_after": bce(Yv, s1),
           "val_ece_before": ece(Yv, s0), "val_ece_after": ece(Yv, s1),
           "val_brier_before": brier(Yv, s0), "val_brier_after": brier(Yv, s1),
           "thresholds": None}

    if a.per_class_thresholds:
        grid = np.linspace(0.05, 0.95, 91)
        th = {}
        for j, c in enumerate(codes):
            mk = ~np.isnan(Yv[:, j])
            y, s = Yv[mk, j], s1[mk, j]
            if (y == 1).sum() == 0:
                th[c] = cfg["thresholds"]["report"]
                continue
            f1 = []
            for t in grid:
                pr = s >= t
                tp = ((y == 1) & pr).sum(); fp = ((y == 0) & pr).sum(); fn = ((y == 1) & ~pr).sum()
                f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0)
            th[c] = float(grid[int(np.argmax(f1))])
        out["thresholds"] = th
    save_json(out, out_dir(cfg) / f"calibration_{model}.json")
    print(f"temperature = {T:.3f}; ECE {out['val_ece_before']:.4f} -> {out['val_ece_after']:.4f}")


if __name__ == "__main__":
    main()
