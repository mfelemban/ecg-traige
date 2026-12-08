"""E14 - Sensitivity of results to the heuristic design parameters (R3.11; Table S6).

Part 1 (no adapter needed): fusion multipliers. Each multiplier of Table 7 is varied by
-20/-10/+10/+20 % and the micro-F1 / micro-recall at the report and safety thresholds are
recomputed on the chosen DEVELOPMENT/VALIDATION images from CNN probabilities and rule scores.
Part 2 (needs pipeline_adapter.layer1): Layer-1 weights (blend, confidence weights, Sauvola k)
varied by the same factors on the 61 development images; reports valid-mask rate and mean C.

Usage: python e14_sensitivity.py [--split val] [--layer1-images dev_img1.png ...]
"""
import argparse

import numpy as np
import pandas as pd

from common import (codes_from_config, load_calibration, load_config, out_dir, p,
                    probs_from_logits, read_labels, read_logits, read_manifest, save_json)
from fusion import DEFAULT, fuse

FACT = [0.8, 0.9, 1.0, 1.1, 1.2]


def micro(Y, S, t):
    a = ~np.isnan(Y); y = Y == 1; pr = (S >= t) & a
    tp, fp, fn = (pr & y).sum(), (pr & ~y & a).sum(), (~pr & y).sum()
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else np.nan
    return float(2 * P * R / (P + R)) if P + R else 0.0, float(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", default="val")
    ap.add_argument("--layer1-images", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    m = read_manifest(cfg)
    ids = m[m.split == a.split].image_id
    rows = []
    rs = p(cfg, "rule_scores")
    if rs.exists():
        R = pd.read_csv(rs, dtype={"image_id": str}).set_index("image_id")
        C = probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{cfg['final_model']}.csv", codes),
                              load_calibration(cfg, cfg["final_model"]))
        ids = [i for i in ids if i in R.index and i in C.index]
        Y = read_labels(cfg, codes).loc[ids].values
        Cv, Rv = C.loc[ids, codes].values, R.loc[ids, codes].fillna(0).values
        for prm in ["agree_boost", "suppress", "override", "block"]:
            for f in FACT:
                S = fuse(Cv, Rv, codes, prm={prm: DEFAULT[prm] * f})
                f1r, rr = micro(Y, S, cfg["thresholds"]["report"])
                f1s, rs_ = micro(Y, S, cfg["thresholds"]["safety"])
                rows.append({"parameter": prm, "factor": f, "value": DEFAULT[prm] * f,
                             "microF1_report": f1r, "recall_report": rr, "microF1_safety": f1s, "recall_safety": rs_})
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print(f"[skip fusion] {rs} not found (export Layer-3 rule scores per image)")

    if a.layer1_images:
        import pipeline_adapter as PA
        base = {"blend": 0.7, "w_cov": .4, "w_cont": .3, "w_contr": .2, "w_grid": .1, "sauvola_k": .2}
        for prm in base:
            for f in FACT:
                cs, valid = [], 0
                for img in a.layer1_images:
                    mask, c, _ = PA.layer1(img, {**base, prm: base[prm] * f})
                    cs.append(c); valid += int(np.mean(np.asarray(mask) > 0) >= 0.01)
                rows.append({"parameter": prm, "factor": f, "value": base[prm] * f,
                             "valid_mask_rate": valid / len(a.layer1_images), "mean_C": float(np.mean(cs)),
                             "share_C_ge_0.5": float(np.mean(np.array(cs) >= 0.5))})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_dir(cfg, "e14") / "sensitivity.csv", index=False)
        save_json(df.to_dict("records"), out_dir(cfg, "e14") / "sensitivity.json")


if __name__ == "__main__":
    main()
