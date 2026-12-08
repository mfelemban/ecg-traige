"""E3/E5 - Recompute the 35-case benchmark metrics with consistent denominators (R1.3, R2.4e).

Uses the 33 evaluable cases (exclusions listed in config: benchmark_exclude) for every metric:
micro P/R/F1, total TP/FP, FP per case, fully correct (predicted set == reference set) and
partially correct (>= 1 reference code predicted), at the safety and report thresholds.

Scores are taken from the full-pipeline output (fused scores, one column per code) if present,
otherwise from the CNN logits of the final model.
The same script evaluates a NEW independent benchmark if its images are tagged set=<name>:
    python e05_benchmark.py --set benchmark_new --split test
"""
import argparse

import numpy as np
import pandas as pd

from common import (codes_from_config, load_calibration, load_config, out_dir, p,
                    probs_from_logits, read_labels, read_logits, read_manifest, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--set", default="benchmark35")
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    m = read_manifest(cfg)
    g = m[(m.split == a.split) & (m.set == a.set)]
    excl = set(map(str, cfg.get("benchmark_exclude", [])))
    ev = g[~g.image_id.isin(excl) & ~g.record_id.isin(excl)]
    print(f"{a.set}: {len(g)} cases, {len(ev)} evaluable (excluded: {sorted(excl)})")
    Y = read_labels(cfg, codes).loc[ev.image_id]

    po = p(cfg, "pipeline_output")
    if po.exists() and set(codes) <= set(pd.read_csv(po, nrows=0).columns):
        S = pd.read_csv(po, dtype={"image_id": str}).set_index("image_id").loc[ev.image_id, codes]
        src = "full pipeline (fused scores)"
    else:
        S = probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{cfg['final_model']}.csv", codes),
                              load_calibration(cfg, cfg["final_model"])).loc[ev.image_id]
        src = "CNN only"
    out = {"set": a.set, "score_source": src, "n_cases": len(g), "n_evaluable": len(ev), "operating_points": {}}
    for name in ["safety", "report"]:
        t = cfg["thresholds"][name]
        y = Y.values == 1
        annotated = ~np.isnan(Y.values)
        pr = (S.values >= t) & annotated
        tp, fp, fn = int((pr & y).sum()), int((pr & ~y).sum()), int((~pr & y).sum())
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else float("nan")
        full = int(sum((pr[i] == y[i]).all() for i in range(len(ev))))
        part = int(sum((pr[i] & y[i]).any() for i in range(len(ev))))
        out["operating_points"][name] = {
            "threshold": t, "micro_precision": P, "micro_recall": R,
            "micro_f1": 2 * P * R / (P + R) if P + R else 0.0, "total_tp": tp, "total_fp": fp,
            "fp_per_case": fp / len(ev), "fully_correct": full, "partially_correct": part}
        o = out["operating_points"][name]
        print(f"{name:7s} T={t}: P={P:.3f} R={R:.3f} F1={o['micro_f1']:.3f} TP={tp} FP={fp} "
              f"FP/case={o['fp_per_case']:.2f} fully={full}/{len(ev)} partially={part}/{len(ev)}")
    save_json(out, out_dir(cfg, "e05") / f"{a.set}_summary.json")


if __name__ == "__main__":
    main()
