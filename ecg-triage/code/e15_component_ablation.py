"""E15 - Component ablation: rules only (Layer 3), CNN only (calibrated), full fusion (pipeline output).
Usage: python e15_component_ablation.py --config config/config_ecgtriage.yaml
"""
import argparse
import pandas as pd
from common import (codes_from_config, load_calibration, load_config, out_dir, p, probs_from_logits,
                    read_labels, read_logits, read_manifest, save_json)
from metrics import summary

ap = argparse.ArgumentParser(); ap.add_argument("--config")
ap.add_argument("--sets", nargs="*", default=["ptbxl_f10_inhouse", "ptbxl_f10_eik", "chapman", "code15_test", "benchmark35"])
a = ap.parse_args()
cfg = load_config(a.config); codes = codes_from_config(cfg); model = cfg["final_model"]
ev = p(cfg, "predictions_dir").parent
m = read_manifest(cfg); Y = read_labels(cfg, codes)
modes = {
    "rules_only": pd.read_csv(ev / "rule_scores.csv").set_index("image_id")[codes],
    "cnn_only": probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{model}.csv", codes), load_calibration(cfg, model)),
    "fusion": pd.read_csv(ev / "pipeline_output.csv").set_index("image_id")[codes],
}
out, lines = {}, []
for s in a.sets:
    g = m[(m.split == "test") & (m.set == s)].image_id
    ids = [i for i in g if i in Y.index and all(i in S.index for S in modes.values())]
    if not ids: continue
    out[s] = {}
    for k, S in modes.items():
        for tn in ("report", "safety"):
            r = summary(Y.loc[ids].values, S.loc[ids].values.astype(float), cfg["thresholds"][tn])
            out[s][f"{k}_{tn}"] = r
            lines.append(f"{s:18s} {k:10s} {tn:6s} n={len(ids):5d} macroP={r['macro_precision']:.3f} macroR={r['macro_recall']:.3f} "
                         f"TP={r['total_tp']} FP={r['total_fp']} AUROC={r['macro_auroc']:.3f}")
print("\n".join(lines))
save_json(out, out_dir(cfg, "e15") / "component_ablation.json")
