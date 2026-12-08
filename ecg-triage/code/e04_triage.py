"""E4 - Triage evaluation (R2.4, R3.7).

Reference tier of an ECG = highest tier among its positive reference codes (mapping in
config/triage_map.csv; codes not listed are ROUTINE). Predicted tier is taken from the full-
pipeline output (paths.pipeline_output, column predicted_tier) when available - this includes
the rules engine and fusion - otherwise it is derived from the CNN probabilities at the safety
threshold (reported as "CNN-only triage").

Reports per test set: 3x3 confusion matrix, critical sensitivity, under-triage rate (URGENT/CRITICAL ECGs
assigned a lower tier than their reference), critical under-triage, over-triage rate, per-tier
precision/recall, and bootstrap CIs (grouped by record).

NOTE: a reference tier can only be as complete as the source labels; on sets that annotate
few codes (CODE-15%, Chapman) the reference tier is restricted to the annotated codes.

Usage: python e04_triage.py [--model NAME] [--sets genecg_test chapman ...] [--benchmark]
"""
import argparse

import numpy as np
import pandas as pd

from common import (HERE, codes_from_config, load_calibration, load_config, out_dir, p,
                    probs_from_logits, read_labels, read_logits, read_manifest, save_json)
from metrics import grouped_bootstrap

TIERS = ["ROUTINE", "URGENT", "CRITICAL"]
RANK = {t: i for i, t in enumerate(TIERS)}


def tier_of(row_bool: np.ndarray, code_rank: np.ndarray) -> int:
    r = code_rank[row_bool]
    return int(r.max()) if r.size else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--benchmark", action="store_true", help="evaluate split==dev, set==benchmark35 (development)")
    ap.add_argument("--all-codes", action="store_true",
                    help="CNN-only mode: derive the predicted tier from all codes, including codes the test set "
                         "does not annotate (default: only annotated codes, so that over-triage is verifiable)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    model = a.model or cfg["final_model"]
    tmap = pd.read_csv(HERE / "config" / "triage_map.csv", comment="#")
    unknown = sorted(set(tmap.code) - set(codes))
    if unknown:
        print(f"note: triage_map codes not among the model codes (ignored): {unknown}")
    code_rank = np.array([RANK[tmap.set_index("code").tier.get(c, "ROUTINE")] for c in codes])

    m = read_manifest(cfg)
    Yall = read_labels(cfg, codes)
    pipe = None
    po = p(cfg, "pipeline_output")
    if po.exists():
        pipe = pd.read_csv(po, dtype={"image_id": str}).set_index("image_id")
        source = "full pipeline"
    else:
        cal = load_calibration(cfg, model)
        P = probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{model}.csv", codes), cal)
        source = f"CNN only ({model}, safety threshold)"
    thr = cfg["thresholds"]["safety"]
    print(f"predicted tiers from: {source}")

    if a.benchmark:
        groups = [("benchmark35", m[(m.split == "dev") & (m.set == "benchmark35")])]
    else:
        names = a.sets or list(cfg["test_sets"])
        groups = [(n, m[(m.split == "test") & (m.set == n)]) for n in names]

    res = out_dir(cfg, "e04")
    out = {"prediction_source": source, "sets": {}}
    tex = []
    for name, g in groups:
        g = g[g.image_id.isin(Yall.index)]
        g = g[g.image_id.isin(pipe.index)] if pipe is not None else g[g.image_id.isin(P.index)]
        if g.empty:
            print(f"[skip] {name}")
            continue
        Y = Yall.loc[g.image_id].values
        ref = np.array([tier_of(np.nan_to_num(y) == 1, code_rank) for y in Y])
        if pipe is not None:
            pred = pipe.loc[g.image_id, "predicted_tier"].str.upper().map(RANK).values
        else:
            S = P.loc[g.image_id].values
            ann = ~np.isnan(Y) if not a.all_codes else np.ones_like(Y, bool)
            pred = np.array([tier_of((s >= thr) & k, code_rank) for s, k in zip(S, ann)])
        cm = pd.crosstab(pd.Categorical([TIERS[i] for i in ref], TIERS[::-1]),
                         pd.Categorical([TIERS[i] for i in pred], TIERS[::-1]), rownames=["reference"], colnames=["predicted"], dropna=False)
        crit = ref == 2

        def stats(idx):
            r, q = ref[idx], pred[idx]
            c = r == 2
            can_up, can_down = r < 2, r > 0     # only non-critical ECGs can be over-triaged, only non-routine under-triaged
            return {"critical_sensitivity": float((q[c] == 2).mean()) if c.any() else np.nan,
                    "under_triage": float((q[can_down] < r[can_down]).mean()) if can_down.any() else np.nan,
                    "critical_under_triage": float((q[c] < 2).mean()) if c.any() else np.nan,
                    "over_triage": float((q[can_up] > r[can_up]).mean()) if can_up.any() else np.nan,
                    "over_triage_all_ecgs": float((q > r).mean()),      # R1 definition (denominator = all ECGs), kept for the response letter
                    "under_triage_all_ecgs": float((q < r).mean())}
        st = stats(np.arange(len(ref)))
        cis = {k: grouped_bootstrap(lambda idx, k=k: stats(idx)[k], g.record_id.values,
                                    cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])[:2] for k in st}
        per_tier = {}
        for t, i in RANK.items():
            tp = int(((pred == i) & (ref == i)).sum())
            per_tier[t] = {"n_ref": int((ref == i).sum()),
                           "recall": tp / max(1, int((ref == i).sum())),
                           "precision": tp / max(1, int((pred == i).sum()))}
        out["sets"][name] = {"n_images": int(len(ref)), "confusion_rows_ref_cols_pred": cm.values.tolist(),
                             "order": TIERS[::-1], **st, "ci": cis, "per_tier": per_tier}
        print(f"\n{name} (n={len(ref)}) rows=reference, cols=predicted\n{cm.to_string()}")
        print("  " + ", ".join(f"{k}={v:.3f} [{cis[k][0]:.3f},{cis[k][1]:.3f}]" for k, v in st.items()))
        for t in TIERS[::-1]:
            tex.append(f"% {name} {t}: " + " & ".join(str(v) for v in cm.loc[t].values))
    bench = a.benchmark or a.sets == ["benchmark35"]
    save_json(out, res / ("triage_summary_benchmark.json" if bench else "triage_summary.json"))
    (res / ("table_triage_rows_benchmark.tex" if bench else "table_triage_rows.tex")).write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
