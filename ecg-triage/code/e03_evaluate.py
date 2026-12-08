"""E3 / E11 - Evaluation of a model on every locked test set (R1.3, R2.4, R3.3, R3.4).

For each test set: number of evaluable codes K, macro-AUROC with 95% CI from an ECG-record-
grouped bootstrap (GenECG A/B renderings resampled together; codes without positives dropped
per replicate), macro-AUPRC, macro and micro P/R/F1 at the report threshold; GenECG split by
variant (A clean / B synthetically degraded); per-code table for Supplement S7.

Usage: python e03_evaluate.py [--model NAME] [--threshold report|safety|perclass]
Outputs: results/e03/<model>_summary.json, table8_rows.tex, S7_perclass.csv/.tex
"""
import argparse

import numpy as np
import pandas as pd

from common import (codes_from_config, fmt, load_calibration, load_config, out_dir, p,
                    probs_from_logits, read_labels, read_logits, read_manifest, save_json)
from metrics import evaluable, grouped_bootstrap, macro_auroc, per_code, summary


def evaluate_set(Y, S, groups, thr, nb, seed):
    s = summary(Y, S, thr)
    lo, hi, n = grouped_bootstrap(lambda idx: macro_auroc(Y[idx], S[idx]), groups, nb, seed)
    s.update({"macro_auroc_ci": [lo, hi], "bootstrap_valid_replicates": n})
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--threshold", default="report", choices=["report", "safety", "perclass"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    model = a.model or cfg["final_model"]
    m = read_manifest(cfg)
    Yall = read_labels(cfg, codes)
    cal = load_calibration(cfg, model)
    P = probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{model}.csv", codes), cal)
    if a.threshold == "perclass":
        if not cal.get("thresholds"):
            raise SystemExit("run e02_calibration.py --per-class-thresholds first")
        thr = np.array([cal["thresholds"][c] for c in codes])
    else:
        thr = cfg["thresholds"][a.threshold]
    nb, seed = cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]
    res = out_dir(cfg, "e03")

    # code counts in training data (Table S1)
    tr = m[m.split == "train"].image_id
    tr = [i for i in tr if i in Yall.index]
    if tr:
        (Yall.loc[tr] == 1).sum().rename("n_pos_train").to_csv(res / "code_counts.csv")

    out, rows, per = {"model": model, "threshold": a.threshold, "temperature": cal.get("temperature", 1.0), "sets": {}}, [], []
    for name, meta in cfg["test_sets"].items():
        g = m[(m.split == "test") & (m.set == name)]
        g = g[g.image_id.isin(P.index) & g.image_id.isin(Yall.index)]
        if g.empty:
            print(f"[skip] {name}: no predictions/labels")
            continue
        Y, S = Yall.loc[g.image_id].values, P.loc[g.image_id].values
        r = evaluate_set(Y, S, g.record_id.values, thr, nb, seed)
        r.update({"n_records": int(g.record_id.nunique()), "stage": meta["stage"]})
        if (g.variant != "").any():
            r["by_variant"] = {}
            for v, gv in g.groupby("variant"):
                Yv, Sv = Yall.loc[gv.image_id].values, P.loc[gv.image_id].values
                r["by_variant"][v] = evaluate_set(Yv, Sv, gv.record_id.values, thr, nb, seed)
        out["sets"][name] = r
        ci = r["macro_auroc_ci"]
        rows.append(f"{meta['label']} & {r['n_records']:,} & {r['n_evaluable_codes']} & "
                    f"{fmt(r['macro_auroc'])} ({fmt(ci[0])}--{fmt(ci[1])}) & {fmt(r['macro_auprc'])} & "
                    f"{fmt(r['macro_precision'])} & {fmt(r['macro_recall'])} & "
                    f"{fmt(r['micro_precision'])} & {fmt(r['micro_recall'])}\\\\")
        pc = per_code(Y, S, thr)
        ev = evaluable(Y)
        for j, c in enumerate(codes):
            if pc["n_pos"][j] > 0:
                per.append({"set": name, "code": c, "n_pos": int(pc["n_pos"][j]), "evaluable": bool(ev[j]),
                            "auroc": pc["auroc"][j], "auprc": pc["auprc"][j], "precision": pc["precision"][j],
                            "recall": pc["recall"][j], "f1": pc["f1"][j]})
        print(f"{name:20s} N={r['n_records']:5d} K={r['n_evaluable_codes']:2d} "
              f"AUROC={r['macro_auroc']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] microP={r['micro_precision']:.3f} microR={r['micro_recall']:.3f}")

    save_json(out, res / f"{model}_{a.threshold}_summary.json")
    (res / f"{model}_{a.threshold}_table8_rows.tex").write_text("\n".join(rows) + "\n")
    df = pd.DataFrame(per)
    df.to_csv(res / f"{model}_S7_perclass.csv", index=False)
    tex = [r"\begin{longtable}{llrcccccc}", r"\toprule",
           r"Set & Code & $n_+$ & AUROC & AUPRC & P & R & F1\\", r"\midrule\endhead"]
    for _, r in df.iterrows():
        tex.append(f"{r.set.replace('_', ' ')} & {r.code.replace('_', chr(92)+'_')} & {r.n_pos} & {fmt(r.auroc)} & "
                   f"{fmt(r.auprc)} & {fmt(r.precision)} & {fmt(r.recall)} & {fmt(r.f1)}\\\\")
    tex += [r"\bottomrule", r"\end{longtable}"]
    tdir = out_dir(cfg, "tables")
    (tdir / f"S7_perclass_{model}.tex").write_text("\n".join(tex) + "\n")
    if model == cfg["final_model"]:          # Table S7 of the paper = final model only (ablation runs must not overwrite it)
        (tdir / "S7_perclass.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
