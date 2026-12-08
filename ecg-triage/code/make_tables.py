"""Collect the outputs of e01-e14 into one human-readable report (results/REPORT.md) that lists,
for every [TBD] placeholder in main.tex, the value to paste. LaTeX row snippets are in results/*/.
"""
import argparse
import json

from common import fmt, load_config, out_dir


def j(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    R = out_dir(cfg)
    L = ["# Revision results report", ""]
    cal = j(R / f"calibration_{cfg['final_model']}.json")
    if cal:
        L += ["## E2 calibration (Table 5, Table S8)", f"- temperature {cal['temperature']:.3f} fitted on {cal['n_val_images']} validation images",
              f"- ECE {cal['val_ece_before']:.4f} -> {cal['val_ece_after']:.4f}; Brier {cal['val_brier_before']:.4f} -> {cal['val_brier_after']:.4f}", ""]
    s = j(R / "e03" / f"{cfg['final_model']}_report_summary.json")
    if s:
        L += ["## E3 Table 14 (report threshold)", "| set | N rec | K | macro-AUROC (CI) | AUPRC | macro P | macro R | micro P | micro R |", "|---|---|---|---|---|---|---|---|---|"]
        for k, r in s["sets"].items():
            ci = r["macro_auroc_ci"]
            L.append(f"| {k} | {r['n_records']} | {r['n_evaluable_codes']} | {fmt(r['macro_auroc'])} ({fmt(ci[0])}-{fmt(ci[1])}) | {fmt(r['macro_auprc'])} | "
                     f"{fmt(r['macro_precision'])} | {fmt(r['macro_recall'])} | {fmt(r['micro_precision'])} | {fmt(r['micro_recall'])} |")
            for v, rv in r.get("by_variant", {}).items():
                L.append(f"| {k} variant {v} | | {rv['n_evaluable_codes']} | {fmt(rv['macro_auroc'])} | | | | | |")
        L.append("")
    for t in [j(R / "e04" / "triage_summary.json"), j(R / "e04" / "triage_summary_benchmark.json")]:
      if t:
        L += [f"## E4 triage (Table 19) - source: {t['prediction_source']}"]
        for k, r in t["sets"].items():
            L.append(f"- {k}: matrix (rows ref C/U/R, cols pred C/U/R) {r['confusion_rows_ref_cols_pred']}; "
                     f"critical sensitivity {fmt(r['critical_sensitivity'])}, under-triage {fmt(r['under_triage'])}, "
                     f"critical under-triage {fmt(r['critical_under_triage'])}, over-triage {fmt(r['over_triage'])}")
        L.append("")
    b = j(R / "e05" / "benchmark35_summary.json")
    if b:
        L += ["## E5 benchmark (Tables 20)"]
        for k, r in b["operating_points"].items():
            L.append(f"- {k}: P {fmt(r['micro_precision'])}, R {fmt(r['micro_recall'])}, F1 {fmt(r['micro_f1'])}, TP {r['total_tp']}, FP {r['total_fp']}, "
                     f"FP/case {r['fp_per_case']:.2f}, fully {r['fully_correct']}/{b['n_evaluable']}, partially {r['partially_correct']}/{b['n_evaluable']}")
        L.append("")
    for name, f in [("E8 measurement accuracy (Table 12)", R / "e08" / "measurement_accuracy.json"),
                    ("E9 baseline window", R / "e09" / "baseline_window.json"),
                    ("E7 signal baseline (Table 16)", R / "e07" / "signal_baseline.json"),
                    ("E12 latency, template narrative (Table 22)", R / "e12" / "latency_template.json"),
                    ("E12 latency, LLM narrative (Table 22)", R / "e12" / "latency_llm.json"),
                    ("E12 latency (Table 22)", R / "e12" / "latency.json")]:
        x = j(f)
        if x:
            L += [f"## {name}", "```", json.dumps(x, indent=1, default=float)[:3000], "```", ""]
    for f in sorted((R / "e10").glob("*.json")) if (R / "e10").exists() else []:
        x = j(f)
        L += ["## E10 chance control", f"- macro-AUROC {x['macro_auroc']:.3f} (95% CI {x['ci95'][0]:.3f}-{x['ci95'][1]:.3f}), permutation p = {x['perm_p_two_sided']:.3f}", ""]
    (R / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"wrote {R/'REPORT.md'}")


if __name__ == "__main__":
    main()
