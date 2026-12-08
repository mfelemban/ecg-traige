"""Bridge to the evaluation suite in Revision_R1/code (E1-E14). Writes a suite config that points to the
files produced by ecgtriage and runs the analyses that do not need training.

  python -m ecgtriage.eval.run_suite --config my.yaml            # writes code/config/config_ecgtriage.yaml and runs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from .. import config as C

SUITE = C.REPO.parent / "code"


def ptbxl_plus_columns(cfg) -> dict:
    """Best-effort detection of the PTB-XL+ (Uni-G) column names from features/feature_description.csv."""
    root = cfg.path("raw", "ptbxl_plus") / "features"
    feat = root / "unig_features.csv"
    cols = {"record_id": "ecg_id"}
    if not feat.exists():
        return cols
    head = list(pd.read_csv(feat, nrows=0).columns)
    cols["record_id"] = next((c for c in head if c.lower() in ("ecg_id", "ecgid", "id")), head[0])
    want = {"hr": ["heart rate", "hr_"], "pr": ["pr interval", "pr_int"], "qrs": ["qrs duration", "qrs_dur"],
            "qt": ["qt interval", "qt_int"], "qtc": ["bazett", "qtc"], "axis": ["qrs axis", "qrs_axis", "frontal"],
            "p_amp_ii": ["p_amp_ii", "p amplitude"]}
    desc = root / "feature_description.csv"
    dd = pd.read_csv(desc) if desc.exists() else pd.DataFrame()
    text = {c: c.lower() for c in head}
    if not dd.empty:
        name_col = dd.columns[0]
        dcol = next((c for c in dd.columns if "desc" in c.lower()), dd.columns[-1])
        for _, r in dd.iterrows():
            if r[name_col] in text:
                text[r[name_col]] += " " + str(r[dcol]).lower()
    for k, keys in want.items():
        cands = [c for c in head if any(s in text[c] for s in keys) and ("global" in text[c] or k in ("p_amp_ii", "axis"))]
        if k == "qt":
            cands = [c for c in cands if "bazett" not in text[c] and "corr" not in text[c] and "qtc" not in text[c]]
        if k == "p_amp_ii":
            cands = [c for c in head if "p_amp" in c.lower() and c.lower().endswith("_ii")] or cands
        if cands:
            cols[k] = cands[0]
    st = [c for c in head if c.lower().startswith("st_amp") or "st_elev" in c.lower()]
    cols["st_cols"] = st[:12]
    return cols


def write_suite_config(cfg) -> Path:
    base = yaml.safe_load(open(SUITE / "config" / "config.yaml"))
    ev = cfg.path("work", "eval")
    codes = (cfg.path("work", "index") / "codes.txt").read_text().split()
    base["base_dir"] = str(ev)
    base["paths"] = {"manifest": str(ev / "manifest.csv"), "labels": str(ev / "labels.csv"), "results": str(ev / "results"),
                     "predictions_dir": str(ev / "predictions"), "pipeline_output": str(ev / "pipeline_output.csv"),
                     "layer2_measurements": str(ev / "layer2_measurements.csv"),
                     "ptbxl_plus_features": str(cfg.path("raw", "ptbxl_plus") / "features" / "unig_features.csv"),
                     "ptbxl_dir": str(cfg.path("raw", "ptbxl")), "reconstructed_signals_dir": str(ev / "reconstructed"),
                     "genecg_dir": str(cfg.path("raw", "genecg")), "rule_scores": str(ev / "rule_scores.csv")}
    base["codes"] = codes
    base["exclude_benchmark_records_from"] = ["ptbxl_f10_inhouse", "ptbxl_f10_eik"]   # R2: no development case in test results
    base["thresholds"] = dict(cfg["thresholds"])
    base["test_sets"] = {
        "genecg_test": {"label": "GenECG, PTB-XL fold 10 (internal)", "stage": "internal"},
        "ptbxl_f10_inhouse": {"label": "PTB-XL fold 10, in-house renderer, unseen styles (internal)", "stage": "internal"},
        "ptbxl_f10_eik": {"label": "PTB-XL fold 10, ECG-Image-Kit (unseen renderer)", "stage": "internal"},
        "code15_test": {"label": "CODE-15% held-out patients (internal)", "stage": "internal"},
        "chapman": {"label": "Chapman-Shaoxing (external)", "stage": "external"},
        "benchmark35": {"label": "Clinical benchmark, fold 10 (test)", "stage": "internal"}}
    E = cfg.get("eval", {})
    if E.get("final_model"):
        base["final_model"] = E["final_model"]
    for name in E.get("drop_sets", []):
        base["test_sets"].pop(name, None)
    base["overlap_drop_from"] = []          # fold-10 sets share records by design (same ECGs, different renderers)
    base["benchmark_exclude"] = []
    base["ptbxl_plus_columns"] = ptbxl_plus_columns(cfg)
    base["ablation"]["img_size"] = cfg["model"]["img_h"]
    out = SUITE / "config" / "config_ecgtriage.yaml"
    yaml.safe_dump(base, open(out, "w"), sort_keys=False)
    print(f"wrote {out}\nPTB-XL+ columns detected: {base['ptbxl_plus_columns']}  <- check against feature_description.csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override)
    sc = write_suite_config(cfg)
    if a.no_run:
        return
    py = sys.executable
    E = cfg.get("eval", {})
    meas_set = E.get("measurement_set", "genecg_test")
    steps = [
        ["e01_split_audit.py"],
        ["e02_calibration.py", "--per-class-thresholds"],
        ["e03_evaluate.py", "--threshold", "report"], ["e03_evaluate.py", "--threshold", "safety"],
        ["e04_triage.py"], ["e04_triage.py", "--sets", "benchmark35", "--all-codes"],
        ["e05_benchmark.py", "--split", "test"],
        ["e08_measurement_accuracy.py", "--sets", meas_set],
        ["e09_baseline_window.py", "--sets", meas_set],
        ["e10_chance_test.py", "--set", meas_set],
        ["e14_sensitivity.py", "--split", "dev"],
        ["e15_component_ablation.py"],
        ["e07_signal_baseline.py", "evaluate", "--sets", "ptbxl_f10_inhouse", "ptbxl_f10_eik", "benchmark35"],
    ]
    for model in E.get("ablation_models", ["convnext_genecg_aug", "convnext_4src_noaug"]):
        if (cfg.path("work", "eval") / "predictions" / f"{model}.csv").exists():
            steps += [["e02_calibration.py", "--model", model], ["e03_evaluate.py", "--model", model]]
    for st in steps:
        print("\n==== " + " ".join(st), flush=True)
        r = subprocess.run([py, st[0], "--config", str(sc), *st[1:]], cwd=SUITE)
        if r.returncode and st[0] == "e01_split_audit.py":
            print("!! leakage detected by E1 - fix the splits before interpreting any result"); break
    subprocess.run([py, "make_tables.py", "--config", str(sc)], cwd=SUITE)


if __name__ == "__main__":
    main()
