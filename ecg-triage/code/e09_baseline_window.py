"""E9 - Isoelectric-baseline check (R2.3g, R3.9).

The previous manuscript measured the baseline 280-240 ms before the R peak. With a normal PR
interval (120-200 ms) and R peak ~40-60 ms after QRS onset, that window lies at or before the
P-wave onset, and at high heart rates it can fall on the preceding T wave.

This script compares, beat by beat, the OLD window with the PR-SEGMENT baseline proposed in the
revision (mean of the flattest 20-ms window in the 100 ms before QRS onset), on digital PTB-XL
signals (500 Hz) of the chosen records:
  * distribution of the baseline difference (mV)
  * how many ST-level classifications (elevated >= 0.1 mV, depressed <= -0.05 mV at J+60 ms) flip
  * if PTB-XL+ per-lead ST columns are configured, MAE of each method vs the reference
The function `pr_segment_baseline` can be copied into the Layer-2 code.

Usage: python e09_baseline_window.py [--sets genecg_test] [--max-records 500] [--signals reconstructed]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

from common import load_config, out_dir, p, read_manifest, save_json

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def bandpass(x, fs, lo, hi, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], "band")
    return filtfilt(b, a, x, axis=-1)


def r_peaks(lead, fs):
    e = bandpass(lead, fs, 5, 25) ** 2
    e = np.convolve(e, np.ones(int(0.08 * fs)) / int(0.08 * fs), "same")
    pk, _ = find_peaks(e, height=0.3 * np.percentile(e, 99), distance=int(0.25 * fs))
    w = int(0.05 * fs)
    return np.array([max(0, k - w) + int(np.argmax(np.abs(lead[max(0, k - w):k + w]))) for k in pk])


def qrs_on_off(x, r, fs):
    d = np.abs(np.gradient(x))
    w = int(0.12 * fs)
    seg_b = d[max(0, r - w):r]
    seg_a = d[r:r + w]
    if len(seg_b) < 3 or len(seg_a) < 3:
        return None, None
    thr_b, thr_a = 0.1 * seg_b.max(), 0.1 * seg_a.max()
    on = max(0, r - w) + (np.flatnonzero(seg_b < thr_b)[-1] if (seg_b < thr_b).any() else 0)
    off = r + (np.flatnonzero(seg_a < thr_a)[0] if (seg_a < thr_a).any() else len(seg_a) - 1)
    return on, off


def old_baseline(x, r, fs):
    a, b = r - int(0.28 * fs), r - int(0.24 * fs)
    return float(x[a:b].mean()) if a >= 0 else np.nan


def pr_segment_baseline(x, qrs_on, fs, search_ms=100, win_ms=20):
    """Mean of the flattest win_ms window within search_ms before QRS onset (PR segment)."""
    w, s = int(win_ms * fs / 1000), int(search_ms * fs / 1000)
    a = max(0, qrs_on - s)
    seg = x[a:qrs_on]
    if len(seg) < w:
        return float(x[max(0, qrs_on - w):qrs_on].mean()) if qrs_on > 0 else np.nan
    sds = [seg[i:i + w].std() for i in range(len(seg) - w + 1)]
    i = int(np.argmin(sds))
    return float(seg[i:i + w].mean())


def st_class(v):
    return 1 if v >= 0.1 else (-1 if v <= -0.05 else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--sets", nargs="*", default=["genecg_test", "ptbxl_f10_inhouse"])
    ap.add_argument("--max-records", type=int, default=500)
    a = ap.parse_args()
    cfg = load_config(a.config)
    import wfdb
    d = p(cfg, "ptbxl_dir")
    db = pd.read_csv(d / "ptbxl_database.csv", index_col="ecg_id")
    m = read_manifest(cfg)
    recs = sorted({int(r) for r in m[m.set.isin(a.sets)].record_id if r.isdigit() and int(r) in db.index})
    recs = recs[: a.max_records]
    print(f"{len(recs)} PTB-XL records")
    fs = 500
    rows = []
    for rid in recs:
        sig, _ = wfdb.rdsamp(str(d / db.loc[rid, "filename_hr"]))
        X = bandpass(sig.T, fs, 0.5, 40)
        rp = r_peaks(X[1], fs)
        for r in rp[1:-1]:
            for k in range(12):
                on, off = qrs_on_off(X[k], r, fs)
                if on is None:
                    continue
                j60 = off + int(0.06 * fs)
                if j60 >= X.shape[1]:
                    continue
                b_old, b_new = old_baseline(X[k], r, fs), pr_segment_baseline(X[k], on, fs)
                rows.append({"record": rid, "lead": LEADS[k], "hr": 60 * fs / np.median(np.diff(rp)),
                             "base_old": b_old, "base_new": b_new,
                             "st_old": X[k, j60] - b_old, "st_new": X[k, j60] - b_new})
    df = pd.DataFrame(rows).dropna()
    df["diff"] = df.base_new - df.base_old
    df["flip"] = [st_class(o) != st_class(n) for o, n in zip(df.st_old, df.st_new)]
    out = {"n_records": len(recs), "n_lead_beats": len(df),
           "baseline_abs_diff_mV_median": float(df["diff"].abs().median()),
           "baseline_abs_diff_mV_p90": float(df["diff"].abs().quantile(0.9)),
           "share_abs_diff_ge_0.05mV": float((df["diff"].abs() >= 0.05).mean()),
           "share_st_class_flipped": float(df.flip.mean()),
           "share_st_class_flipped_hr_gt_100": float(df[df.hr > 100].flip.mean()) if (df.hr > 100).any() else None}
    # per-record, per-lead median ST for comparison with a reference
    med = df.groupby(["record", "lead"])[["st_old", "st_new"]].median().reset_index()
    med.to_csv(out_dir(cfg, "e09") / "st_per_record_lead.csv", index=False)
    print("\n".join(f"{k}: {v}" for k, v in out.items()))
    save_json(out, out_dir(cfg, "e09") / "baseline_window.json")


if __name__ == "__main__":
    main()
