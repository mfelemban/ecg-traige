"""E8 - Accuracy of Layer-2 measurements against PTB-XL+ reference features (R2.3e, R2.4a).

Inputs
  paths.layer2_measurements : CSV exported from your Layer 2, one row per image:
      image_id, hr, pr, qrs, qt, qtc, axis, p_present (0/1, lead II),
      st_elev (0/1: any lead >= 0.1 mV), st_dep (0/1: any lead <= -0.05 mV)
      (missing measurements left empty)
  paths.ptbxl_plus_features : e.g. features/unig_features.csv from PTB-XL+ (PhysioNet)
  config.ptbxl_plus_columns : maps our names to the PTB-XL+ column headers
                              (look them up in features/feature_description.csv)
Outputs: results/e08/measurement_accuracy.json and a LaTeX block for Table 12.
"""
import argparse

import numpy as np
import pandas as pd

from common import fmt, load_config, out_dir, p, read_manifest, save_json

NUM = [("hr", "Heart rate (bpm)"), ("pr", "PR interval (ms)"), ("qrs", "QRS duration (ms)"),
       ("qt", "QT interval (ms)"), ("qtc", "QTc (ms)"), ("axis", "QRS axis (deg)")]


def axis_diff(a, b):
    d = (a - b + 180) % 360 - 180
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--sets", nargs="*", default=["genecg_test"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    col = cfg["ptbxl_plus_columns"]
    m = read_manifest(cfg)
    g = m[m.set.isin(a.sets)]
    meas = pd.read_csv(p(cfg, "layer2_measurements"), dtype={"image_id": str}).set_index("image_id")
    ref = pd.read_csv(p(cfg, "ptbxl_plus_features"))
    ref = ref.set_index(ref[col["record_id"]].astype(int).astype(str))
    g = g[g.image_id.isin(meas.index) & g.record_id.isin(ref.index)]
    print(f"{len(g)} images with measurements and PTB-XL+ reference")
    out, tex = {}, []
    for var, gv in [("all", g)] + list(g.groupby("variant")):
        if var == "":
            continue
        L = meas.loc[gv.image_id]
        R = ref.loc[gv.record_id]
        r = {"n": int(len(gv))}
        for k, _ in NUM:
            if k not in L or col.get(k) not in R:
                continue
            x, y = L[k].values.astype(float), R[col[k]].values.astype(float)
            d = axis_diff(x, y) if k == "axis" else x - y
            ok = ~np.isnan(d)
            r[k] = {"n": int(ok.sum()), "mae": float(np.abs(d[ok]).mean()) if ok.any() else np.nan,
                    "bias": float(d[ok].mean()) if ok.any() else np.nan,
                    "sd": float(d[ok].std()) if ok.any() else np.nan,
                    "within_10ms_or_5bpm": float((np.abs(d[ok]) <= (5 if k == "hr" else 10)).mean()) if ok.any() else np.nan}
        if "p_present" in L and col.get("p_amp_ii") in R:
            refp = (np.abs(R[col["p_amp_ii"]].values.astype(float)) > 0.05).astype(int)
            pp = L.p_present.values
            ok = ~np.isnan(pp.astype(float))
            r["p_present_accuracy"] = float((pp[ok].astype(int) == refp[ok]).mean())
        st_cols = col.get("st_cols") or []
        if st_cols and "st_elev" in L:
            st = R[st_cols].values.astype(float)
            r["st_elev_accuracy"] = float((L.st_elev.values.astype(int) == (np.nanmax(st, 1) >= 0.1)).mean())
            r["st_dep_accuracy"] = float((L.st_dep.values.astype(int) == (np.nanmin(st, 1) <= -0.05)).mean())
        out[var] = r
        print(var, {k: (v["mae"] if isinstance(v, dict) else v) for k, v in r.items()})
    for k, name in NUM:
        A, B = out.get("A", {}).get(k, {}), out.get("B", {}).get(k, {})
        tex.append(f"{name} & {fmt(A.get('mae'),1)} & {fmt(B.get('mae'),1)} & {fmt(A.get('bias'),1)}\\\\")
    save_json(out, out_dir(cfg, "e08") / "measurement_accuracy.json")
    (out_dir(cfg, "e08") / "table12_rows.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
