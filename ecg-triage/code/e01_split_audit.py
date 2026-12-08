"""E1 - Split and overlap audit (R1.1, R1.2, R3.1).

* counts unique patients / records / images per source and split  -> Table 3
* intersects record_id and patient_id between training/validation and every test set,
  and between every pair of test sets
* writes a cleaned manifest without the cross-test-set overlaps (drop rule in config)
* exports split files for the Supplementary Materials (File S1)

Usage:  python e01_split_audit.py [--config config/config.yaml]
Exit code 1 if any training/validation record or patient also occurs in a test set.
"""
import argparse
import itertools
import sys

import pandas as pd

from common import load_config, out_dir, p, read_manifest, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    m = read_manifest(cfg)
    res = out_dir(cfg, "e01")

    # ---- counts per source x split (Table 3)
    rows = []
    for (src, split), g in m.groupby(["source", "split"]):
        rows.append({"source": src, "split": split, "patients": g.patient_id.nunique(),
                     "records": g.record_id.nunique(), "images": len(g)})
    counts = pd.DataFrame(rows)
    counts.to_csv(res / "split_counts.csv", index=False)
    wide = counts.pivot_table(index="source", columns="split", values=["patients", "records", "images"], aggfunc="sum")
    print("\nCounts per source and split:\n", wide.fillna(0).astype(int).to_string())
    tot_train = counts[counts.split == "train"].images.sum()
    print(f"\nTotal training images: {tot_train}")

    # ---- leakage: train/val vs test
    dev = m[m.split.isin(["train", "val"])]
    issues = []
    report = {"train_val_vs_test": {}, "test_vs_test": {}}
    for s, g in m[m.split == "test"].groupby("set"):
        r_over = sorted(set(g.record_id) & set(dev.record_id) - {""})
        p_over = sorted(set(g.patient_id) & set(dev.patient_id) - {""})
        report["train_val_vs_test"][s] = {"records": r_over, "patients": p_over}
        if r_over or p_over:
            issues.append(f"{s}: {len(r_over)} records and {len(p_over)} patients also in train/val")
    # train vs val
    tr, va = m[m.split == "train"], m[m.split == "val"]
    tv_p = sorted(set(tr.patient_id) & set(va.patient_id) - {""})
    report["train_vs_val_patients"] = tv_p
    if tv_p:
        issues.append(f"train/val share {len(tv_p)} patients")

    # ---- test vs test (e.g. GenECG test vs PTB-XL fold 10)
    sets = sorted(m[m.split == "test"].set.unique())
    drop = set()
    for s1, s2 in itertools.combinations(sets, 2):
        a1 = m[(m.split == "test") & (m.set == s1)]
        a2 = m[(m.split == "test") & (m.set == s2)]
        ov = sorted(set(a1.record_id) & set(a2.record_id) - {""})
        if ov:
            report["test_vs_test"][f"{s1}|{s2}"] = ov
            print(f"overlap {s1} <-> {s2}: {ov}")
            for s in (s1, s2):
                if s in cfg.get("overlap_drop_from", []):
                    drop |= {(s, r) for r in ov}
    save_json(report, res / "overlap_report.json")

    keep = ~m.apply(lambda r: (r.set, r.record_id) in drop, axis=1)
    clean = m[keep]
    clean.to_csv(res / "manifest_clean.csv", index=False)
    print(f"dropped {int((~keep).sum())} test images to remove cross-set overlaps -> {res/'manifest_clean.csv'}")
    print("   point paths.manifest at this file before running e02-e04.")

    # ---- split files (File S1)
    sf = out_dir(cfg, "e01", "split_files")
    for (split, s), g in clean.groupby(["split", "set"]):
        name = f"{split}_{s}.csv" if s else f"{split}.csv"
        g[["source", "record_id", "patient_id", "image_id", "variant"]].to_csv(sf / name, index=False)

    # ---- LaTeX rows for Table 3
    lines = []
    for src in sorted(clean.source.unique()):
        cells = []
        for split in ["train", "val", "test"]:
            g = clean[(clean.source == src) & (clean.split == split)]
            cells += ([f"{g.patient_id.nunique():,}", f"{g.record_id.nunique():,}", f"{len(g):,}"]
                      if len(g) else ["---"] * 3)
        lines.append(f"{src} & " + " & ".join(cells) + r"\\")
    (res / "table3_rows.tex").write_text("\n".join(lines) + "\n")

    if issues:
        print("\nLEAKAGE FOUND:\n  " + "\n  ".join(issues))
        sys.exit(1)
    print("\nNo record- or patient-level overlap between train/val and any test set.")


if __name__ == "__main__":
    main()
