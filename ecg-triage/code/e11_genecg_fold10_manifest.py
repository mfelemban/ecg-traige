"""E11 - Build a larger in-domain test set: GenECG images of PTB-XL fold 10 (R3.4).

Adds rows with split=test, set=genecg_f10 to a copy of the manifest, after checking that no
fold-10 record is used for training/validation in ANY source. Labels are inherited from PTB-XL
(SCP codes with any likelihood) and appended to a copy of the labels file.

GenECG file names: set --pattern-a / --pattern-b to the path pattern of your local copy, using
{ecg_id} (int) as placeholder, e.g. "datasetA/{ecg_id:05d}.png".

Usage: python e11_genecg_fold10_manifest.py --pattern-a "A/{ecg_id:05d}.png" --pattern-b "B/{ecg_id:05d}.png"
Then point paths.manifest / paths.labels at the written files, export logits for the new
images with your inference code (or e06), and run e03.
"""
import argparse
import ast

import pandas as pd

from common import codes_from_config, load_config, out_dir, p, read_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--pattern-a", required=True)
    ap.add_argument("--pattern-b")
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    db = pd.read_csv(p(cfg, "ptbxl_dir") / "ptbxl_database.csv", index_col="ecg_id")
    f10 = db[db.strat_fold == 10]
    m = read_manifest(cfg)
    used = m[m.split.isin(["train", "val"]) & m.source.str.lower().str.contains("ptb|genecg")]
    leak = set(used.record_id) & set(map(str, f10.index))
    pats = set(used.patient_id) & set(map(str, f10.patient_id.astype(int)))
    if leak or pats:
        raise SystemExit(f"fold-10 records ({len(leak)}) or patients ({len(pats)}) occur in train/val - "
                         "GenECG fold 10 cannot be used as a test set")
    gdir = p(cfg, "genecg_dir")
    rows, lab = [], []
    for eid, r in f10.iterrows():
        scp = ast.literal_eval(r.scp_codes)
        y = {c: (1 if c in scp else 0) for c in codes}
        for v, pat in [("A", a.pattern_a), ("B", a.pattern_b)]:
            if not pat:
                continue
            path = gdir / pat.format(ecg_id=int(eid))
            if not path.exists():
                continue
            iid = f"genecg{v}_f10_{eid}"
            rows.append({"image_id": iid, "record_id": str(eid), "patient_id": str(int(r.patient_id)),
                         "source": "genecg", "split": "test", "set": "genecg_f10", "variant": v,
                         "image_path": str(path)})
            lab.append({"image_id": iid, **y})
    print(f"{len(rows)} images from {f10.shape[0]} fold-10 records")
    new_m = pd.concat([m, pd.DataFrame(rows)], ignore_index=True)
    labels = pd.read_csv(p(cfg, "labels"), dtype={"image_id": str})
    new_l = pd.concat([labels, pd.DataFrame(lab)], ignore_index=True)
    d = out_dir(cfg, "e11")
    new_m.to_csv(d / "manifest_with_genecg_f10.csv", index=False)
    new_l.to_csv(d / "labels_with_genecg_f10.csv", index=False)
    print(f"wrote {d}/manifest_with_genecg_f10.csv and labels_with_genecg_f10.csv")


if __name__ == "__main__":
    main()
