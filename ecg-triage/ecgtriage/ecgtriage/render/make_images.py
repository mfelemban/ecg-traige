"""Assemble all image sets and write the evaluation-suite files (manuscript Sections 3.1 and 3.3).

Image sets
  train/val : GenECG A+B (PTB-XL folds 1-8 / 9); in-house random-style renderings of PTB-XL, CODE-15% and
              CinC 2020 records (variant 'R'); the same records in the single fixed style (variant 'F', used
              only by the 'no renderer diversity' ablation).
  test      : genecg_test        GenECG A+B of all PTB-XL fold-10 records             (internal)
              ptbxl_f10_inhouse  in-house renderings, unseen random styles, fold 10   (internal)
              ptbxl_f10_eik      ECG-Image-Kit renderings of fold 10 (never in training: cross-renderer)
              code15_test        in-house renderings of held-out CODE-15% patients    (internal)
              chapman            in-house renderings of Chapman-Shaoxing              (external population)
              benchmark35        GenECG A+B of the clinical benchmark (subset of fold 10)
  dev       : dev100             GenECG A+B of the fold-9 development records

Outputs (work/eval/): manifest.csv, labels.csv  (format of Revision_R1/code, see its README)
Usage: python -m ecgtriage.render.make_images --config my.yaml [--skip-eik] [--workers 16]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .. import config as C
from .inhouse import fixed_style, random_style, render


def genecg_paths(root: Path) -> dict:
    out = {"A": {}, "B": {}}
    for f in root.rglob("*_hr_1R.png"):
        parts = "/".join(f.parts).lower()
        v = "B" if ("dataset_b" in parts or "with_imperfections" in parts and "without" not in parts) else "A"
        out[v][str(int(f.name.split("_")[0]))] = str(f)
    return out


def _render_job(args):
    sig_path, out_path, style_kind, seed, header = args
    if Path(out_path).exists():
        return out_path
    x = np.load(sig_path).astype(np.float32)
    st = fixed_style() if style_kind == "F" else random_style(np.random.default_rng(seed))
    img, _ = render(x, st, header)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return out_path


def rid_for_manifest(source, rid):
    # PTB-XL ids stay numeric (they are also GenECG / PTB-XL+ ids); other sources are prefixed
    return rid if source == "ptbxl" else f"{source}:{rid}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--skip-eik", action="store_true")
    ap.add_argument("--eik-max", type=int, default=-1, help="limit the number of fold-10 records rendered by EIK")
    ap.add_argument("--workers", type=int)
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override)
    seed = cfg["seed"]
    idx = cfg.path("work", "index")
    rec = pd.read_csv(idx / "records.csv", dtype={"record_id": str, "patient_id": str})
    lab = pd.read_csv(idx / "labels_records.csv").set_index("key")
    bm = pd.read_csv(idx / "benchmark.csv")
    dev = pd.read_csv(idx / "development.csv")
    imgdir = C.ensure(cfg.path("work", "images"))
    rows, jobs = [], []

    def add(r, image_id, split, setname, variant, path, source=None):
        rows.append({"image_id": image_id, "record_id": rid_for_manifest(r.source, r.record_id),
                     "patient_id": r.patient_id if r.source == "ptbxl" else f"{r.source}:{r.patient_id}",
                     "source": source or r.source, "split": split, "set": setname, "variant": variant,
                     "image_path": path, "key": r.key})

    # ---------------- GenECG
    use_genecg = cfg["render"].get("use_genecg", True)
    gp = genecg_paths(cfg.path("raw", "genecg")) if use_genecg else {"A": {}, "B": {}}
    print(f"GenECG images found: A={len(gp['A'])} B={len(gp['B'])}" if use_genecg
          else "GenECG disabled (render.use_genecg: false): dev100 and benchmark35 use in-house renderings")
    ptb = rec[rec.source == "ptbxl"]
    test_sets = {"ptbxl": "ptbxl_f10_inhouse", "code15": "code15_test", "chapman": "chapman"}
    for r in ptb.itertuples():
        for v in ("A", "B"):
            if r.record_id in gp[v]:
                s = r.split
                add(r, f"genecg{v}_{r.record_id}", s, "genecg_test" if s == "test" else "", v, gp[v][r.record_id], "genecg")
    bmk, devk = set(bm.key), set(dev.key)
    for r in ptb[ptb.key.isin(bmk | devk)].itertuples():
        for v in ("A", "B"):
            if r.record_id in gp[v]:
                if r.key in bmk:
                    add(r, f"bm_genecg{v}_{r.record_id}", "test", "benchmark35", v, gp[v][r.record_id], "genecg")
                if r.key in devk:
                    add(r, f"dev_genecg{v}_{r.record_id}", "dev", "dev100", v, gp[v][r.record_id], "genecg")

    # ---------------- in-house renderings
    rs = cfg["render"]
    for i, r in enumerate(rec.itertuples()):
        if r.source == "chapman" and r.split != "test":
            continue
        base = imgdir / "inhouse" / r.source
        safe = r.record_id.replace("/", "__")
        if r.split in ("train", "val"):
            for k in range(rs["train_styles_per_record"]):
                p = str(base / "R" / f"{safe}_{k}.png")
                jobs.append((r.signal, p, "R", seed * 7919 + i * 31 + k, ""))
                add(r, f"{r.source}R{k}_{safe}", r.split, "", "R" if k == 0 else f"R{k}", p)
            if rs["render_fixed_style_too"]:
                p = str(base / "F" / f"{safe}.png")
                jobs.append((r.signal, p, "F", 0, ""))
                add(r, f"{r.source}F_{safe}", r.split, "", "F", p)
        elif r.split == "test":
            p = str(base / "T" / f"{safe}.png")
            jobs.append((r.signal, p, "R", 10 ** 7 + seed * 104729 + i, ""))   # unseen style seeds
            add(r, f"{r.source}T_{safe}", "test", test_sets[r.source], "", p)
        if not use_genecg and r.source == "ptbxl":
            # without GenECG: development records use their fold-9 random-style rendering (R0) and
            # benchmark records their fold-10 unseen-style rendering (T)
            if r.key in devk and r.split == "val":
                add(r, f"dev_inhouse_{safe}", "dev", "dev100", "R", str(base / "R" / f"{safe}_0.png"))
            if r.key in bmk and r.split == "test":
                add(r, f"bm_inhouse_{safe}", "test", "benchmark35", "T", str(base / "T" / f"{safe}.png"))
    print(f"rendering {len(jobs)} in-house images ...")
    with ProcessPoolExecutor(a.workers or rs["workers"]) as ex:
        for n, _ in enumerate(ex.map(_render_job, jobs, chunksize=32)):
            if n % 5000 == 0:
                print(f"  {n}/{len(jobs)}")

    # ---------------- ECG-Image-Kit (cross-renderer test)
    if not a.skip_eik:
        from .eik import render_ptbxl_records
        import ast  # noqa: F401
        db = pd.read_csv(cfg.path("raw", "ptbxl") / "ptbxl_database.csv", index_col="ecg_id")
        f10 = ptb[ptb.split == "test"]
        if a.eik_max > 0:
            f10 = f10.sample(min(a.eik_max, len(f10)), random_state=seed)
        fn = [db.loc[int(x), "filename_hr"] for x in f10.record_id]
        done = render_ptbxl_records(cfg.path("raw", "eik_repo"), cfg.path("raw", "ptbxl"), fn, imgdir / "eik",
                                    rs["eik"]["python"], rs["eik"]["args"], seed)
        for r in f10.itertuples():
            if r.record_id in done:
                add(r, f"eik_{r.record_id}", "test", "ptbxl_f10_eik", "", done[r.record_id])

    m = pd.DataFrame(rows)
    out = C.ensure(cfg.path("work", "eval"))
    m.drop(columns="key").to_csv(out / "manifest.csv", index=False)
    L = lab.loc[m.key].reset_index(drop=True)
    L.insert(0, "image_id", m.image_id.values)
    L.to_csv(out / "labels.csv", index=False)
    print(m.groupby(["split", "set", "source"]).size().to_string())
    print(f"wrote {out/'manifest.csv'} ({len(m)} images) and labels.csv")


if __name__ == "__main__":
    main()
