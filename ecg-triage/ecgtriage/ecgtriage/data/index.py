"""Build the unified record index (manuscript Sections 3.1-3.4).

Outputs in work/index/:
  codes.txt              the K SCP-ECG codes predicted by the model
  records.csv            one row per ECG record: source, record_id, patient_id, split, fold, ...
  labels_records.csv     record_key x K codes (1/0/NaN = not annotated by that source)
  benchmark.csv          clinical benchmark (PTB-XL fold 10, human-validated, critical + benign)
  development.csv        development records (PTB-XL fold 9) used to design Layers 1-3 and fusion
and a signal cache work/signals/<source>/<record>.npy  (12 x 5000, mV, 500 Hz, float16).

Usage:  python -m ecgtriage.data.index --config my.yaml [--sources ptbxl code15 cinc2020 chapman] [--workers 16]
"""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from . import sources as S
from .labelmap import label_row


def key(source, rid):
    return f"{source}:{rid}"


def _hash01(s: str, seed: int) -> float:
    return int(hashlib.sha1(f"{seed}:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def choose_codes(ptb: pd.DataFrame, cfg) -> list[str]:
    tr = ptb[ptb.fold.isin(cfg["splits"]["ptbxl"]["train_folds"])]
    cnt = pd.Series([c for s in tr.codes for c in s]).value_counts()
    K = cfg["labels"]["n_codes"]
    codes = list(cnt.index[:K])
    for c in ["NORM"] + list(cfg["labels"].get("include_always", [])):   # NORM is needed for the benign benchmark
        if c not in codes and c in cnt.index:
            codes.append(c)
    return codes


def _cache_one(args):
    source, rid, ref, root, out = args
    out = Path(out)
    if out.exists():
        return rid, True, ""
    try:
        if source == "ptbxl":
            x, fs = S.load_ptbxl(Path(root), ref)
        elif source == "code15":
            x, fs = S.load_code15(Path(root), ref, rid)
        elif source == "cinc2020":
            x, fs = S.load_cinc2020(Path(root), ref)
        elif source == "chapman":
            x, fs = S.load_chapman(Path(root), ref)
        if x.shape[1] / fs < 9.5:
            return rid, False, "shorter than 10 s"
        y = S.to_500hz_10s(x, fs)
        if not np.isfinite(y).all() or np.abs(y).max() == 0:
            return rid, False, "invalid signal"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, y.astype(np.float16))
        return rid, True, ""
    except Exception as e:  # noqa: BLE001
        return rid, False, repr(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--sources", nargs="*", default=["ptbxl", "code15", "cinc2020", "chapman"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override)
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    out = C.ensure(cfg.path("work", "index"))
    sigdir = cfg.path("work", "signals")

    # ---------------- read metadata
    rows = list(S.iter_ptbxl(cfg.path("raw", "ptbxl")))
    ptb = pd.DataFrame(rows)
    codes = choose_codes(ptb, cfg)
    (out / "codes.txt").write_text("\n".join(codes) + "\n")
    st = cfg.path("raw", "ptbxl") / "scp_statements.csv"
    if st.exists():
        d = pd.read_csv(st, index_col=0)
        pd.DataFrame({"code": d.index, "description": d.description.values}).to_csv(out / "scp_descriptions.csv", index=False)
    print(f"{len(codes)} codes: {' '.join(codes)}")
    frames = [ptb]
    if "code15" in a.sources:
        frames.append(pd.DataFrame(S.iter_code15(cfg.path("raw", "code15"), cfg["splits"]["code15"]["parts"])))
    if "cinc2020" in a.sources:
        frames.append(pd.DataFrame(S.iter_cinc2020(cfg.path("raw", "cinc2020"), cfg["splits"]["cinc2020"]["subsets"])))
    if "chapman" in a.sources:
        frames.append(pd.DataFrame(S.iter_chapman(cfg.path("raw", "chapman"))))
    rec = pd.concat(frames, ignore_index=True)
    rec["key"] = [key(s, r) for s, r in zip(rec.source, rec.record_id)]

    # ---------------- splits (patient level)
    sp = cfg["splits"]
    split = pd.Series("", index=rec.index)
    m = rec.source == "ptbxl"
    split[m & rec.fold.isin(sp["ptbxl"]["train_folds"])] = "train"
    split[m & rec.fold.isin(sp["ptbxl"]["val_folds"])] = "val"
    split[m & rec.fold.isin(sp["ptbxl"]["test_folds"])] = "test"
    # CODE-15%: patients hashed into test / val / train. The whole pool is cached first and the usable
    # (>= 10 s) records are sampled to the configured sizes afterwards (about 60% of CODE-15% exams are ~7 s,
    # so sampling before the length check would leave far fewer records than configured).
    m = rec.source == "code15"
    if m.any():
        h = rec.loc[m, "patient_id"].map(lambda p: _hash01(p, seed))
        pool = {"test": h < 0.05, "val": (h >= 0.05) & (h < 0.10), "train": h >= 0.10}
        for s, mk in pool.items():
            split[rec.loc[m][mk.values].index.to_numpy()] = s
    m = rec.source == "cinc2020"
    if m.any():
        h = rec.loc[m, "record_id"].map(lambda p: _hash01(p, seed))
        split[m] = np.where(h < sp["cinc2020"]["val_fraction"], "val", "train")
    m = rec.source == "chapman"
    if m.any():
        idx = rec.loc[m].index.to_numpy()
        n = sp["chapman"]["n_test"]
        pick = idx if n < 0 else rng.choice(idx, size=min(n, len(idx)), replace=False)
        split[pick] = "test"
    rec["split"] = split
    rec = rec[rec.split != ""].copy()

    # ---------------- signal cache
    roots = {s: str(cfg.path("raw", s)) for s in ["ptbxl", "code15", "cinc2020", "chapman"]}
    jobs = [(r.source, r.record_id, r.ref, roots[r.source], str(sigdir / r.source / f"{r.record_id}.npy"))
            for r in rec.itertuples()]
    ok, why = {}, {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (rid, good, msg) in enumerate(ex.map(_cache_one, jobs, chunksize=64)):
            ok[jobs[i][0], rid] = good
            if not good:
                why[f"{jobs[i][0]}:{rid}"] = msg
            if i % 5000 == 0:
                print(f"  cached {i}/{len(jobs)}")
    rec["usable"] = [ok[(s, r)] for s, r in zip(rec.source, rec.record_id)]
    pd.Series(why, name="reason").to_csv(out / "excluded_records.csv")
    print(f"excluded {(~rec.usable).sum()} records (see excluded_records.csv)")
    rec = rec[rec.usable].drop(columns="usable")
    if (rec.source == "code15").any():          # sample usable CODE-15% records to the configured sizes
        keep = rec.source != "code15"
        for s in ("test", "val", "train"):
            idx = rec.index[(rec.source == "code15") & (rec.split == s)].to_numpy()
            n = sp["code15"][f"n_{s}"]
            keep[rng.choice(idx, size=min(n, len(idx)), replace=False)] = True
        rec = rec[keep].copy()
    rec["signal"] = [str(sigdir / s / f"{r}.npy") for s, r in zip(rec.source, rec.record_id)]

    # ---------------- labels
    lab = pd.DataFrame([label_row(s, c, codes) for s, c in zip(rec.source, rec.codes)], index=rec.key)
    lab.index.name = "key"
    lab.to_csv(out / "labels_records.csv")
    rec.drop(columns="codes").to_csv(out / "records.csv", index=False)

    # ---------------- development set (fold 9) and clinical benchmark (fold 10)
    tiers = pd.read_csv(C.REPO / "configs" / "triage_map.csv", comment="#").set_index("code").tier
    crit = [c for c in codes if tiers.get(c) == "CRITICAL"]
    ptb_rec = rec[rec.source == "ptbxl"]
    dv = ptb_rec[ptb_rec.fold.isin(sp["ptbxl"]["val_folds"])]
    dev = dv.sample(min(cfg["development"]["n_records"], len(dv)), random_state=seed)
    dev[["key", "record_id"]].to_csv(out / "development.csv", index=False)
    t = ptb_rec[ptb_rec.fold.isin(sp["ptbxl"]["test_folds"])]
    if cfg["benchmark"]["require_validated_by_human"]:
        t = t[t.validated_by_human]
    L = lab.loc[t.key]
    is_crit = (L[crit] == 1).any(axis=1).values
    is_norm = ((L["NORM"] == 1) & (L.drop(columns=[c for c in ["NORM", "SR"] if c in L]).fillna(0).sum(axis=1) == 0)).values
    # critical cases: round-robin over the critical codes present, so that territories are represented
    ck = t[is_crit].sample(frac=1, random_state=seed)
    pools = {c: [k for k in ck.key if L.loc[k, c] == 1] for c in crit}
    chosen, n_crit = [], cfg["benchmark"]["n_critical"]
    while len(chosen) < n_crit:
        progressed = False
        for c in crit:
            nxt = next((k for k in pools[c] if k not in chosen), None)
            if nxt is not None and len(chosen) < n_crit:
                chosen.append(nxt); progressed = True
        if not progressed:
            break
    nb = min(cfg["benchmark"]["n_benign"], int(is_norm.sum()))
    if nb < cfg["benchmark"]["n_benign"]:
        print(f"warning: only {nb} benign candidates in the test fold")
    benign = t[is_norm].sample(nb, random_state=seed).key.tolist()
    bm = pd.DataFrame({"key": chosen + benign, "group": ["critical"] * len(chosen) + ["benign"] * len(benign)})
    bm.to_csv(out / "benchmark.csv", index=False)

    # ---------------- summary (Table 3)
    tab = rec.groupby(["source", "split"]).agg(patients=("patient_id", "nunique"), records=("record_id", "nunique"))
    tab.to_csv(out / "split_counts_records.csv")
    print(tab.to_string())
    print(f"benchmark: {len(chosen)} critical + {len(benign)} benign; development: {len(dev)} records")


if __name__ == "__main__":
    main()
