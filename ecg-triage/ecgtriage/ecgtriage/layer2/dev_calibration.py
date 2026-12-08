"""Estimate systematic biases of image-derived intervals on the DEVELOPMENT set only (PTB-XL fold 9,
GenECG A+B images of the development records) against PTB-XL+ reference features, and save
work/index/measurement_bias.json (median signed error per interval, ms). Applied by the pipeline
before the rules. Test data are never used.
    python -m ecgtriage.layer2.dev_calibration --config my.yaml
"""
import argparse
import json

import numpy as np
import pandas as pd

from .. import config as C
from ..eval.run_suite import ptbxl_plus_columns
from ..layer1 import preprocess as L1
from .digitize import digitize
from .measure import measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override)
    man = pd.read_csv(cfg.path("work", "eval") / "manifest.csv", dtype=str).fillna("")
    dev = man[(man.split == "dev") & (man.set == "dev100")]
    cols = ptbxl_plus_columns(cfg)
    ref = pd.read_csv(cfg.path("raw", "ptbxl_plus") / "features" / "unig_features.csv")
    ref = ref.set_index(ref[cols["record_id"]].astype(int).astype(str))
    err = {"qrs_ms": [], "pr_ms": [], "qt_ms": []}
    key = {"qrs_ms": "qrs", "pr_ms": "pr", "qt_ms": "qt"}
    for r in dev.itertuples():
        if r.record_id not in ref.index:
            continue
        l1 = L1.run(r.image_path)
        if not l1["ok"]:
            continue
        d = digitize(l1["mask"], l1["page"])
        if not d["ok"]:
            continue
        g = measure(d["signal"])["global"]
        for k in err:
            c = cols.get(key[k])
            if c and np.isfinite(g.get(k, np.nan)) and np.isfinite(ref.loc[r.record_id, c]):
                err[k].append(g[k] - float(ref.loc[r.record_id, c]))
    bias = {k: float(np.median(v)) if len(v) >= 5 else 0.0 for k, v in err.items()}
    bias["n"] = {k: len(v) for k, v in err.items()}
    out = cfg.path("work", "index") / "measurement_bias.json"
    out.write_text(json.dumps(bias, indent=2))
    print(f"development-set interval bias (ms): {bias} -> {out}")


if __name__ == "__main__":
    main()
