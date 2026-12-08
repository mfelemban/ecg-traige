"""E12 - end-to-end latency per component (CPU by default), template vs LLM narrative.
  CUDA_VISIBLE_DEVICES= python -m ecgtriage.eval.latency --config my.yaml --n 20 [--llm]
Writes work/eval/results/e12/latency.json (format read by Revision_R1/code/make_tables.py).
"""
from __future__ import annotations

import argparse
import statistics

import pandas as pd

from .. import config as C
from ..pipeline import predict_one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--set", default="genecg_test")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--experiment", default="final_nogenecg")
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    ov = a.override + ([f"narrative.llm={'true' if a.llm else 'false'}"])
    cfg = C.load(a.config, ov)
    ev = cfg.path("work", "eval")
    man = pd.read_csv(ev / "manifest.csv", dtype=str).fillna("")
    imgs = man[(man.set == a.set) & (man.variant.isin(["A", ""]))].image_path.head(a.n).tolist()
    predict_one(cfg, imgs[0], 20, model_name=a.experiment)       # warm-up (model load, caches)
    T = {}
    for p in imgs:
        r = predict_one(cfg, p, 20, model_name=a.experiment)
        t = r["timing_s"]
        tot = t["layer1"] + t["layer2"] + t["layer3"] + t["cnn_mc"] + t["fusion_triage"] + t["narrative"]
        for k, v in {**{k: v for k, v in t.items() if k != "load_model"}, "total": tot}.items():
            T.setdefault(k, []).append(1000 * v)
    out = {k: {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)} for k, v in T.items()}
    out["narrative_mode"] = "llm" if a.llm else "template"
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:16s} {v['median']:8.0f} ms ({v['min']:.0f}-{v['max']:.0f})")
    C.dump_json(out, C.ensure(ev / "results" / "e12") / f"latency_{'llm' if a.llm else 'template'}.json")


if __name__ == "__main__":
    main()
