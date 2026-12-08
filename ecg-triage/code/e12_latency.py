"""E12 - Latency per pipeline component, with template vs LLM narrative (R1.6).

Requires pipeline_adapter.py to be filled in. Times each component over N images and writes the
median (range) per component for Table 22.

Usage: python e12_latency.py --images path1.pdf path2.png ... [--repeats 3] [--no-llm]
"""
import argparse
import statistics
import time

import pipeline_adapter as P
from common import load_config, out_dir, save_json


def timed(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return r, 1000 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    T = {k: [] for k in ["layer1", "layer2", "layer3", "cnn_single", "cnn_mc20", "fusion_triage_template",
                         "total_template", "llm_narrative", "total_llm"]}
    from fusion import fuse  # noqa: F401  (fusion cost is negligible; included in triage step)
    for img in a.images:
        for _ in range(a.repeats):
            (mask, C, pre), t1 = timed(P.layer1, img)
            meas, t2 = timed(P.layer2, mask, pre)
            rules, t3 = timed(P.layer3, meas)
            _, tc1 = timed(P.cnn, img, 0)
            probs, tc20 = timed(P.cnn, img, 20)
            (tier, codes, txt), tf = timed(P.triage_and_template_narrative, {"cnn": probs, "rules": rules}, meas)
            for k, v in zip(["layer1", "layer2", "layer3", "cnn_single", "cnn_mc20", "fusion_triage_template"],
                            [t1, t2, t3, tc1, tc20, tf]):
                T[k].append(v)
            T["total_template"].append(t1 + t2 + t3 + tc20 + tf)
            if not a.no_llm:
                _, tl = timed(P.llm_narrative, {"cnn": probs, "rules": rules}, meas, tier)
                T["llm_narrative"].append(tl)
                T["total_llm"].append(t1 + t2 + t3 + tc20 + tf + tl)
    out = {k: {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)} for k, v in T.items() if v}
    for k, v in out.items():
        print(f"{k:24s} {v['median']:9.0f} ms ({v['min']:.0f}-{v['max']:.0f})")
    save_json(out, out_dir(cfg, "e12") / "latency.json")


if __name__ == "__main__":
    main()
