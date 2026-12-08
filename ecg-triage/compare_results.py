"""Compare a reproduction with the results reported in the paper.

  python compare_results.py <root>/work/eval/results <BUNDLE>/eval/results_reported [--tol 0.002]

Walks every JSON file present in both trees and reports numeric values that differ by more than --tol.
"""
import argparse, json, math
from pathlib import Path

def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from flat(v, f"{pre}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield pre, float(x)

ap = argparse.ArgumentParser(); ap.add_argument("new"); ap.add_argument("ref"); ap.add_argument("--tol", type=float, default=0.002)
a = ap.parse_args(); new, ref = Path(a.new), Path(a.ref)
n_files = n_vals = n_bad = 0
for r in sorted(ref.rglob("*.json")):
    q = new / r.relative_to(ref)
    if not q.exists():
        print(f"[missing] {r.relative_to(ref)}"); continue
    A, B = dict(flat(json.load(open(q)))), dict(flat(json.load(open(r))))
    n_files += 1
    for k in B:
        if k not in A: continue
        n_vals += 1
        x, y = A[k], B[k]
        if (math.isnan(x) and math.isnan(y)): continue
        if abs(x - y) > a.tol * max(1.0, abs(y)):
            n_bad += 1; print(f"[diff] {r.relative_to(ref)}{k}: reproduced {x:.4g} vs reported {y:.4g}")
print(f"\n{n_files} result files, {n_vals} values compared, {n_bad} outside tolerance {a.tol}")
