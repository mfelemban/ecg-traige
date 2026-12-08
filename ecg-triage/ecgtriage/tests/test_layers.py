"""Round-trip tests of renderer -> Layer 1 -> Layer 2 -> Layer 3 on synthetic ECGs with known ground truth.
    python tests/test_layers.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from synthetic import synth  # noqa: E402
from ecgtriage.layer1 import preprocess as L1  # noqa: E402
from ecgtriage.layer2.digitize import digitize  # noqa: E402
from ecgtriage.layer2.measure import flat, measure  # noqa: E402
from ecgtriage.layer3.rules import evaluate  # noqa: E402
from ecgtriage.render.inhouse import fixed_style, random_style, render  # noqa: E402

CODES = ("NORM SR IMI ASMI INJAS INJIN STE_ STD_ LNGQT LVH 1AVB 3AVB WPW CLBBB CRBBB IRBBB IVCD LAFB AFIB AFLT "
         "STACH SBRAD SARRH PAC PVC").split()


def pipeline(sig, style):
    img, lay = render(sig, style)
    r = L1.run(img)
    assert r["ok"], "layer 1 failed"
    d = digitize(r["mask"], r["page"])
    assert d["ok"], d.get("reason")
    return d, lay


def test_calibration(n=30):
    s, _ = synth()
    bad = 0
    for i in range(n):
        st = random_style(np.random.default_rng(i))
        d, lay = pipeline(s, st)
        if abs(d["px_per_mm"] / lay["px_per_mm"] - 1) > 0.02 or abs(d["x0"] - lay["x0"]) > 0.02 * 25 * lay["px_per_mm"]:
            bad += 1
    assert bad <= n * 0.1, f"calibration failed on {bad}/{n} styles"
    print(f"calibration ok on {n - bad}/{n} random styles")


def test_measurements():
    errs = {k: [] for k in ("hr", "qrs", "qt", "pr")}
    for i, kw in enumerate([dict(hr=60), dict(hr=90, pr=0.2), dict(hr=50, qt=0.46), dict(hr=75, qrs=0.11), dict(hr=110, qt=0.3)]):
        s, tr = synth(**kw, seed=i)
        d, _ = pipeline(s, random_style(np.random.default_rng(100 + i)))
        f = flat(measure(d["signal"]))
        for k in errs:
            errs[k].append(abs(f[k] - tr[k]))
    mae = {k: float(np.nanmean(v)) for k, v in errs.items()}
    print("image-derived measurement MAE:", {k: round(v, 1) for k, v in mae.items()})
    assert mae["hr"] < 5 and mae["qt"] < 40 and mae["qrs"] < 50 and mae["pr"] < 70, mae


BIAS = {"qrs_ms": 30.0, "pr_ms": -10.0, "qt_ms": 10.0}   # typical image bias at 5 px/mm (synthetic development estimate)


def test_rules():
    cases = {"normal": (dict(), {"NORM"}), "brady": (dict(hr=48), {"SBRAD"}), "tachy": (dict(hr=115, qt=0.30), {"STACH"}),
             "afib": (dict(af=True, hr=95), {"AFIB"}), "inferior STE": (dict(st_elev_leads=("II", "III", "aVF"), st_mv=0.25), {"INJIN"}),
             "anterior STE": (dict(st_elev_leads=("V1", "V2", "V3", "V4"), st_mv=0.3), {"INJAS"}),
             "long QT": (dict(qt=0.52, hr=60), {"LNGQT"}), "1AVB": (dict(pr=0.28), {"1AVB"})}
    for name, (kw, want) in cases.items():
        s, _ = synth(**kw, seed=3)
        # rules are tested on the digital signal (logic) and on the image with the development-set bias correction
        got = {k for k, v in evaluate(measure(s), CODES)["scores"].items() if v >= 0.5}
        assert want <= got, f"{name} (digital): expected {want}, got {got}"
        d, _ = pipeline(s, fixed_style())
        got = {k for k, v in evaluate(measure(d["signal"], BIAS), CODES)["scores"].items() if v >= 0.5}
        assert want <= got, f"{name}: expected {want}, got {got}"
    print(f"rules ok on {len(cases)} synthetic patterns")


if __name__ == "__main__":
    test_calibration()
    test_measurements()
    test_rules()
    print("all layer tests passed")
