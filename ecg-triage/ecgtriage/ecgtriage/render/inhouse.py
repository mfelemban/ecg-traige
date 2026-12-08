"""In-house ECG page renderer (standard 3 x 4 layout + 10-s lead II rhythm strip, 25 mm/s, 10 mm/mV).

`render(signal, style)` -> (RGB uint8 image, layout dict). Styles:
  fixed_style()            one deterministic look (used for the 'no renderer diversity' ablation)
  random_style(rng)        randomized grid colour/presence/density, trace colour/width, paper tint,
                           resolution (px/mm), offsets, labels, calibration pulse and header text
"""
from __future__ import annotations

import cv2
import numpy as np

LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500
GRIDS = {"pink": (178, 190, 245), "red": (90, 90, 230), "orange": (80, 160, 245), "gray": (200, 200, 200),
         "blue": (230, 190, 150), "green": (150, 210, 150)}   # BGR


def fixed_style() -> dict:
    return {"px_per_mm": 5.0, "grid": True, "minor": True, "grid_color": GRIDS["pink"], "major_w": 2,
            "minor_w": 1, "trace_color": (20, 20, 20), "trace_w": 2, "paper": (255, 255, 255),
            "labels": True, "pulse": True, "header": False, "dy_mm": [0, 0, 0, 0], "dx_mm": 0.0,
            "row_mm": 40.0, "top_mm": 20.0}


def random_style(rng: np.random.Generator) -> dict:
    g = list(GRIDS)[rng.integers(len(GRIDS))]
    tint = rng.uniform(0.88, 1.0, 3)
    return {"px_per_mm": float(rng.uniform(4.0, 7.0)), "grid": bool(rng.random() < 0.9),
            "minor": bool(rng.random() < 0.7), "grid_color": GRIDS[g], "major_w": int(rng.integers(1, 3)),
            "minor_w": 1, "trace_color": tuple(int(c) for c in rng.integers(0, 90, 3)),
            "trace_w": int(rng.integers(1, 4)), "paper": tuple(int(255 * t) for t in tint),
            "labels": bool(rng.random() < 0.9), "pulse": bool(rng.random() < 0.8),
            "header": bool(rng.random() < 0.6), "dy_mm": [float(v) for v in rng.uniform(-3, 3, 4)],
            "dx_mm": float(rng.uniform(-4, 4)), "row_mm": float(rng.uniform(36, 44)),
            "top_mm": float(rng.uniform(14, 26))}


def render(sig: np.ndarray, style: dict | None = None, header_text: str = ""):
    """sig: (12, 5000) mV at 500 Hz, lead order LEADS."""
    st = style or fixed_style()
    k = st["px_per_mm"]
    left_mm, pulse_mm, trace_mm, right_mm = 10.0 + st["dx_mm"], 7.0, 250.0, 10.0
    W = int((left_mm + pulse_mm + trace_mm + right_mm + 4) * k)
    H = int((st["top_mm"] + 4 * st["row_mm"] + 12) * k)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = st["paper"]
    if st["grid"]:
        col = np.array(st["grid_color"], np.uint8)
        light = (255 - (255 - col.astype(int)) * 0.45).astype(np.uint8)
        if st["minor"]:
            for x in np.arange(0, W, k):
                img[:, int(x):int(x) + st["minor_w"]] = light
            for y in np.arange(0, H, k):
                img[int(y):int(y) + st["minor_w"], :] = light
        for x in np.arange(0, W, 5 * k):
            img[:, int(x):int(x) + st["major_w"]] = col
        for y in np.arange(0, H, 5 * k):
            img[int(y):int(y) + st["major_w"], :] = col
    x0 = (left_mm + pulse_mm) * k                     # x of t = 0
    pps = 25.0 * k                                    # px per second
    ppmv = 10.0 * k                                   # px per mV
    tc, tw = st["trace_color"], st["trace_w"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fscale = 0.09 * k
    baselines = []
    for row in range(4):
        yb = (st["top_mm"] + (row + 0.6) * st["row_mm"] + st["dy_mm"][row]) * k
        baselines.append(yb)
        if st["pulse"]:   # 1 mV x 0.2 s calibration pulse
            px = left_mm * k + 1 * k
            pts = np.array([[px, yb], [px + 1 * k, yb], [px + 1 * k, yb - ppmv], [px + 6 * k, yb - ppmv],
                            [px + 6 * k, yb], [px + 7 * k - 1, yb]], np.int32)
            cv2.polylines(img, [pts], False, tc, tw, cv2.LINE_AA)
        segs = [("II", 0, 5000)] if row == 3 else [(LAYOUT[row][c], c * 1250, (c + 1) * 1250) for c in range(4)]
        for lead, a, b in segs:
            y = sig[LEADS.index(lead), a:b]
            t = np.arange(a, b) / FS
            pts = np.stack([x0 + t * pps, yb - y * ppmv], 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)
            cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, tc, tw, cv2.LINE_AA, shift=4)
            if st["labels"]:
                cv2.putText(img, lead, (int(x0 + a / FS * pps + 1.5 * k), int(yb - 7 * k)), font, fscale, tc,
                            max(1, tw - 1), cv2.LINE_AA)
            if row < 3 and a > 0:   # column separator tick
                xs = int(x0 + a / FS * pps)
                cv2.line(img, (xs, int(yb - 3 * k)), (xs, int(yb + 3 * k)), tc, max(1, tw - 1))
    if st["header"] and header_text:
        cv2.putText(img, header_text, (int(left_mm * k), int(6 * k)), font, fscale * 0.9, tc, 1, cv2.LINE_AA)
    layout = {"px_per_mm": k, "x0": x0, "px_per_s": pps, "px_per_mv": ppmv, "baselines": baselines, "W": W, "H": H}
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), layout
