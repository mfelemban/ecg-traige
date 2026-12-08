"""Synthetic 12-lead ECG generator with known ground truth, used for round-trip tests of the
renderer, Layer 1 (mask), Layer 2 (digitization + measurement) and Layer 3 (rules).

Each beat is a sum of Gaussian waves (P, Q, R, S, T) with lead-specific amplitudes, so PR, QRS,
QT and heart rate are known exactly. Options create bundle-branch-block-like wide QRS, ST
elevation, AF (irregular RR, no P), long QT, etc.
"""
from __future__ import annotations

import numpy as np

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# lead gain factors (P, R, S, T) - crude but realistic polarity pattern
GAIN = {"I": (0.6, 0.8, -0.1, 0.25), "II": (1.0, 1.0, -0.15, 0.3), "III": (0.4, 0.4, -0.2, 0.1),
        "aVR": (-0.8, -0.6, 0.1, -0.25), "aVL": (0.2, 0.4, -0.2, 0.1), "aVF": (0.7, 0.7, -0.15, 0.2),
        "V1": (0.3, 0.25, -1.0, -0.05), "V2": (0.4, 0.5, -1.2, 0.35), "V3": (0.4, 0.8, -0.8, 0.4),
        "V4": (0.4, 1.3, -0.4, 0.4), "V5": (0.4, 1.4, -0.2, 0.35), "V6": (0.4, 1.1, -0.1, 0.3)}


def g(t, mu, sd, a):
    return a * np.exp(-0.5 * ((t - mu) / sd) ** 2)


def synth(hr=72, pr=0.16, qrs=0.09, qt=0.38, af=False, wide=False, st_elev_leads=(), st_mv=0.2,
          p_amp=0.12, r_amp=1.0, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    t = np.arange(10 * FS) / FS
    rr = 60.0 / hr
    beats, x = [], 0.25
    while x < 10.2:
        beats.append(x)
        x += rr * (rng.uniform(0.6, 1.4) if af else 1.0)
    qrs_w = qrs * (1.6 if wide else 1.0)
    sig = np.zeros((12, len(t)))
    for li, L in enumerate(LEADS):
        gp, gr, gs, gt = GAIN[L]
        for b in beats:              # b = QRS onset
            if not af:
                sig[li] += g(t, b - pr + 0.05, 0.022, p_amp * gp)
            sig[li] += g(t, b + qrs_w * 0.15, qrs_w * 0.08, -0.08 * abs(gr))
            sig[li] += g(t, b + qrs_w * 0.45, qrs_w * 0.13, r_amp * gr)
            sig[li] += g(t, b + qrs_w * 0.75, qrs_w * 0.10, r_amp * gs)
            tq = b + qt - 0.08
            sig[li] += g(t, tq, 0.045, gt)
            if L in st_elev_leads:
                m = (t > b + qrs_w) & (t < b + qt - 0.06)
                sig[li][m] += st_mv
        if af:
            sig[li] += 0.04 * np.sin(2 * np.pi * 6.3 * t + rng.uniform(0, 6)) * abs(gp)
    sig += rng.normal(0, noise, sig.shape)
    truth = {"hr": hr if not af else 60.0 / np.mean(np.diff(beats)), "pr": pr * 1000, "qrs": qrs_w * 1000,
             "qt": qt * 1000, "qtc": qt * 1000 / np.sqrt(rr), "af": af, "beats": beats}
    return sig.astype(np.float32), truth
