"""Layer 2a - signal reconstruction from the Layer-1 mask (manuscript Section 3.7).

Assumes the standard 12-lead page: three rows of four 2.5-s lead segments (I/aVR/V1/V4, II/aVL/V2/V5,
III/aVF/V3/V6) plus a 10-s lead II rhythm strip, at 25 mm/s and 10 mm/mV.

1. Calibration: pixels per mm from the period of the printed grid (autocorrelation of the minimum-
   channel profile; minor 1-mm or major 5-mm lines); if no grid is found, from the rhythm-strip length
   (10 s = 250 mm).
2. Rows: the four trace bands are the four strongest, well-separated peaks of the mask's row profile.
3. Trace: column-wise tracking of the mask run closest to the previous sample (rejects lead labels and
   separator ticks); the isoelectric reference of each band is the modal trace height.
4. Time: the rhythm strip ends at t = 10 s; t = 0 lies 250 mm to the left.
Output: (12, 5000) mV at 500 Hz; samples outside a lead's 2.5-s segment are NaN (lead II is full length).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 500


def grid_px_per_mm(page_rgb: np.ndarray, mask: np.ndarray | None = None):
    """Grid pitch from the spectrum of the vertical (y) intensity profile of the minimum channel, with the
    trace pixels blanked so that baselines do not contribute. Minor lines (1 mm) give a peak at a period of
    3-9 px, major lines (5 mm) at 14-46 px. Returns px/mm or None if no grid is printed."""
    import cv2
    g = page_rgb.min(axis=2).astype(np.float32)
    if mask is not None:
        m = cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(bool)
        g[m] = np.nan
    prof = np.nanmean(g, axis=1)
    prof = np.nan_to_num(prof, nan=np.nanmean(prof))
    x = prof - uniform_filter1d(prof, 61)
    if x.std() < 0.05:
        return None
    n = 1 << int(np.ceil(np.log2(len(x) * 16)))            # zero padding for sub-bin precision
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n)
    def peak(lo, hi):
        band = (f > 1 / hi) & (f < 1 / lo)
        if not band.any():
            return None
        i = np.flatnonzero(band)[np.argmax(P[band])]
        snr = P[i] / (np.median(P[band]) + 1e-12)
        return (1 / f[i], snr) if snr > 30 else None
    major, minor = peak(14.0, 46.0), peak(3.0, 9.0)
    if major and minor and abs(minor[0] / (major[0] / 5) - 1) < 0.08:
        return minor[0]                       # minor lines confirm the major pitch: most precise
    if major:
        return major[0] / 5
    if minor:
        return minor[0]
    return None


def find_bands(mask: np.ndarray, n=4):
    prof = uniform_filter1d(mask.mean(axis=1).astype(float), max(3, mask.shape[0] // 60))
    pk, pr = find_peaks(prof, distance=max(5, mask.shape[0] // 8), prominence=prof.max() * 0.05)
    if len(pk) < n:
        return None
    top = np.sort(pk[np.argsort(pr["prominences"])[-n:]])
    edges = [0] + [int((top[i] + top[i + 1]) / 2) for i in range(n - 1)] + [mask.shape[0]]
    return [(edges[i], edges[i + 1], int(top[i])) for i in range(n)]


def track(mask_band: np.ndarray, start_y: float):
    """Column-wise tracking; returns y (float, NaN where no trace) for each column."""
    H, W = mask_band.shape
    y = np.full(W, np.nan)
    prev = start_y
    for x in range(W):
        rows = np.flatnonzero(mask_band[:, x])
        if rows.size == 0:
            continue
        # split into runs and take the run closest to the previous position
        br = np.flatnonzero(np.diff(rows) > 1)
        runs = np.split(rows, br + 1)
        cand = [(abs(r.mean() - prev), r) for r in runs]
        dist, r = min(cand, key=lambda t: t[0])
        if dist > 0.45 * H:                  # implausible jump -> treat as gap
            continue
        # QRS strokes produce long vertical runs: use the extreme in the direction of motion
        if len(r) > 6:
            v = r.max() if r.mean() > prev else r.min()
            y[x] = 0.5 * (v + r.mean())
        else:
            y[x] = r.mean()
        prev = y[x]
    return y


def _interp_gaps(y, max_gap):
    idx = np.arange(len(y))
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return y
    out = np.interp(idx, idx[ok], y[ok])
    # do not bridge long gaps
    gap = np.zeros(len(y), bool)
    run = 0
    for i in range(len(y)):
        run = run + 1 if not ok[i] else 0
        if run > max_gap:
            gap[i - run + 1:i + 1] = True
    out[gap] = np.nan
    return out


def digitize(mask: np.ndarray, page_rgb: np.ndarray):
    H, W = mask.shape
    bands = find_bands(mask)
    if bands is None:
        return {"ok": False, "reason": "could not find 4 trace rows"}
    # time axis from the rhythm strip: last trace column = 10 s
    b0, b1, _ = bands[3]
    import cv2
    k_grid = grid_px_per_mm(page_rgb, mask)
    band = mask[b0:b1].copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_WIDTH] > 0.05 * W]   # trace (+pulse), not labels
    band = np.isin(lab, keep).astype(np.uint8)
    tc = np.flatnonzero(band.any(axis=0))
    if tc.size == 0:
        return {"ok": False, "reason": "no rhythm-strip trace"}
    x_start, x_end = int(tc[0]), int(tc[-1])
    k_guess = k_grid or (x_end - x_start) / 257.0
    # calibration pulse (1 mV x 0.2 s) before the strip: its falling edge is t = 0
    ext = np.zeros(W)
    for x in range(x_start, min(W, int(x_start + 12 * k_guess))):
        r = np.flatnonzero(band[:, x])
        ext[x] = (r.max() - r.min()) if r.size else 0
    edges = np.flatnonzero(ext > 7.0 * k_guess)
    runs = np.split(edges, np.flatnonzero(np.diff(edges) > 2) + 1) if edges.size else []
    centers = [float(r.mean()) for r in runs if r.size]
    pulse = [(a, b) for i, a in enumerate(centers) for b in centers[i + 1:] if 4.0 * k_guess <= b - a <= 6.5 * k_guess]
    if pulse:                                  # rising and falling edge 0.2 s (5 mm) apart
        x0 = pulse[-1][1]
        calib = "pulse"
    else:
        x0 = float(x_start)
        calib = "strip"
    k_time = (x_end - x0) / 250.0
    if k_grid and abs(k_time / k_grid - 1) > 0.05:
        k_time = k_grid                       # strip length implausible: trust the grid
        x0 = x_end - 250.0 * k_grid
        calib = "grid"
    k = k_time
    k_amp = k_grid or k_time
    calib += "+grid" if k_grid else ""
    pps, ppmv = 25.0 * k, 10.0 * k_amp
    sig = np.full((12, 5000), np.nan, np.float32)
    t = np.arange(5000) / FS
    xs = x0 + t * pps
    for row, (a, b, center) in enumerate(bands):
        band = mask[a:b]
        y = track(band, center - a)
        y = _interp_gaps(y, max_gap=int(0.03 * pps))   # bridge gaps up to 30 ms
        valid = ~np.isnan(y)
        if valid.sum() < 50:
            continue
        hist, edges = np.histogram(y[valid], bins=max(10, int((b - a) / 2)))
        base = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
        mv = (base - y) / ppmv
        xi = np.clip(np.round(xs).astype(int), 0, W - 1)
        samp = mv[xi]
        samp[(xs < 0) | (xs > W - 1)] = np.nan
        samp[: int(0.04 * FS)] = np.nan            # first 40 ms: calibration-pulse edge
        if row == 3:
            sig[LEADS.index("II")] = samp
        else:
            for c, lead in enumerate(LAYOUT[row]):
                lo, hi = c * 1250, (c + 1) * 1250
                seg = samp[lo:hi].copy()
                seg[:10] = np.nan; seg[-10:] = np.nan          # drop 20 ms at separators
                if lead == "II":
                    continue                                  # lead II taken from the rhythm strip
                sig[LEADS.index(lead), lo:hi] = seg
    return {"ok": True, "signal": sig, "px_per_mm": float(k), "calibration": calib, "x0": float(x0),
            "bands": bands}
