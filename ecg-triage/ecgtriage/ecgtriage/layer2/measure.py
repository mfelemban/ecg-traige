"""Layer 2b - morphological measurement (manuscript Section 3.7).

Input: (12, 5000) mV at 500 Hz with NaN where a lead was not printed. Rhythm features come from the
10-s lead II strip; per-lead morphology from a median template of the beats in that lead's segment.
Isoelectric reference: mean of the flattest 20-ms window in the 100 ms before QRS onset (PR segment).
QTc: Bazett. QTc prolongation uses one sex-independent limit (450 ms), as sex is not on the image.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MS = FS / 1000.0


def _bp(x, lo, hi, order=4):
    b, a = butter(order, [lo / (FS / 2), hi / (FS / 2)], "band")
    return filtfilt(b, a, x)


def _segments(x):
    """Contiguous non-NaN segments of a 1-D array -> list of (start, stop)."""
    ok = ~np.isnan(x)
    if not ok.any():
        return []
    d = np.diff(np.r_[0, ok.astype(int), 0])
    return [(s, e) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if e - s > 100]


def clean(x):
    """Band-pass 0.5-40 Hz each contiguous segment (zero-phase)."""
    y = np.full_like(x, np.nan, dtype=float)
    for s, e in _segments(x):
        seg = x[s:e].astype(float)
        if e - s > 60:
            seg = filtfilt(*butter(4, [0.5 / (FS / 2), 40 / (FS / 2)], "band"), seg, padlen=min(3 * 13, e - s - 1))
        y[s:e] = seg
    return y


def r_peaks(x):
    """R peaks from QRS-band energy with an adaptive threshold, refined to the |max| within +-50 ms."""
    pk_all = []
    for s, e in _segments(x):
        seg = x[s:e]
        if e - s < 150:
            continue
        en = _bp(seg, 5, 25, 2) ** 2
        w = int(0.08 * FS)
        en = np.convolve(en, np.ones(w) / w, "same")
        pk, _ = find_peaks(en, height=0.25 * np.percentile(en, 99.5), distance=int(0.25 * FS))
        h = int(0.05 * FS)
        for p in pk:
            a, b = max(0, p - h), min(len(seg), p + h)
            pk_all.append(s + a + int(np.argmax(np.abs(seg[a:b]))))
    return np.array(sorted(pk_all), int)


def qrs_bounds(t, r):
    """QRS onset/offset on a template around index r using the derivative envelope."""
    d = np.abs(np.gradient(t))
    w = int(0.12 * FS)
    a, b = max(1, r - w), min(len(t) - 1, r + w)
    thr = max(0.05 * d[a:b].max(), 3.0 * np.median(d))   # adapts to digitization noise
    on = r
    while on > a and (d[on] > thr or d[on - 1] > thr):
        on -= 1
    off = r
    while off < b and (d[off] > thr or d[off + 1] > thr):
        off += 1
    return on, off


def pr_baseline(t, on):
    w, s = int(20 * MS), int(100 * MS)
    seg = t[max(0, on - s):on]
    if len(seg) < w:
        return float(t[max(0, on - w):on].mean()) if on > 0 else 0.0
    sds = [seg[i:i + w].std() for i in range(len(seg) - w + 1)]
    i = int(np.argmin(sds))
    return float(seg[i:i + w].mean())


def template(x, peaks, pre=0.30, post=0.55, rr_tol=0.15):
    """Median beat. Beats are kept if their QRS region (+-150 ms) lies inside the printed segment; samples of
    the window outside the segment are NaN and ignored (nanmedian), so 2-4 beats per 2.5-s segment are used."""
    a, b = int(pre * FS), int(post * FS)
    c = int(0.15 * FS)
    rr = np.diff(peaks)
    med = np.median(rr) if len(rr) else None
    beats = []
    for i, p in enumerate(peaks):
        if p - c < 0 or p + c > len(x) or np.isnan(x[p - c:p + c]).any():
            continue
        if med is not None and i > 0 and abs(rr[i - 1] / med - 1) > rr_tol:
            continue            # exclude beats whose preceding RR deviates by more than 15 %
        w = np.full(a + b, np.nan)
        lo, hi = max(0, p - a), min(len(x), p + b)
        w[lo - (p - a):hi - (p - a)] = x[lo:hi]
        beats.append(w)
    if not beats:
        return None, 0
    t = np.nanmedian(np.stack(beats), 0)
    idx = np.arange(len(t))
    ok = ~np.isnan(t)
    if ok.sum() < len(t) * 0.5:
        return None, 0
    t = np.interp(idx, idx[ok], t[ok])        # edge samples missing in all beats: hold the nearest value
    return t, len(beats)


def lead_measures(t, n_beats, rr_ms, on_off=None):
    """Measurements on one lead's template (R peak at index pre)."""
    r = int(0.30 * FS)
    on, off = on_off if on_off else qrs_bounds(t, r)
    base = pr_baseline(t, on)
    y = t - base
    m = {"n_beats": n_beats, "qrs_on": on, "qrs_off": off, "qrs_ms": (off - on) / MS}
    seg = y[on:off + 1]
    m["r_amp"] = float(max(0.0, seg.max()))
    m["s_amp"] = float(min(0.0, seg.min()))
    m["net_qrs"] = m["r_amp"] + m["s_amp"]
    # Q wave: initial negative deflection before the first positive peak
    ipos = int(np.argmax(seg > 0.05)) if (seg > 0.05).any() else len(seg)
    q = seg[:max(1, ipos)]
    m["q_amp"] = float(min(0.0, q.min()))
    m["q_ms"] = float((q < -0.05).sum() / MS)
    m["qs"] = bool(m["r_amp"] < 0.1 and m["s_amp"] < -0.3)
    # P wave: search 300-60 ms before QRS onset
    win = min(300.0, max(180.0, 0.35 * rr_ms)) if rr_ms and np.isfinite(rr_ms) else 300.0   # stay clear of the previous T wave
    pa, pb = max(0, on - int(win * MS)), max(0, on - int(40 * MS))
    pw = y[pa:pb]
    if len(pw) > 10:
        i = int(np.argmax(np.abs(pw)))
        m["p_amp"] = float(pw[i])
        m["p_present"] = bool(abs(pw[i]) > 0.05)
        thr = 0.3 * abs(pw[i])
        j = i
        while j > 0 and abs(pw[j]) > thr:
            j -= 1
        m["pr_ms"] = float((on - (pa + j)) / MS) if m["p_present"] else np.nan
    else:
        m.update(p_amp=0.0, p_present=False, pr_ms=np.nan)
    # ST at J + 60 ms (J + 40 ms when RR < 600 ms, i.e. HR > 100, so that the point stays before the T wave)
    j60 = off + int((40 if rr_ms and rr_ms < 600 else 60) * MS)
    m["st60"] = float(y[j60]) if j60 < len(y) else np.nan
    # T wave: 100 ms after J to min(RR-200 ms, 600 ms) after onset
    ta = off + int(80 * MS)
    tb = min(len(y) - 1, on + int(min(rr_ms - 150, 600) * MS)) if rr_ms else min(len(y) - 1, on + int(550 * MS))
    if tb > ta + 10:
        tw = y[ta:tb]
        it = int(np.argmax(np.abs(tw)))
        m["t_amp"] = float(tw[it])
        # tangent method: steepest slope after the T peak, intersection with the baseline (0)
        dy = np.gradient(tw)
        after = dy[it:]
        if len(after) > 3 and abs(m["t_amp"]) > 0.05:
            k = it + int(np.argmax(-np.sign(m["t_amp"]) * after))
            slope = dy[k]
            tend = k - tw[k] / slope if abs(slope) > 1e-6 else k
            m["qt_ms"] = float((ta + tend - on) / MS)
        else:
            m["qt_ms"] = np.nan
    else:
        m.update(t_amp=np.nan, qt_ms=np.nan)
    return m


def measure(sig: np.ndarray, bias: dict | None = None) -> dict:
    """bias: optional systematic offsets (ms) of image-derived intervals, estimated on the development set
    (ecgtriage.layer2.dev_calibration) and subtracted before the rules are applied."""
    X = np.stack([clean(sig[i]) for i in range(12)])
    out = {"leads": {}, "global": {}}
    ii = X[LEADS.index("II")]
    rp = r_peaks(ii)
    g = out["global"]
    if len(rp) >= 2:
        rr = np.diff(rp) / MS
        g["hr"] = float(60000.0 / rr.mean())
        g["rr_ms"] = float(np.median(rr))
        g["rr_cv"] = float(rr.std() / rr.mean())
        g["rr_irregular"] = bool(np.median(np.abs(np.diff(rr))) / rr.mean() > 0.08) if len(rr) > 2 else False
        prem = [i for i in range(1, len(rr)) if rr[i - 1] < 0.85 * np.median(rr) and
                (i + 1 >= len(rp) or rr[i] > 1.05 * np.median(rr))]          # premature + compensatory pause
        g["n_premature"] = len(prem)
        wide = 0
        for i in prem:
            a_, b_ = rp[i] - int(0.15 * FS), rp[i] + int(0.15 * FS)
            if a_ >= 0 and b_ <= len(ii) and not np.isnan(ii[a_:b_]).any():
                on_, off_ = qrs_bounds(ii[a_:b_], int(0.15 * FS))
                wide += (off_ - on_) / MS >= 120
        g["premature_wide"] = int(wide)
    else:
        g.update(hr=np.nan, rr_ms=np.nan, rr_cv=np.nan, rr_irregular=False, n_premature=0, premature_wide=0)
    g["n_beats_ii"] = int(len(rp))
    # per-beat P presence and PR in the rhythm strip (AV dissociation / AF)
    pr_list, p_list = [], []
    for p in rp:
        on = p - int(40 * MS)
        a = on - int(300 * MS)
        if a < 0:
            continue
        w = ii[a:on - int(60 * MS)]
        if np.isnan(w).any() or len(w) < 10:
            continue
        b = pr_baseline(ii, on)
        i = int(np.argmax(np.abs(w - b)))
        p_list.append(abs(w[i] - b) > 0.05)
        if p_list[-1]:
            pr_list.append((on - (a + i)) / MS)
    g["p_ratio"] = float(np.mean(p_list)) if p_list else np.nan
    g["pr_var_ms"] = float(np.std(pr_list)) if len(pr_list) > 2 else np.nan
    # flutter: dominant 3.5-6.5 Hz atrial activity in lead II with QRS-T blanked
    if len(rp) >= 2 and not np.isnan(ii).any():
        z = ii.copy()
        for p in rp:
            z[max(0, p - int(80 * MS)):p + int(450 * MS)] = 0
        f = np.fft.rfftfreq(len(z), 1 / FS)
        P = np.abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
        band = (f > 3.5) & (f < 6.5)
        ref = (f > 1.0) & (f < 15.0)
        g["flutter_ratio"] = float(P[band].max() / (np.median(P[ref]) + 1e-12))
    else:
        g["flutter_ratio"] = np.nan
    # per-lead templates (aligned on the lead-II R peaks), spatial QRS onset/offset across leads
    tpls = {}
    for i, L in enumerate(LEADS):
        x = X[i]
        pk = rp if L == "II" else np.array([p for p in rp if not np.isnan(x[p])] if len(rp) else [], int)
        if len(pk) == 0:
            continue
        tpl, nb = template(x, pk)
        if tpl is not None:
            tpls[L] = (tpl, nb, x)
    common = None
    if len(tpls) >= 3:
        # spatial velocity: sum of |slope| over leads
        r0 = int(0.30 * FS)
        sv = np.zeros(len(next(iter(tpls.values()))[0]))
        for t, _, _ in tpls.values():
            sv += np.abs(np.gradient(t))           # spatial velocity (unnormalised: large leads dominate)
        sv = np.convolve(sv, np.ones(5) / 5, "same")
        w = int(0.12 * FS)
        thr = max(0.10 * sv[r0 - w:r0 + w].max(), 3.0 * np.median(sv))   # above the digitization-noise floor
        on = r0
        while on > r0 - w and sv[on] > thr:
            on -= 1
        off = r0
        while off < r0 + w and sv[off] > thr:
            off += 1
        common = (on, off)
    for L in LEADS:
        if L not in tpls:
            out["leads"][L] = {"ok": False}
            continue
        tpl, nb, x = tpls[L]
        m = lead_measures(tpl, nb, g.get("rr_ms"), common)
        m["ok"] = True
        m["confidence"] = lead_confidence(x, m, nb)
        out["leads"][L] = m
    good = {L: m for L, m in out["leads"].items() if m.get("ok") and m["confidence"] >= 0.70}
    g["n_good_leads"] = len(good)

    def med(key, leads=None):
        v = [good[L][key] for L in (leads or good) if L in good and np.isfinite(good[L].get(key, np.nan))]
        return float(np.median(v)) if v else np.nan
    g["qrs_ms"] = med("qrs_ms")
    g["pr_ms"] = med("pr_ms", ["II", "I", "aVF", "V1", "V2"])
    g["qt_ms"] = med("qt_ms", ["II", "V5", "V6", "V2", "V3", "I"])
    for k in ("qrs_ms", "pr_ms", "qt_ms"):
        if bias and np.isfinite(g.get(k, np.nan)):
            g[k] = g[k] - bias.get(k, 0.0)
    g["qtc_ms"] = float(g["qt_ms"] / np.sqrt(g["rr_ms"] / 1000.0)) if np.isfinite(g.get("qt_ms", np.nan)) and np.isfinite(g.get("rr_ms", np.nan)) else np.nan
    nI = out["leads"].get("I", {}).get("net_qrs", np.nan)
    nF = out["leads"].get("aVF", {}).get("net_qrs", np.nan)
    g["axis_deg"] = float(np.degrees(np.arctan2(nF, nI))) if np.isfinite(nI) and np.isfinite(nF) else np.nan
    g["p_present_ii"] = bool(out["leads"].get("II", {}).get("p_present", False))
    g["mean_lead_quality"] = float(np.mean([m["confidence"] for m in out["leads"].values() if m.get("ok")])) if out["leads"] else 0.0
    return out


def lead_confidence(x, m, nb):
    """Eight factors in [0, 1], averaged: pulse (beat) count, signal quality, RR stability,
    R amplitude, QRS detection, P-wave detectability, QT measurability, ST reliability."""
    v = x[~np.isnan(x)]
    if v.size < 100:
        return 0.0
    hf = np.std(np.diff(v)) / (np.std(v) + 1e-6)               # high-frequency noise share
    wander = np.ptp(v[: len(v) // 2].mean() - v[len(v) // 2:].mean()) if v.size else 0
    f = [min(1.0, nb / 2.0),
         float(np.clip(1.0 - hf, 0, 1)),
         1.0,
         float(np.clip((abs(m["r_amp"]) + abs(m["s_amp"])) / 0.3, 0, 1)),
         1.0 if 40 <= m["qrs_ms"] <= 200 else 0.3,
         1.0 if m.get("p_present") else 0.7,
         1.0 if np.isfinite(m.get("qt_ms", np.nan)) else 0.6,
         float(np.clip(1.0 - abs(wander) / 0.3, 0, 1))]
    return float(np.mean(f))


def flat(meas: dict) -> dict:
    """Flatten for CSV export (e08 format: hr, pr, qrs, qt, qtc, axis, p_present, st_elev, st_dep)."""
    g = meas["global"]
    st = [m.get("st60", np.nan) for m in meas["leads"].values() if m.get("ok")]
    return {"hr": g.get("hr"), "pr": g.get("pr_ms"), "qrs": g.get("qrs_ms"), "qt": g.get("qt_ms"),
            "qtc": g.get("qtc_ms"), "axis": g.get("axis_deg"), "p_present": int(g.get("p_present_ii", False)),
            "st_elev": int(np.nanmax(st) >= 0.1) if st else 0, "st_dep": int(np.nanmin(st) <= -0.05) if st else 0,
            "mean_lead_quality": g.get("mean_lead_quality"), "n_good_leads": g.get("n_good_leads")}
