"""Layer 3 - deterministic clinical rules engine (manuscript Section 3.8).

Each rule maps Layer-2 measurements to an SCP-ECG code with a confidence score in [0, 1]:
score = rule strength (how far criteria are exceeded) x reliability (mean confidence of the leads used).
Only leads with confidence >= 0.70 are used. Morphology gates (e.g. CLBBB needs QRS >= 120 ms, negative
V1, positive lateral leads without septal q) precede flagging, and a two-pass suppression matrix removes
contradictory or unmeasurable co-occurring codes. Criteria follow standard ECG criteria (AHA/ACCF/HRS
recommendations for the standardisation and interpretation of the ECG; Sokolow-Lyon voltage).

`evaluate(meas, codes)` -> {"scores": {code: r}, "suppressed": set(codes), "fired": [...explanations]}
"""
from __future__ import annotations

import numpy as np

TERR = {"inferior": ["II", "III", "aVF"], "lateral": ["I", "aVL", "V5", "V6"], "septal": ["V1", "V2"],
        "anterior": ["V3", "V4"], "anteroseptal": ["V1", "V2", "V3"], "anterolateral": ["V3", "V4", "V5", "V6", "I", "aVL"]}


def _ok(meas, L):
    m = meas["leads"].get(L, {})
    return m if m.get("ok") and m.get("confidence", 0) >= 0.70 else None


def _rel(meas, leads):
    c = [meas["leads"][L]["confidence"] for L in leads if _ok(meas, L)]
    return float(np.mean(c)) if c else 0.0


def _count(meas, leads, pred):
    hit = [L for L in leads if _ok(meas, L) and pred(meas["leads"][L], L)]
    return len(hit), hit


def _sc(strength, rel):
    return float(np.clip(strength, 0, 1) * rel)


def _patho_q(m, L):
    return (m.get("q_ms", 0) >= 40 or (m.get("q_amp", 0) < -0.25 * max(m.get("r_amp", 0), 0.1) and m.get("q_ms", 0) >= 20)
            or m.get("qs", False)) and L != "aVR"


def evaluate(meas: dict, codes: list[str]) -> dict:
    g = meas["global"]
    S, why = {}, []
    rel_all = _rel(meas, list(meas["leads"]))
    hr, qrs, pr, qtc, ax = (g.get(k, np.nan) for k in ("hr", "qrs_ms", "pr_ms", "qtc_ms", "axis_deg"))
    pratio = g.get("p_ratio", np.nan)
    fin = np.isfinite

    def fire(code, score, reason):
        if code in codes and score > 0:
            S[code] = max(S.get(code, 0.0), float(score))
            why.append(f"{code}: {reason} (r={score:.2f})")

    # ------------------------------------------------ rhythm
    irregular = bool(g.get("rr_irregular", False))
    prvar = g.get("pr_var_ms", np.nan)
    if irregular and (not fin(pratio) or pratio < 0.4 or (fin(prvar) and prvar > 40)):
        fire("AFIB", _sc(0.6 + 0.4 * min(1, g.get("rr_cv", 0) / 0.15), rel_all), "irregular RR, no consistent P waves")
    if fin(g.get("flutter_ratio", np.nan)) and g["flutter_ratio"] > 25 and (not fin(pratio) or pratio < 0.6):
        fire("AFLT", _sc(min(1, g["flutter_ratio"] / 60), rel_all), "regular 3.5-6.5 Hz atrial activity")
    sinus = fin(pratio) and pratio > 0.7 and not irregular and not (fin(g.get("pr_var_ms", np.nan)) and g["pr_var_ms"] > 40)
    if fin(hr) and hr > 100 and sinus:
        fire("STACH", _sc(0.5 + (hr - 100) / 40, rel_all), f"sinus rhythm, HR {hr:.0f} > 100")
    if fin(hr) and hr < 60 and sinus:
        fire("SBRAD", _sc(0.5 + (60 - hr) / 20, rel_all), f"sinus rhythm, HR {hr:.0f} < 60")
    if fin(hr) and 50 <= hr <= 100 and sinus:
        fire("SR", _sc(0.9, rel_all), "regular rhythm with P waves")
    if fin(g.get("rr_cv", np.nan)) and g["rr_cv"] > 0.10 and fin(pratio) and pratio > 0.8 and fin(prvar) and prvar < 30:
        fire("SARRH", _sc(min(1, g["rr_cv"] / 0.2), rel_all), "sinus rhythm with RR variation")
    if g.get("n_premature", 0) >= 1 and not irregular:
        wide = g.get("premature_wide", 0)
        fire("PVC" if wide else "PAC", _sc(0.55, rel_all), "premature beat(s)" + (" with wide QRS" if wide else ""))
    # ------------------------------------------------ AV conduction
    if fin(pr) and pr > 200 and sinus:
        fire("1AVB", _sc(0.5 + (pr - 200) / 80, rel_all), f"PR {pr:.0f} ms > 200")
    if fin(g.get("pr_var_ms", np.nan)) and g["pr_var_ms"] > 60 and fin(pratio) and pratio > 0.5 and not irregular:
        fire("3AVB", _sc(min(1, g["pr_var_ms"] / 120), rel_all), "P waves dissociated from regular QRS")
    if fin(pr) and pr < 120 and fin(qrs) and qrs > 110:
        fire("WPW", _sc(0.6 + (120 - pr) / 100, rel_all), "short PR with wide QRS (pre-excitation)")
    # ------------------------------------------------ ventricular conduction (morphology gates)
    V1, I, V6, V5, aVL = (_ok(meas, L) for L in ("V1", "I", "V6", "V5", "aVL"))
    if fin(qrs) and qrs >= 120 and V1 and V1["net_qrs"] < 0 and V1["r_amp"] < 0.3:
        lat = [m for m in (I, V5, V6) if m]
        if lat and all(m["net_qrs"] > 0 and m.get("q_amp", 0) > -0.05 for m in lat):
            fire("CLBBB", _sc(0.6 + (qrs - 120) / 60, _rel(meas, ["V1", "I", "V5", "V6"])), "QRS >= 120, negative V1, upright lateral leads without q")
    if fin(qrs) and qrs >= 120 and V1 and V1["r_amp"] >= 0.3 and V1["net_qrs"] > 0:
        if any(m and m["s_amp"] < -0.1 for m in (I, V6)):
            fire("CRBBB", _sc(0.6 + (qrs - 120) / 60, _rel(meas, ["V1", "I", "V6"])), "QRS >= 120, dominant R in V1, S in I/V6")
    if fin(qrs) and 100 <= qrs < 120 and V1 and V1["r_amp"] >= 0.2 and V1["net_qrs"] > -0.1:
        fire("IRBBB", _sc(0.6, _rel(meas, ["V1"])), "QRS 100-119 ms, RSR'/R in V1")
    if fin(qrs) and qrs >= 110 and "CLBBB" not in S and "CRBBB" not in S:
        fire("IVCD", _sc(0.5 + (qrs - 110) / 60, rel_all), "QRS >= 110 without bundle-branch pattern")
    if fin(ax) and ax < -45 and fin(qrs) and qrs < 120 and aVL and aVL["r_amp"] > 0.3:
        fire("LAFB", _sc(0.6 + (-45 - ax) / 45, _rel(meas, ["I", "aVF", "aVL"])), f"axis {ax:.0f} < -45, qR in aVL")
    if fin(ax) and ax > 100 and fin(qrs) and qrs < 120:
        fire("LPFB", _sc(0.55, _rel(meas, ["I", "aVF"])), f"axis {ax:.0f} > 100")
    if "CRBBB" in S and "LAFB" in S:
        fire("BIFASC", min(S["CRBBB"], S["LAFB"]), "CRBBB + LAFB")
    # ------------------------------------------------ voltage / hypertrophy
    def amp(L, k):
        m = _ok(meas, L)
        return abs(m[k]) if m else 0.0
    sok = amp("V1", "s_amp") + max(amp("V5", "r_amp"), amp("V6", "r_amp"))
    if sok >= 3.5 or amp("aVL", "r_amp") >= 1.1:
        st = max(sok / 3.5, amp("aVL", "r_amp") / 1.1)
        fire("LVH", _sc(0.5 + 0.5 * (st - 1), _rel(meas, ["V1", "V5", "V6", "aVL"])), f"Sokolow-Lyon {sok:.1f} mV")
        fire("VCLVH", _sc(0.6, _rel(meas, ["V1", "V5", "V6"])), "voltage criteria for LVH")
    if V1 and V1["r_amp"] >= 0.7 and V1["r_amp"] > abs(V1["s_amp"]) and fin(ax) and ax > 90:
        fire("RVH", _sc(0.6, _rel(meas, ["V1"])), "dominant R in V1 with right axis")
    limb = [_ok(meas, L) for L in ("I", "II", "III", "aVR", "aVL", "aVF")]
    limb = [m for m in limb if m]
    if len(limb) >= 4 and all(m["r_amp"] - m["s_amp"] < 0.5 for m in limb):
        fire("LVOLT", _sc(0.7, _rel(meas, ["I", "II", "III"])), "limb-lead QRS < 0.5 mV")
    # ------------------------------------------------ ST / T / Q (territories need >= 2 contiguous leads)
    def ste(m, L):
        return m.get("st60", 0) >= (0.15 if L in ("V2", "V3") else 0.10)

    def std(m, L):
        return m.get("st60", 0) <= -0.05 and L not in ("aVR",)

    def tinv(m, L):
        return m.get("t_amp", 0) < -0.1 and L not in ("aVR", "V1", "III")
    terr_codes = {"inferior": ("INJIN", "IMI", "ISCIN"), "lateral": ("INJLA", "LMI", "ISCLA"),
                  "anteroseptal": ("INJAS", "ASMI", "ISCAS"), "anterolateral": ("INJAL", "ALMI", "ISCAL"),
                  "anterior": (None, "AMI", "ISCAN")}
    any_ste = False
    for terr, (inj, mi, isc) in terr_codes.items():
        leads = TERR[terr]
        n, hit = _count(meas, leads, ste)
        if n >= 2:
            any_ste = True
            if inj:
                fire(inj, _sc(0.6 + 0.1 * n, _rel(meas, hit)), f"ST elevation in {','.join(hit)}")
        n, hit = _count(meas, leads, _patho_q)
        if n >= 2:
            fire(mi, _sc(0.55 + 0.1 * n, _rel(meas, hit)), f"pathological Q/QS in {','.join(hit)}")
        n, hit = _count(meas, leads, lambda m, L: std(m, L) or tinv(m, L))
        if n >= 2:
            fire(isc, _sc(0.5 + 0.1 * n, _rel(meas, hit)), f"ST depression / T inversion in {','.join(hit)}")
    if any_ste:
        fire("STE_", _sc(0.8, rel_all), "ST elevation in >= 2 contiguous leads")
    n, hit = _count(meas, list(meas["leads"]), std)
    if n >= 2:
        fire("STD_", _sc(0.5 + 0.1 * n, _rel(meas, hit)), f"ST depression in {','.join(hit)}")
    if n == 1:
        fire("NST_", _sc(0.5, _rel(meas, hit)), "isolated non-specific ST change")
    n, hit = _count(meas, list(meas["leads"]), tinv)
    if n >= 2:
        fire("INVT", _sc(0.5 + 0.1 * n, _rel(meas, hit)), f"T inversion in {','.join(hit)}")
    if n >= 1:
        fire("NDT", _sc(0.5, _rel(meas, hit)), "non-diagnostic T abnormality")
    n, hit = _count(meas, list(meas["leads"]), _patho_q)
    if n >= 2:
        fire("QWAVE", _sc(0.5 + 0.1 * n, _rel(meas, hit)), f"Q waves in {','.join(hit)}")
    if fin(qtc) and qtc > 450:
        fire("LNGQT", _sc(0.5 + (qtc - 450) / 60, _rel(meas, ["II", "V5", "V2"])), f"QTc {qtc:.0f} ms > 450 (sex-independent limit)")

    # ------------------------------------------------ suppression matrix (two passes)
    sup = set()
    rules = [
        ("CLBBB", ["IMI", "ASMI", "ALMI", "AMI", "LMI", "INJAS", "INJAL", "INJIN", "INJLA", "STE_", "STD_",
                   "ISCAL", "ISCAS", "ISCIN", "ISCLA", "ISCAN", "WPW", "LVH", "VCLVH", "INVT", "NDT", "QWAVE", "IVCD"]),
        ("WPW", ["IMI", "ASMI", "STD_", "ISCIN", "ISCAL", "ISCLA", "INVT", "NDT", "IVCD", "LVH"]),
        ("AFIB", ["1AVB", "3AVB", "SR", "SARRH", "SBRAD", "PAC", "AFLT", "LNGQT"]),   # QTc not assessable in AF
        ("AFLT", ["SR", "SARRH", "1AVB", "3AVB"]),
        ("CRBBB", ["IRBBB", "ISCAS", "INVT", "IVCD"]),
        ("3AVB", ["1AVB", "SR", "SARRH"]),
        ("PACE", ["CLBBB", "CRBBB", "IVCD", "IMI", "ASMI", "ALMI", "STE_", "STD_", "LVH", "INVT", "NDT"]),
    ]
    for _ in range(2):
        for k, drop in rules:
            if S.get(k, 0) >= 0.5:
                for d in drop:
                    if d in S:
                        sup.add(d)
                        S.pop(d)
    # NORM: only if nothing abnormal fired and all key measurements are normal
    abnormal = [c for c, v in S.items() if v >= 0.5 and c not in ("SR", "NORM")]
    if not abnormal and all(fin(v) for v in (hr, qrs, pr)) and 50 <= hr <= 100 and qrs < 110 and 120 <= pr <= 210 \
            and (not fin(ax) or -30 <= ax <= 100):
        fire("NORM", _sc(0.7, rel_all), "no abnormality, normal intervals and axis")
    elif abnormal:
        sup.add("NORM")
    return {"scores": S, "suppressed": sup, "fired": why}
