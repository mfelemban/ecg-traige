"""Rule-CNN fusion exactly as in Table 7 of the manuscript (used by e14 for sensitivity analysis).

c : CNN probability, r : rule score (0 if the rule did not fire), per code.
"""
import numpy as np

DEFAULT = {"agree_boost": 1.15, "suppress": 0.30, "override": 0.85, "block": 0.08, "fire": 0.5}
OVERRIDE = {"PACE", "WPW", "BIFASC", "CLBBB", "CRBBB", "IRBBB", "LAFB", "LNGQT", "3AVB", "2AVB", "STACH"}


def fuse(c, r, codes, suppressed=None, prm=None):
    """c, r: (n, k) arrays; suppressed: (n, k) bool array of codes suppressed by rule context."""
    prm = {**DEFAULT, **(prm or {})}
    c, r = np.asarray(c, float), np.asarray(r, float)
    sup = np.zeros_like(c, bool) if suppressed is None else np.asarray(suppressed, bool)
    ov = np.array([k in OVERRIDE for k in codes])[None, :]
    rf, cf = r >= prm["fire"], c >= prm["fire"]
    out = c.copy()
    both = rf & cf
    out[both] = np.minimum(1, prm["agree_boost"] * np.maximum(r, c))[both]
    out[sup & cf] = (prm["suppress"] * c)[sup & cf]
    ronly = rf & ~cf
    out[ronly & ov] = (prm["override"] * r)[ronly & ov]
    out[ronly & ~ov] = (prm["block"] * r)[ronly & ~ov]
    return out
