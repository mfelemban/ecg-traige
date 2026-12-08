"""Metric definitions used in Section 3.10 of the revised manuscript.

All functions take
    Y : (n_images, n_codes) float array, 1/0, NaN = code not annotated for that image
    S : (n_images, n_codes) float array of calibrated probabilities
Only annotated cells enter any metric. A code is *evaluable* if it has at least one
positive and one negative annotated case. Precision of a code with no predicted
positives is defined as 0 (scikit-learn zero_division=0).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluable(Y: np.ndarray) -> np.ndarray:
    pos = np.nansum(Y == 1, axis=0)
    neg = np.nansum(Y == 0, axis=0)
    return (pos > 0) & (neg > 0)


def per_code(Y, S, thr):
    """Return dict of arrays (one entry per code). thr: scalar or per-code array."""
    thr = np.broadcast_to(np.asarray(thr, float), (Y.shape[1],))
    k = Y.shape[1]
    out = {n: np.full(k, np.nan) for n in
           ["n_pos", "n_neg", "auroc", "auprc", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity"]}
    for j in range(k):
        m = ~np.isnan(Y[:, j])
        y, s = Y[m, j], S[m, j]
        npos, nneg = int((y == 1).sum()), int((y == 0).sum())
        out["n_pos"][j], out["n_neg"][j] = npos, nneg
        pred = s >= thr[j]
        tp = int(((y == 1) & pred).sum()); fp = int(((y == 0) & pred).sum())
        fn = int(((y == 1) & ~pred).sum()); tn = int(((y == 0) & ~pred).sum())
        out["tp"][j], out["fp"][j], out["fn"][j], out["tn"][j] = tp, fp, fn, tn
        if npos > 0 and nneg > 0:
            out["auroc"][j] = roc_auc_score(y, s)
            out["auprc"][j] = average_precision_score(y, s)
        if npos > 0:
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn)
            out["precision"][j], out["recall"][j] = pr, rc
            out["f1"][j] = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        if nneg > 0:
            out["specificity"][j] = tn / (tn + fp)
    return out


def summary(Y, S, thr):
    pc = per_code(Y, S, thr)
    ev = evaluable(Y)
    tp, fp, fn = (np.nansum(pc[k][ev]) for k in ("tp", "fp", "fn"))
    mp = tp / (tp + fp) if (tp + fp) else 0.0
    mr = tp / (tp + fn) if (tp + fn) else float("nan")
    return {
        "n_images": int(Y.shape[0]),
        "n_evaluable_codes": int(ev.sum()),
        "macro_auroc": float(np.nanmean(pc["auroc"][ev])) if ev.any() else float("nan"),
        "macro_auprc": float(np.nanmean(pc["auprc"][ev])) if ev.any() else float("nan"),
        "macro_precision": float(np.nanmean(pc["precision"][ev])) if ev.any() else float("nan"),
        "macro_recall": float(np.nanmean(pc["recall"][ev])) if ev.any() else float("nan"),
        "macro_f1": float(np.nanmean(pc["f1"][ev])) if ev.any() else float("nan"),
        "micro_precision": float(mp),
        "micro_recall": float(mr),
        "micro_f1": float(2 * mp * mr / (mp + mr)) if (mp + mr) else 0.0,
        "total_tp": int(tp), "total_fp": int(fp), "total_fn": int(fn),
    }


def grouped_bootstrap(stat_fn, groups, n_boot=1000, seed=0, alpha=0.05):
    """Percentile CI for stat_fn(index_array) resampling *groups* (e.g. record_id) with
    replacement, so that all images of one ECG record stay together."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        v = stat_fn(idx)
        if v is not None and not np.isnan(v):
            vals.append(v)
    vals = np.asarray(vals)
    if len(vals) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), int(len(vals))


def macro_auroc(Y, S):
    ev = evaluable(Y)
    if not ev.any():
        return float("nan")
    vals = []
    for j in np.flatnonzero(ev):
        m = ~np.isnan(Y[:, j])
        vals.append(roc_auc_score(Y[m, j], S[m, j]))
    return float(np.mean(vals))


def permutation_test_vs_chance(Y, S, groups, n_perm=1000, seed=0):
    """Two-sided label-permutation test of H0: macro-AUROC = 0.5.
    Labels are permuted between ECG records (groups), keeping the images of one record together."""
    rng = np.random.default_rng(seed)
    obs = macro_auroc(Y, S)
    groups = np.asarray(groups)
    uniq, first = np.unique(groups, return_index=True)
    inv = np.unique(groups, return_inverse=True)[1]
    rec_labels = Y[first]
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(len(uniq))
        null.append(macro_auroc(rec_labels[perm][inv], S))
    null = np.asarray(null)
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(obs - 0.5))) / (n_perm + 1)
    return obs, float(p), null


def ece(y, s, n_bins=15):
    """Expected calibration error over all annotated cells (flattened)."""
    m = ~np.isnan(y)
    y, s = y[m], s[m]
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        k = (s >= a) & (s < b) if b < 1 else (s >= a) & (s <= b)
        if k.any():
            e += k.mean() * abs(y[k].mean() - s[k].mean())
    return float(e)
