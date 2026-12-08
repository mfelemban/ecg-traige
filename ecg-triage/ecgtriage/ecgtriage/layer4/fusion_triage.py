"""Layer 4b-d - rule-CNN fusion (Table 7), triage (Table 8) and plain-language narrative.

fuse(c, r, suppressed)   c: CNN probabilities, r: rule scores (dict code -> score)
triage(scores)           highest tier among codes >= safety threshold
narrative(...)           deterministic template; optional local LLM (Ollama) with retrieval of the two most
                         similar PTB-XL *training-fold* reports and a guard on triage level and heart rate.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from .. import config as C

TIERS = ["ROUTINE", "URGENT", "CRITICAL"]


def tier_map():
    t = pd.read_csv(C.REPO / "configs" / "triage_map.csv", comment="#")
    return dict(zip(t.code, t.tier))


def fuse(c: dict, r: dict, suppressed: set, cfg) -> dict:
    f, ov = cfg["fusion"], set(cfg["override_codes"])
    out = {}
    for k in c:
        ck, rk = c[k], r.get(k, 0.0)
        rf, cf = rk >= f["fire"], ck >= f["fire"]
        if k in suppressed and cf:
            out[k] = f["suppress"] * ck
        elif rf and cf:
            out[k] = min(1.0, f["agree_boost"] * max(rk, ck))
        elif rf and not cf:
            # rule fires alone: override codes are raised to 0.85 r; other codes are not raised (0.08 r)
            out[k] = max(ck, f["override"] * rk) if k in ov else max(ck, f["block"] * rk)
        else:
            out[k] = ck
    return out


def triage(scores: dict, thr: float, tmap: dict) -> tuple[str, list[str]]:
    hits = [k for k, v in scores.items() if v >= thr]
    lvl = max([TIERS.index(tmap.get(k, "ROUTINE")) for k in hits], default=0)
    # pre-excited AF (WPW + AF): AV-nodal blockers contraindicated -> CRITICAL
    if "WPW" in hits and "AFIB" in hits:
        lvl = 2
    return TIERS[lvl], sorted(hits, key=lambda k: -scores[k])


def describe(codes: list[str], cfg=None) -> dict:
    p = cfg.path("work", "index") / "scp_descriptions.csv" if cfg is not None else C.REPO / "configs" / "scp_descriptions.csv"
    if p.exists():
        d = pd.read_csv(p).set_index("code").description.to_dict()
        return {c: d.get(c, c) for c in codes}
    return {c: c for c in codes}


def template_narrative(tier, report_codes, meas_g, quality_flag, desc):
    hr = meas_g.get("hr")
    parts = [f"Triage: {tier}."]
    if quality_flag:
        parts.append("Image quality is limited; interpretation is inconclusive and needs manual review.")
    if np.isfinite(hr if hr is not None else np.nan):
        parts.append(f"Heart rate about {hr:.0f} bpm.")
    if report_codes:
        parts.append("Findings: " + "; ".join(desc.get(c, c) for c in report_codes[:6]) + ".")
    else:
        parts.append("No condition exceeded the reporting threshold.")
    parts.append("Automated, investigational output - not a diagnosis; confirm with a clinician.")
    return " ".join(parts)


class Narrator:
    """Optional LLM narrative with retrieval over PTB-XL training-fold reports (never test reports)."""

    def __init__(self, cfg, codes):
        self.cfg, self.codes = cfg, codes
        self.on = cfg["narrative"]["llm"]
        if self.on:
            rec = pd.read_csv(cfg.path("work", "index") / "records.csv", dtype={"record_id": str})
            lab = pd.read_csv(cfg.path("work", "index") / "labels_records.csv").set_index("key")
            tr = rec[(rec.source == "ptbxl") & (rec.split == "train")]
            self.reports = tr.report.fillna("").tolist()
            self.sets = [set(lab.columns[(lab.loc[k] == 1).values]) for k in tr.key]

    def __call__(self, tier, report_codes, meas_g, quality_flag, desc):
        base = template_narrative(tier, report_codes, meas_g, quality_flag, desc)
        if not self.on:
            return base, "template"
        q = set(report_codes)
        sim = [len(q & s) / max(1, len(q | s)) for s in self.sets]
        idx = np.argsort(sim)[-self.cfg["narrative"]["rag_k"]:]
        ex = "\n".join(f"- {self.reports[i]}" for i in idx)
        prompt = (f"You write a short (3 sentences) plain-language ECG summary for an emergency clinician.\n"
                  f"Triage level: {tier}. Heart rate: {meas_g.get('hr', float('nan')):.0f} bpm.\n"
                  f"Findings: {', '.join(desc.get(c, c) for c in report_codes) or 'none'}.\n"
                  f"Example reports written by cardiologists for similar ECGs:\n{ex}\n"
                  f"State the triage level exactly as given. Do not add findings that are not listed.")
        try:
            req = urllib.request.Request(self.cfg["narrative"]["ollama_url"] + "/api/generate",
                                         data=json.dumps({"model": self.cfg["narrative"]["model"], "prompt": prompt,
                                                          "stream": False}).encode(), headers={"Content-Type": "application/json"})
            txt = json.loads(urllib.request.urlopen(req, timeout=120).read())["response"].strip()
        except Exception:  # noqa: BLE001
            return base, "template (LLM unavailable)"
        # hallucination guard: triage level must match; any stated heart rate within 25 %
        import re
        if tier not in txt.upper():
            return base, "template (guard: triage level)"
        hr = meas_g.get("hr")
        for n in re.findall(r"(\d{2,3})\s*(?:bpm|beats)", txt):
            if hr and abs(float(n) - hr) / hr >= 0.25:
                return base, "template (guard: heart rate)"
        return txt, "llm"
