"""Readers for the five public datasets. Each `iter_<source>` yields record dicts with metadata and
the set of SCP codes present; `load_<source>` returns the 12-lead signal (mV) and its sampling rate.

Lead order everywhere: I, II, III, aVR, aVL, aVF, V1..V6.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .labelmap import CHAPMAN_BEAT, CHAPMAN_RHYTHM, CODE15_MAP, snomed_to_scp


# ================================================================== PTB-XL
def iter_ptbxl(root: Path):
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    for eid, r in db.iterrows():
        scp = ast.literal_eval(r.scp_codes)
        yield {"source": "ptbxl", "record_id": str(int(eid)), "patient_id": str(int(r.patient_id)),
               "fold": int(r.strat_fold), "validated_by_human": bool(r.validated_by_human),
               "sex": "M" if r.sex == 0 else "F", "age": r.age, "report": str(r.report),
               "ref": r.filename_hr, "codes": set(scp)}


def load_ptbxl(root: Path, ref: str):
    import wfdb
    sig, f = wfdb.rdsamp(str(root / ref))
    return sig.T.astype(np.float32), float(f["fs"])


# ================================================================== CODE-15%
def iter_code15(root: Path, parts: list[int]):
    ex = pd.read_csv(root / "exams.csv")
    ex["part"] = ex.trace_file.str.extract(r"part(\d+)").astype(float)
    ex = ex[ex.part.isin(parts)]
    for _, r in ex.iterrows():
        present = {CODE15_MAP[k] for k in CODE15_MAP if bool(r[k])}
        yield {"source": "code15", "record_id": str(int(r.exam_id)), "patient_id": str(int(r.patient_id)),
               "fold": -1, "sex": "M" if bool(r.is_male) else "F", "age": r.age,
               "ref": f"{r.trace_file}", "codes": present}


_H5 = {}


def load_code15(root: Path, ref: str, record_id: str):
    import h5py
    f = _H5.get(ref)
    if f is None:
        f = _H5[ref] = h5py.File(root / ref, "r")
        f.idx = {int(e): i for i, e in enumerate(f["exam_id"][:])}
    x = f["tracings"][f.idx[int(record_id)]].T.astype(np.float32)  # (12, 4096) at 400 Hz
    nz = np.flatnonzero(np.abs(x).sum(0) > 0)
    if len(nz):
        x = x[:, nz[0]:nz[-1] + 1]  # remove symmetric zero padding
    return x, 400.0


# ================================================================== CinC 2020 (selected subsets)
def iter_cinc2020(root: Path, subsets: list[str]):
    m = snomed_to_scp()
    for sub in subsets:
        for hea in sorted((root / sub).rglob("*.hea")):
            txt = hea.read_text(errors="ignore")
            dx = re.search(r"#\s*Dx:\s*([\d,\s]+)", txt)
            codes = {m[c.strip()] for c in (dx.group(1).split(",") if dx else []) if c.strip() in m}
            first = txt.splitlines()[0].split()
            fs, n = float(first[2]), int(first[3])
            if n / fs < 10.0:            # pages are 10 s; shorter recordings are not used
                continue
            sex = re.search(r"#\s*Sex:\s*(\w+)", txt)
            age = re.search(r"#\s*Age:\s*([\d.]+)", txt)
            rid = f"{sub}/{hea.stem}"
            yield {"source": "cinc2020", "record_id": rid, "patient_id": rid, "fold": -1,
                   "subset": sub, "sex": (sex.group(1)[0].upper() if sex else ""),
                   "age": float(age.group(1)) if age else np.nan,
                   "ref": str(hea.with_suffix("").relative_to(root)), "codes": codes}


def load_cinc2020(root: Path, ref: str):
    import wfdb
    sig, f = wfdb.rdsamp(str(root / ref))
    names = [s.upper() for s in f["sig_name"]]
    order = [names.index(l.upper()) for l in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]]
    x = sig[:, order].T.astype(np.float32)
    if np.nanmax(np.abs(x)) > 50:     # some subsets are stored in uV
        x = x / 1000.0
    return x, float(f["fs"])


# ================================================================== Chapman-Shaoxing (figshare release, 10,646 patients)
def iter_chapman(root: Path):
    d = pd.read_excel(root / "Diagnostics.xlsx")
    for _, r in d.iterrows():
        rh = CHAPMAN_RHYTHM.get(str(r.Rhythm).strip())
        beats = [b for b in str(r.Beat).split() if b and b != "NONE"]
        codes = {CHAPMAN_BEAT[b] for b in beats if b in CHAPMAN_BEAT}
        if rh:
            codes.add(rh)
        if str(r.Rhythm).strip() == "SR" and not beats:
            codes.add("NORM")
        yield {"source": "chapman", "record_id": str(r.FileName), "patient_id": str(r.FileName), "fold": -1,
               "sex": "M" if str(r.Gender).upper().startswith("M") else "F", "age": r.PatientAge,
               "ref": f"ECGDataDenoised/{r.FileName}.csv", "codes": codes,
               "chapman_rhythm": str(r.Rhythm), "chapman_beat": str(r.Beat)}


def load_chapman(root: Path, ref: str):
    x = pd.read_csv(root / ref).values.T.astype(np.float32) / 1000.0   # uV -> mV, (12, 5000)
    return x, 500.0


# ================================================================== common
def to_500hz_10s(x: np.ndarray, fs: float, start_s: float = 0.0) -> np.ndarray:
    """Resample to 500 Hz and cut/pad to exactly 10 s (5000 samples)."""
    from scipy.signal import resample_poly
    from fractions import Fraction
    x = np.nan_to_num(x)
    if fs != 500:
        fr = Fraction(500 / fs).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=1)
    s = int(start_s * 500)
    x = x[:, s:s + 5000]
    if x.shape[1] < 5000:
        x = np.pad(x, ((0, 0), (0, 5000 - x.shape[1])))
    return x.astype(np.float32)
