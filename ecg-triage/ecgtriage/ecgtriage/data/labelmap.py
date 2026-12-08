"""Harmonization of source labels to PTB-XL SCP-ECG statements (manuscript Section 3.2).

Every source maps its labels to SCP-ECG codes. The set of SCP codes a source can express is its
*vocabulary*; codes outside a source's vocabulary are 'not annotated' (NaN) for its records and
are masked from the loss and from evaluation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- CODE-15% (6 labels)
CODE15_MAP = {"1dAVb": "1AVB", "RBBB": "CRBBB", "LBBB": "CLBBB", "SB": "SBRAD", "AF": "AFIB", "ST": "STACH"}

# ---------------------------------------------------------------- CinC 2020 (SNOMED-CT via official abbreviations)
# keys = 'Abbreviation' column of dx_mapping_scored.csv / dx_mapping_unscored.csv (PhysioNet/CinC 2020)
CINC_ABBR_MAP = {
    "IAVB": "1AVB", "AF": "AFIB", "AFL": "AFLT", "CRBBB": "CRBBB", "RBBB": "CRBBB", "IRBBB": "IRBBB",
    "LAnFB": "LAFB", "LPFB": "LPFB", "LBBB": "CLBBB", "ILBBB": "ILBBB", "LQRSV": "LVOLT", "NSIVCB": "IVCD",
    "PR": "PACE", "VPP": "PACE", "PAC": "PAC", "SVPB": "PAC", "PVC": "PVC", "VPB": "PVC", "VEB": "PVC",
    "LQT": "LNGQT", "SA": "SARRH", "SB": "SBRAD", "NSR": "SR", "STach": "STACH", "TInv": "INVT",
    "IIAVB": "2AVB", "MoI": "2AVB", "CHB": "3AVB", "LVH": "LVH", "RVH": "RVH", "WPW": "WPW",
    "PSVT": "PSVT", "SVT": "SVTAC", "ATach": "SVTAC", "STD": "STD_", "STE": "STE_", "NSSTTA": "NST_",
    "LAE": "LAO/LAE", "LAA": "LAO/LAE", "LAH": "LAO/LAE", "RAAb": "RAO/RAE", "RAH": "RAO/RAE",
    "AB": "BIGU", "VBig": "BIGU", "SVB": "BIGU", "VTrig": "TRIGU", "LPR": "1AVB",
    "AnMI": "AMI", "IIs": "ISCIN", "LIs": "ISCLA", "AnMIs": "ISCAN", "TAb": "NDT", "QAb": "QWAVE",
}


def snomed_to_scp() -> dict[str, str]:
    m = {}
    for f in ["cinc2020_dx_mapping_scored.csv", "cinc2020_dx_mapping_unscored.csv"]:
        d = pd.read_csv(HERE / f)
        for _, r in d.iterrows():
            scp = CINC_ABBR_MAP.get(str(r["Abbreviation"]))
            if scp:
                m[str(int(r["SNOMED CT Code"]))] = scp
    return m


# ---------------------------------------------------------------- Chapman-Shaoxing (Zheng et al. 2020)
CHAPMAN_RHYTHM = {"SB": "SBRAD", "ST": "STACH", "AFIB": "AFIB", "AF": "AFLT", "SVT": "SVTAC", "AT": "SVTAC",
                  "AVNRT": "PSVT", "AVRT": "PSVT", "SA": "SARRH", "SR": "SR"}
CHAPMAN_BEAT = {"1AVB": "1AVB", "2AVB": "2AVB", "2AVB1": "2AVB", "2AVB2": "2AVB", "3AVB": "3AVB",
                "LBBB": "CLBBB", "RBBB": "CRBBB", "IVB": "IVCD", "LFBBB": "LAFB", "LVH": "LVH",
                "LVHV": "VCLVH", "RVH": "RVH", "LVQRSAL": "LVOLT", "LVQRSLL": "LVOLT", "APB": "PAC",
                "VPB": "PVC", "VEB": "PVC", "WPW": "WPW", "STDD": "STD_", "STE": "STE_", "TWO": "INVT",
                "TWC": "NDT", "AQW": "QWAVE", "RAH": "RAO/RAE"}


def vocab(source: str, codes: list[str]) -> set[str]:
    """SCP codes (within the model's code list) that a source annotates."""
    if source in ("ptbxl", "genecg"):
        v = set(codes)
    elif source == "code15":
        v = set(CODE15_MAP.values())
    elif source == "cinc2020":
        v = set(snomed_to_scp().values())
    elif source == "chapman":
        v = set(CHAPMAN_RHYTHM.values()) | set(CHAPMAN_BEAT.values()) | {"NORM"}
    else:
        raise ValueError(source)
    return v & set(codes)


def label_row(source: str, present: set[str], codes: list[str]) -> dict:
    """1/0 for codes in the source vocabulary, NaN otherwise."""
    v = vocab(source, codes)
    return {c: (1.0 if c in present else 0.0) if c in v else float("nan") for c in codes}
