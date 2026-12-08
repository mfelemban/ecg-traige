"""Create miniature fake raw datasets in the exact on-disk formats of PTB-XL, GenECG, CODE-15%, CinC 2020 and
Chapman-Shaoxing, from synthetic ECGs with known labels. Used by tests/test_end_to_end.sh to exercise the
whole pipeline (index -> render -> train -> infer -> pipeline -> evaluation) without the real data.
    python tests/make_fake_raw.py /tmp/ecgt_test
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from synthetic import synth  # noqa: E402
from ecgtriage.render.inhouse import fixed_style, random_style, render  # noqa: E402

root = Path(sys.argv[1]) / "raw" if __name__ == "__main__" else None
rng = np.random.default_rng(0)
PATTERNS = {  # label set -> synth kwargs
    "NORM": dict(), "AFIB": dict(af=True, hr=95), "STACH": dict(hr=115, qt=0.30), "SBRAD": dict(hr=48),
    "1AVB": dict(pr=0.28), "LNGQT": dict(qt=0.52, hr=60), "CLBBB": dict(wide=True, qrs=0.10),
    "IMI": dict(st_elev_leads=("II", "III", "aVF"), st_mv=0.25), "ASMI": dict(st_elev_leads=("V1", "V2", "V3"), st_mv=0.3)}
NAMES = list(PATTERNS)


def make(i):
    lab = NAMES[i % len(NAMES)]
    s, _ = synth(**PATTERNS[lab], seed=i)
    return lab, s


def wr(dirp, name, s, fs, comments=None):
    import wfdb
    from scipy.signal import resample_poly
    x = s if fs == 500 else resample_poly(s, int(fs), 500, axis=1)
    dirp.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(name, fs=fs, units=["mV"] * 12, sig_name=["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                p_signal=x.T.astype(float), write_dir=str(dirp), fmt=["16"] * 12, comments=comments or [])


if __name__ == "__main__":
    # ---------------- PTB-XL + GenECG
    P = root / "ptb-xl"
    rows = []
    for i in range(1, 181):
        lab, s = make(i)
        fold = 1 + (i % 10)
        wr(P / "records500" / "00000", f"{i:05d}_hr", s, 500)
        wr(P / "records100" / "00000", f"{i:05d}_lr", s[:, ::5], 100)
        codes = {lab: 100.0} if lab != "NORM" else {"NORM": 100.0, "SR": 0.0}
        if lab != "AFIB" and lab != "NORM":
            codes["SR"] = 0.0
        rows.append({"ecg_id": i, "patient_id": float(1000 + i), "age": 60, "sex": i % 2, "strat_fold": fold,
                     "validated_by_human": True, "scp_codes": str(codes), "report": f"synthetic {lab.lower()} ecg",
                     "filename_lr": f"records100/00000/{i:05d}_lr", "filename_hr": f"records500/00000/{i:05d}_hr"})
        for v, st in (("A", fixed_style()), ("B", random_style(np.random.default_rng(i)))):
            d = root / "genecg" / ("Dataset_A_ECGs_without_imperfections" if v == "A" else "Dataset_B_ECGs_with_imperfections")
            d.mkdir(parents=True, exist_ok=True)
            img, _ = render(s, st)
            cv2.imwrite(str(d / f"{i:05d}_hr_1R.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pd.DataFrame(rows).to_csv(P / "ptbxl_database.csv", index=False)
    pd.DataFrame({"description": [f"{n} (synthetic)" for n in NAMES + ["SR"]]}, index=NAMES + ["SR"]).to_csv(P / "scp_statements.csv")

    # ---------------- CODE-15% (400 Hz, zero-padded to 4096)
    import h5py  # noqa: E402
    from scipy.signal import resample_poly  # noqa: E402
    C15 = root / "code15"; C15.mkdir(parents=True, exist_ok=True)
    ex, tr = [], []
    c15map = {"AFIB": "AF", "STACH": "ST", "SBRAD": "SB", "1AVB": "1dAVb", "CLBBB": "LBBB"}
    for j in range(120):
        lab, s = make(j + 500)
        x = resample_poly(s, 4, 5, axis=1)[:, :4000]
        pad = np.zeros((12, 4096)); pad[:, 48:48 + 4000] = x
        tr.append(pad.T)
        r = {"exam_id": 9000 + j, "age": 55, "is_male": bool(j % 2), "nn_predicted_age": 50, "patient_id": 7000 + j // 2,
             "normal_ecg": lab == "NORM", "death": "", "timey": "", "trace_file": "exams_part0.hdf5"}
        for k in ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]:
            r[k] = c15map.get(lab) == k
        ex.append(r)
    with h5py.File(C15 / "exams_part0.hdf5", "w") as f:
        f["tracings"] = np.array(tr, np.float32)
        f["exam_id"] = np.array([e["exam_id"] for e in ex])
    pd.DataFrame(ex).to_csv(C15 / "exams.csv", index=False)

    # ---------------- CinC 2020 (WFDB with #Dx SNOMED codes)
    sn = {"AFIB": "164889003", "STACH": "427084000", "SBRAD": "426177001", "1AVB": "270492004", "CLBBB": "164909002",
          "NORM": "426783006", "LNGQT": "111975006", "IMI": "164865005", "ASMI": "164865005"}
    for j in range(80):
        lab, s = make(j + 900)
        sub = ["cpsc_2018", "georgia"][j % 2]
        wr(root / "cinc2020" / sub, f"A{j:04d}", s, 500, [f"Age: 60", "Sex: Male", f"Dx: {sn[lab]}"])

    # ---------------- Chapman-Shaoxing (Diagnostics.xlsx + CSV in uV)
    CH = root / "chapman"; (CH / "ECGDataDenoised").mkdir(parents=True, exist_ok=True)
    rh = {"AFIB": "AFIB", "STACH": "ST", "SBRAD": "SB"}
    bt = {"1AVB": "1AVB", "CLBBB": "LBBB", "IMI": "STE", "ASMI": "STE"}
    d = []
    for j in range(60):
        lab, s = make(j + 1300)
        name = f"MUSE_2020_{j:04d}"
        pd.DataFrame((s.T * 1000).round(1), columns=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]).to_csv(
            CH / "ECGDataDenoised" / f"{name}.csv", index=False)
        d.append({"FileName": name, "Rhythm": rh.get(lab, "SR"), "Beat": bt.get(lab, "NONE"), "PatientAge": 60, "Gender": "MALE"})
    pd.DataFrame(d).to_excel(CH / "Diagnostics.xlsx", index=False)
    print(f"fake raw datasets written to {root}")
