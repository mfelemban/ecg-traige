"""Create a small SYNTHETIC dataset in the expected file formats so that every script can be
smoke-tested before your real files are ready:   python make_demo_data.py && ./run_all.sh --demo
The numbers produced from demo data are meaningless.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from common import HERE, load_config

rng = np.random.default_rng(0)
cfg = load_config()
codes = cfg["codes"]
K = len(codes)
D = HERE / "demo"
(D / "data" / "predictions").mkdir(parents=True, exist_ok=True)
(D / "data" / "images").mkdir(parents=True, exist_ok=True)

rows, labs, logit_final, logit_zero = [], [], [], []
prev = rng.uniform(0.01, 0.15, K)
annot = {"genecg": np.ones(K, bool), "ptbxl": np.ones(K, bool), "cinc": rng.random(K) < 0.5,
         "code15": np.isin(codes, ["1AVB", "CRBBB", "CLBBB", "SBRAD", "AFIB", "STACH"]),
         "chapman": rng.random(K) < 0.3}
rid = 100000


def add(source, split, setname, n_rec, variants=("",)):
    global rid
    for _ in range(n_rec):
        rid += 1
        y = (rng.random(K) < prev).astype(float)
        y[~annot[source]] = np.nan
        for v in variants:
            iid = f"{source}_{setname or split}_{rid}_{v or 'x'}"
            rows.append({"image_id": iid, "record_id": str(rid), "patient_id": f"p{rid}", "source": source,
                         "split": split, "set": setname, "variant": v,
                         "image_path": str(D / "data" / "images" / "blank.png")})
            labs.append([iid, *y])
            z = np.nan_to_num(y) * 2.2 + rng.normal(-2.5, 1.0, K)
            logit_final.append([iid, *z]); logit_zero.append([iid, *rng.normal(0, 1, K)])


add("genecg", "train", "", 300, ("A", "B")); add("code15", "train", "", 200); add("cinc", "train", "", 200)
add("ptbxl", "train", "", 150)
add("genecg", "val", "", 60, ("A", "B")); add("code15", "val", "", 40)
add("genecg", "test", "genecg_test", 42, ("A", "B")); add("code15", "test", "code15_test", 120)
add("ptbxl", "test", "ptbxl_f10_eik", 150); add("chapman", "test", "chapman", 120)
add("genecg", "dev", "benchmark35", 35, ("A",))
m = pd.DataFrame(rows)
# plant one overlapping record between genecg_test and ptbxl_f10_eik (as in the paper)
r0 = m[m.set == "genecg_test"].record_id.iloc[0]
m.loc[m[m.set == "ptbxl_f10_eik"].index[0], "record_id"] = r0
m.to_csv(D / "data" / "manifest.csv", index=False)
pd.DataFrame(labs, columns=["image_id", *codes]).to_csv(D / "data" / "labels.csv", index=False)
pd.DataFrame(logit_final, columns=["image_id", *codes]).to_csv(D / "data" / "predictions" / "convnext_4src_aug.csv", index=False)
pd.DataFrame(logit_zero, columns=["image_id", *codes]).to_csv(D / "data" / "predictions" / "convnext_random_head.csv", index=False)
# rule scores
rs = pd.DataFrame(logit_final, columns=["image_id", *codes]).set_index("image_id")
rs = (1 / (1 + np.exp(-(rs + rng.normal(0, 1.5, rs.shape))))).where(rng.random(rs.shape) < 0.3, 0.0)
rs.reset_index().to_csv(D / "data" / "rule_scores.csv", index=False)
# layer-2 measurements + PTB-XL+ reference for genecg_test
g = m[m.set == "genecg_test"]
ref = pd.DataFrame({"ecg_id": g.record_id.astype(int).unique()})
n = len(ref)
ref["HR__Global"] = rng.normal(75, 15, n); ref["PR_Int_Global"] = rng.normal(160, 25, n)
ref["QRS_Dur_Global"] = rng.normal(95, 15, n); ref["QT_Int_Global"] = rng.normal(390, 30, n)
ref["QT_IntBazett_Global"] = rng.normal(420, 25, n); ref["QRS_Axis"] = rng.normal(30, 40, n)
ref["P_Amp_II"] = rng.normal(0.1, 0.05, n)
(D / "data" / "ptbxl_plus" / "features").mkdir(parents=True, exist_ok=True)
ref.to_csv(D / "data" / "ptbxl_plus" / "features" / "unig_features.csv", index=False)
R = ref.set_index(ref.ecg_id.astype(str))
meas = []
for _, r in g.iterrows():
    q = R.loc[r.record_id]; s = 1 if r.variant == "A" else 2
    meas.append({"image_id": r.image_id, "hr": q.HR__Global + rng.normal(0, 2 * s), "pr": q.PR_Int_Global + rng.normal(0, 12 * s),
                 "qrs": q.QRS_Dur_Global + rng.normal(0, 8 * s), "qt": q.QT_Int_Global + rng.normal(0, 15 * s),
                 "qtc": q.QT_IntBazett_Global + rng.normal(0, 18 * s), "axis": q.QRS_Axis + rng.normal(0, 10 * s),
                 "p_present": int(abs(q.P_Amp_II) > 0.05 if rng.random() > 0.1 * s else rng.random() < .5)})
pd.DataFrame(meas).to_csv(D / "data" / "layer2_measurements.csv", index=False)

c = yaml.safe_load(open(HERE / "config" / "config.yaml"))
c["base_dir"] = ".."
c["paths"]["results"] = "results"
c["bootstrap"]["n"] = 200
c["benchmark_exclude"] = list(m[m.set == "benchmark35"].image_id.iloc[:2])
(D / "config").mkdir(exist_ok=True)
yaml.safe_dump(c, open(D / "config" / "config.yaml", "w"), sort_keys=False)
print(f"demo data written to {D}  ({len(m)} images)")
