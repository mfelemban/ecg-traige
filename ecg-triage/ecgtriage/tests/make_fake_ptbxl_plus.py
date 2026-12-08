"""Fake PTB-XL+ feature file for the fake PTB-XL records (reference = synthetic ground truth)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_fake_raw import NAMES, PATTERNS  # noqa: E402  (importing runs nothing heavy? see guard below)
from synthetic import synth  # noqa: E402

root = Path(sys.argv[1]) / "raw"
db = pd.read_csv(root / "ptb-xl" / "ptbxl_database.csv")
rows = []
for i in db.ecg_id:
    lab = NAMES[i % len(NAMES)]
    _, t = synth(**PATTERNS[lab], seed=i)
    rows.append({"ecg_id": i, "HR__Global": t["hr"], "PR_Int_Global": t["pr"], "QRS_Dur_Global": t["qrs"],
                 "QT_Int_Global": t["qt"], "QT_IntBazett_Global": t["qtc"], "QRS_Axis": 60.0, "P_Amp_II": 0.12})
d = root / "ptb-xl-plus" / "features"
d.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(d / "unig_features.csv", index=False)
pd.DataFrame({"feature": ["HR__Global", "PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global", "QT_IntBazett_Global", "QRS_Axis", "P_Amp_II"],
              "description": ["heart rate", "PR interval", "QRS duration", "QT interval", "QT corrected Bazett", "QRS axis",
                              "P amplitude lead II"]}).to_csv(d / "feature_description.csv", index=False)
print(f"fake PTB-XL+ features -> {d}")
