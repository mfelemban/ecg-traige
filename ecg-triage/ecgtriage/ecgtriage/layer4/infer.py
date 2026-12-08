"""Export CNN logits for every val / test / dev image (format of the evaluation suite: image_id + one
logit column per code), optionally with MC-dropout uncertainty.

  python -m ecgtriage.layer4.infer --config my.yaml --experiment final            -> predictions/convnext_4src_aug.csv
  python -m ecgtriage.layer4.infer --config my.yaml --random-head                 -> predictions/convnext_random_head.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .. import config as C
from .data import ECGImages
from .train import build_model, predict

NAMES = {"final": "convnext_4src_aug", "genecg_only": "convnext_genecg_aug", "four_src_noaug": "convnext_4src_noaug",
         "final_nogenecg": "convnext_3src_aug", "ptbxl_only": "convnext_ptbxl_aug", "three_src_noaug": "convnext_3src_noaug"}


def load_model(cfg, experiment, dev):
    ck = torch.load(cfg.path("work", "runs") / experiment / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(cfg, len(ck["codes"]), pretrained=False)
    m.load_state_dict(ck["state"])
    return m.to(dev).to(memory_format=torch.channels_last).eval(), ck["codes"]


@torch.no_grad()
def mc_dropout(model, x, passes=20):
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()
    p = torch.stack([torch.sigmoid(model(x)) for _ in range(passes)])
    model.eval()
    return p.mean(0), p.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--experiment", default="final")
    ap.add_argument("--random-head", action="store_true", help="ImageNet backbone + untrained head (chance control)")
    ap.add_argument("--splits", nargs="*", default=["val", "test", "dev"])
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override, None if a.random_head else a.experiment)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ev = cfg.path("work", "eval")
    codes = (cfg.path("work", "index") / "codes.txt").read_text().split()
    if a.random_head:
        torch.manual_seed(cfg["seed"])
        # ImageNet-1k weights in real runs (model.pretrained: true); untrained 52-class head
        model = build_model(cfg, len(codes), pretrained=cfg["model"]["pretrained"]).to(dev).to(memory_format=torch.channels_last).eval()
        name = "convnext_random_head"
    else:
        model, codes = load_model(cfg, a.experiment, dev)
        name = NAMES.get(a.experiment, a.experiment)
    man = pd.read_csv(ev / "manifest.csv", dtype=str).fillna("")
    man = man[man.split.isin(a.splits)].drop_duplicates("image_id").reset_index(drop=True)
    ds = ECGImages(man, np.zeros((len(man), len(codes))), cfg["model"]["img_h"], cfg["model"]["img_w"])
    dl = DataLoader(ds, batch_size=64, num_workers=cfg["train"]["num_workers"])
    L = predict(model, dl, dev, cfg["train"]["amp"])
    out = pd.DataFrame(L, columns=codes)
    out.insert(0, "image_id", man.image_id.values)
    f = C.ensure(ev / "predictions") / f"{name}.csv"
    out.to_csv(f, index=False)
    print(f"wrote {len(out)} rows -> {f}")


if __name__ == "__main__":
    main()
