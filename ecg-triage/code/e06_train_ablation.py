"""E6 - Controlled ablation with the final ConvNeXt-T configuration (R1.4, R3.5, R3.6).

Trains ConvNeXt-T with everything fixed except
    --sources   which training sources are used          (e.g. genecg  vs  genecg,code15,ptbxl,cinc)
    --no-renderer-aug   disables the renderer-diverse augmentation
and exports logits for every val/test image in the manifest, in the predictions format, so that
e02/e03 can evaluate it exactly like the final model.

Runs (Table 15 of the manuscript):
  python e06_train_ablation.py --name convnext_genecg_aug   --sources genecg
  python e06_train_ablation.py --name convnext_4src_noaug   --sources genecg,code15,ptbxl,cinc --no-renderer-aug
  (optional, to check that this script reproduces the final model)
  python e06_train_ablation.py --name convnext_4src_aug_repro --sources genecg,code15,ptbxl,cinc

IMPORTANT: set config.ablation (img_size, lr, epochs, ASL, missing_labels) to the values of
the final model. If your own training code is available, prefer it and only change the two
factors above - the paper must state that everything else was held fixed.
Requires: torch, torchvision, timm, pillow.
"""
import argparse
import io
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from common import codes_from_config, load_config, p, read_labels, read_manifest
from metrics import macro_auroc


# ---------------------------------------------------------------- renderer-diverse augmentation
class RendererAug:
    """Changes the 'look' of the ECG page while keeping the waveform: background tint, grid colour,
    density and line width, contrast/brightness, blur, JPEG compression, perspective, rotation."""

    def __init__(self, p_grid=0.5, p_jpeg=0.5, p_persp=0.3):
        self.p_grid, self.p_jpeg, self.p_persp = p_grid, p_jpeg, p_persp
        self.jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.05)
        self.persp = T.RandomPerspective(distortion_scale=0.15, p=1.0, fill=255)

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        if random.random() < self.p_grid:  # overlay a synthetic grid of random colour/spacing
            w, h = img.size
            grid = Image.new("RGB", img.size, (255, 255, 255))
            d = ImageDraw.Draw(grid)
            col = tuple(int(c) for c in np.random.randint(150, 255, 3))
            step = random.choice([4, 5, 6, 8, 10, 12, 20, 25])
            lw = random.choice([1, 1, 2])
            for x in range(0, w, step):
                d.line([(x, 0), (x, h)], fill=col, width=lw)
            for y in range(0, h, step):
                d.line([(0, y), (w, y)], fill=col, width=lw)
            img = Image.fromarray(np.minimum(np.asarray(img), np.asarray(grid)))
        if random.random() < 0.5:  # paper tint
            tint = np.random.uniform(0.85, 1.0, 3)
            img = Image.fromarray((np.asarray(img) * tint).clip(0, 255).astype(np.uint8))
        img = self.jitter(img)
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
        if random.random() < 0.2:
            img = img.convert("L").convert("RGB")
        if random.random() < self.p_persp:
            img = self.persp(img)
        if random.random() < 0.3:
            img = img.rotate(random.uniform(-3, 3), fillcolor=(255, 255, 255))
        if random.random() < self.p_jpeg:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(20, 90))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return img


class ECGImages(Dataset):
    def __init__(self, df, Y, size, aug=None):
        self.df, self.Y, self.aug = df.reset_index(drop=True), Y, aug
        self.tf = T.Compose([T.Resize((size, size)), T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.image_path).convert("RGB")
        if self.aug:
            img = self.aug(img)
        return self.tf(img), torch.tensor(self.Y[i], dtype=torch.float32), i


# ---------------------------------------------------------------- asymmetric loss with label mask
class ASL(nn.Module):
    """Asymmetric loss (Ridnik et al., ICCV 2021). NaN targets (code not annotated) are masked."""

    def __init__(self, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gp, self.gn, self.clip, self.eps = gamma_pos, gamma_neg, clip, eps

    def forward(self, logits, y):
        mask = ~torch.isnan(y)
        y = torch.nan_to_num(y)
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        lp = y * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gp
        ln = (1 - y) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gn
        loss = -(lp + ln) * mask
        return loss.sum() / mask.sum().clamp(min=1)


def device_of(s):
    if s != "auto":
        return torch.device(s)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for x, _, _ in loader:
        out.append(model(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", required=True, help="comma-separated values of manifest.source")
    ap.add_argument("--no-renderer-aug", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train", type=int, help="debug: subsample training images")
    a = ap.parse_args()
    import timm

    cfg = load_config(a.config)
    A = cfg["ablation"]
    codes = codes_from_config(cfg)
    random.seed(A["seed"]); np.random.seed(A["seed"]); torch.manual_seed(A["seed"])
    m = read_manifest(cfg)
    Yall = read_labels(cfg, codes)
    if A["missing_labels"] == "negative":
        Yall = Yall.fillna(0.0)
    srcs = [s.strip() for s in a.sources.split(",")]
    tr = m[(m.split == "train") & m.source.isin(srcs)]
    va = m[(m.split == "val") & m.source.isin(srcs)]
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=0)
    print(f"train images: {len(tr)} from {srcs}; val images: {len(va)}; renderer aug: {not a.no_renderer_aug}")

    size = A["img_size"]
    aug = None if a.no_renderer_aug else RendererAug()
    dl_tr = DataLoader(ECGImages(tr, Yall.loc[tr.image_id].values, size, aug), batch_size=A["batch_size"],
                       shuffle=True, num_workers=A["num_workers"], drop_last=len(tr) > A["batch_size"])
    dl_va = DataLoader(ECGImages(va, Yall.loc[va.image_id].values, size), batch_size=A["batch_size"],
                       num_workers=A["num_workers"])
    dev = device_of(A["device"])
    model = timm.create_model(A["backbone"], pretrained=A["pretrained"], num_classes=len(codes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=A["lr"], weight_decay=A["weight_decay"])
    epochs = a.epochs or A["epochs"]
    steps = max(1, epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    crit = ASL(**A["asl"])
    ckpt = p(cfg, "results") / "e06" / f"{a.name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, patience = -1.0, 0
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(x)
        L = predict(model, dl_va, dev)
        auc = macro_auroc(Yall.loc[va.image_id].values, 1 / (1 + np.exp(-L))) if len(va) else float("nan")
        print(f"epoch {ep+1}/{epochs} loss={tot/max(1,len(tr)):.4f} val macro-AUROC={auc:.4f} ({time.time()-t0:.0f}s)")
        if np.isnan(auc) or auc > best:
            best, patience = (auc if not np.isnan(auc) else best), 0
            torch.save(model.state_dict(), ckpt)
        else:
            patience += 1
            if patience >= 5:
                print("early stopping"); break
    model.load_state_dict(torch.load(ckpt, map_location=dev))

    ev = m[m.split.isin(["val", "test", "dev"])]
    ev = ev[ev.image_id.isin(Yall.index)]
    L = predict(model, DataLoader(ECGImages(ev, Yall.loc[ev.image_id].values, size),
                                  batch_size=A["batch_size"], num_workers=A["num_workers"]), dev)
    out = pd.DataFrame(L, columns=codes); out.insert(0, "image_id", ev.image_id.values)
    f = p(cfg, "predictions_dir") / f"{a.name}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(f, index=False)
    print(f"wrote logits for {len(out)} images -> {f}\nnext: python e03_evaluate.py --model {a.name}")


if __name__ == "__main__":
    main()
