"""Layer 4a - CNN training (manuscript Section 3.9.1).

ConvNeXt-T (ImageNet-1k initialisation, full fine-tuning), K sigmoid outputs, asymmetric loss with the
label mask (codes a source does not annotate are excluded), AdamW + cosine schedule with warm-up, mixed
precision, source-balanced sampling, early stopping on validation macro-AUROC. Multi-GPU via torchrun.

  torchrun --nproc_per_node 4 -m ecgtriage.layer4.train --config my.yaml --experiment final
  python -m ecgtriage.layer4.train --config my.yaml --experiment genecg_only
Outputs work/runs/<experiment>/: best.pt, train_log.csv, config_used.yaml
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from .. import config as C
from .data import ECGImages, RendererAug, select, source_weights


class ASL(nn.Module):
    """Asymmetric loss (Ridnik et al., 2021) with a mask for non-annotated labels (NaN targets)."""

    def __init__(self, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gp, self.gn, self.clip, self.eps = gamma_pos, gamma_neg, clip, eps

    def forward(self, logits, y):
        mask = ~torch.isnan(y)
        y = torch.nan_to_num(y)
        p = torch.sigmoid(logits.float())
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        lp = y * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gp
        ln = (1 - y) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gn
        return (-(lp + ln) * mask).sum() / mask.sum().clamp(min=1)


def build_model(cfg, n_out, pretrained=None):
    import timm
    return timm.create_model(cfg["model"]["backbone"], pretrained=cfg["model"]["pretrained"] if pretrained is None else pretrained,
                             num_classes=n_out, drop_rate=cfg["model"]["drop_rate"])


def macro_auroc(Y, P):
    from sklearn.metrics import roc_auc_score
    v = []
    for j in range(Y.shape[1]):
        m = ~np.isnan(Y[:, j])
        y = Y[m, j]
        if y.size and 0 < y.sum() < y.size:
            v.append(roc_auc_score(y, P[m, j]))
    return float(np.mean(v)) if v else float("nan")


@torch.no_grad()
def predict(model, loader, dev, amp=True):
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(dev.type, enabled=amp and dev.type == "cuda"):
            out.append(model(x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("-o", "--override", nargs="*", default=[])
    ap.add_argument("--max-train", type=int, help="debug: subsample training images")
    a = ap.parse_args()
    cfg = C.load(a.config, a.override, a.experiment)
    E, Tr, Mo = cfg["experiment"], cfg["train"], cfg["model"]
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(dev)
    else:
        rank, world = 0, 1
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    seed = cfg["seed"] + rank
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    ev = cfg.path("work", "eval")
    codes = (cfg.path("work", "index") / "codes.txt").read_text().split()
    man = pd.read_csv(ev / "manifest.csv", dtype=str).fillna("")
    lab = pd.read_csv(ev / "labels.csv", dtype={"image_id": str}).set_index("image_id")[codes]
    tr = select(man, "train", E["sources"], E["variants"])
    va = select(man, "val", E["sources"], E["val_variants"])
    if a.max_train:
        tr = tr.sample(min(a.max_train, len(tr)), random_state=0).reset_index(drop=True)
    Ytr, Yva = lab.loc[tr.image_id].values, lab.loc[va.image_id].values
    if Tr["missing_labels"] == "negative":
        Ytr = np.nan_to_num(Ytr)
    run = C.ensure(cfg.path("work", "runs") / a.experiment)
    if rank == 0:
        print(f"[{a.experiment}] train {len(tr)} images {tr.source.value_counts().to_dict()}  val {len(va)}  "
              f"renderer aug {E['renderer_augmentation']}  device {dev} x{world}")
        yaml.safe_dump(dict(cfg), open(run / "config_used.yaml", "w"))

    H, W = Mo["img_h"], Mo["img_w"]
    ds_tr = ECGImages(tr, Ytr, H, W, RendererAug() if E["renderer_augmentation"] else None)
    ds_va = ECGImages(va, Yva, H, W)
    wts = source_weights(tr, Tr["source_weights"])
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.as_tensor(wts), num_samples=len(tr) // world, replacement=True, generator=g)
    dl_tr = DataLoader(ds_tr, batch_size=Tr["batch_size"], sampler=sampler, num_workers=Tr["num_workers"],
                       pin_memory=True, drop_last=True, persistent_workers=Tr["num_workers"] > 0)
    dl_va = DataLoader(ds_va, batch_size=Tr["batch_size"] * 2, num_workers=Tr["num_workers"], pin_memory=True)

    model = build_model(cfg, len(codes)).to(dev).to(memory_format=torch.channels_last)
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index])
    opt = torch.optim.AdamW(model.parameters(), lr=Tr["lr"] * world ** 0.5, weight_decay=Tr["weight_decay"])
    steps = max(1, Tr["epochs"] * len(dl_tr))
    warm = max(1, Tr["warmup_epochs"] * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=Tr["amp"] and dev.type == "cuda")
    crit = ASL(**Tr["asl"])
    best, bad, log = -1.0, 0, []
    for ep in range(Tr["epochs"]):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y, _ in dl_tr:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=Tr["amp"] and dev.type == "cuda"):
                logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); n += len(x)
        if ddp:
            dist.barrier()
        if rank == 0:
            net = model.module if ddp else model
            L = predict(net, dl_va, dev, Tr["amp"])
            auc = macro_auroc(Yva, 1 / (1 + np.exp(-L)))
            log.append({"epoch": ep + 1, "loss": tot / max(1, n), "val_macro_auroc": auc, "sec": time.time() - t0})
            pd.DataFrame(log).to_csv(run / "train_log.csv", index=False)
            print(f"epoch {ep+1}/{Tr['epochs']} loss {tot/max(1,n):.4f} val macro-AUROC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if auc > best:
                best, bad = auc, 0
                torch.save({"state": net.state_dict(), "codes": codes, "experiment": a.experiment}, run / "best.pt")
            else:
                bad += 1
        stop = torch.tensor([int(rank == 0 and bad >= Tr["early_stop_patience"])], device=dev if ddp else "cpu")
        if ddp:
            dist.broadcast(stop, 0)
        if stop.item():
            if rank == 0:
                print("early stopping")
            break
    if ddp:
        dist.destroy_process_group()
    if rank == 0:
        print(f"best val macro-AUROC {best:.4f} -> {run/'best.pt'}")


if __name__ == "__main__":
    main()
