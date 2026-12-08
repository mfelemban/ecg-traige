"""E7 - Digitize-then-classify baseline (R3.5).

1. Trains the xresnet1d101 architecture of Strodthoff et al. (2021) on PTB-XL digital signals
   (100 Hz, 10 s; folds 1-8 train, fold 9 validation; fold 10 never used for training) for the
   codes shared with our 52-code model.
2. Applies it to
     (a) the ORIGINAL digital signals of the PTB-XL-derived test records   -> upper bound
     (b) the signals RECONSTRUCTED from the test images by Layers 1-2      -> digitize-then-classify
   and compares with (c) the image CNN on the same images.

Reconstructed signals: one file <image_id>.npy per image in paths.reconstructed_signals_dir,
array (12, T) in mV, lead order I, II, III, aVR, aVL, aVF, V1..V6, sampled at --recon-fs (500 Hz
by default) and spanning the 10-s page. For the standard 3x4 layout, put each lead's 2.5-s segment
at its true time position and NaN elsewhere (NaN is replaced by 0 after standardization); lead II
may contain the full 10-s rhythm strip. Export these from your Layer 2 code.

Usage:
  python e07_signal_baseline.py train
  python e07_signal_baseline.py evaluate --sets genecg_test ptbxl_f10_eik
"""
import argparse
import ast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import resample

from common import (codes_from_config, fmt, load_calibration, load_config, out_dir, p,
                    probs_from_logits, read_labels, read_logits, read_manifest, save_json)
from metrics import grouped_bootstrap, macro_auroc


# ------------------------------------------------------------------ xresnet1d101 (ResNet-D, 1-D)
def conv(ni, nf, ks=5, stride=1, act=True):
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), nn.BatchNorm1d(nf)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, ni, nh, stride=1, ks=5):
        super().__init__()
        nf = nh * self.expansion
        self.convs = nn.Sequential(conv(ni, nh, 1), conv(nh, nh, ks, stride), conv(nh, nf, 1, act=False))
        nn.init.zeros_(self.convs[-1][1].weight)
        sc = []
        if stride != 1:
            sc.append(nn.AvgPool1d(2, ceil_mode=True))
        if ni != nf:
            sc.append(conv(ni, nf, 1, act=False))
        self.idconv = nn.Sequential(*sc)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idconv(x))


class XResNet1d(nn.Module):
    def __init__(self, layers=(3, 4, 23, 3), c_in=12, n_out=5, ks=5):
        super().__init__()
        self.stem = nn.Sequential(conv(c_in, 32, ks, 2), conv(32, 32, ks), conv(32, 64, ks),
                                  nn.MaxPool1d(3, 2, 1))
        blocks, ni = [], 64
        for i, (nh, n) in enumerate(zip([64, 128, 256, 512], layers)):
            for j in range(n):
                blocks.append(Bottleneck(ni, nh, stride=2 if (j == 0 and i > 0) else 1, ks=ks))
                ni = nh * 4
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.BatchNorm1d(2 * ni), nn.Dropout(0.5), nn.Linear(2 * ni, n_out))

    def forward(self, x):
        x = self.body(self.stem(x))
        x = torch.cat([x.mean(-1), x.amax(-1)], 1)
        return self.head(x)


def device_of(s):
    if s != "auto":
        return torch.device(s)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ data
def load_ptbxl(cfg, codes):
    import wfdb
    d = p(cfg, "ptbxl_dir")
    db = pd.read_csv(d / "ptbxl_database.csv", index_col="ecg_id")
    db["scp"] = db.scp_codes.apply(ast.literal_eval)
    shared = [c for c in codes if db.scp.apply(lambda s: c in s).any()]
    Y = np.array([[1.0 if c in s else 0.0 for c in shared] for s in db.scp], dtype=np.float32)
    return db, shared, Y, d, wfdb


def read_record(d, wfdb, rel):
    sig, _ = wfdb.rdsamp(str(d / rel))
    return sig.T.astype(np.float32)  # (12, 1000) at 100 Hz


def train(cfg, codes, args):
    S = cfg["signal_baseline"]
    db, shared, Y, d, wfdb = load_ptbxl(cfg, codes)
    print(f"{len(shared)} codes shared with PTB-XL: {shared}")
    tr = np.flatnonzero(db.strat_fold.values <= 8)
    va = np.flatnonzero(db.strat_fold.values == 9)
    if args.max_train:
        tr = tr[: args.max_train]
    X = np.stack([read_record(d, wfdb, r) for r in db.filename_lr.values[np.r_[tr, va]]])
    Xtr, Xva = X[: len(tr)], X[len(tr):]
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6
    dev = device_of(S["device"])
    net = XResNet1d(n_out=len(shared)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=S["lr"], weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best = -1
    ck = out_dir(cfg, "e07") / "xresnet1d101.pt"
    for ep in range(args.epochs or S["epochs"]):
        net.train()
        perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), S["batch_size"]):
            b = perm[i:i + S["batch_size"]]
            # random 2.5-s crop augmentation is NOT used: the model sees the full 10 s
            x = torch.from_numpy((Xtr[b] - mu) / sd).to(dev)
            y = torch.from_numpy(Y[tr][b]).to(dev)
            loss = lossf(net(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        L = infer(net, (Xva - mu) / sd, dev)
        auc = macro_auroc(Y[va], 1 / (1 + np.exp(-L)))
        print(f"epoch {ep+1}: val macro-AUROC {auc:.4f}")
        if auc > best:
            best = auc
            torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "codes": shared}, ck)
    print(f"best val macro-AUROC {best:.4f} -> {ck}")


@torch.no_grad()
def infer(net, X, dev, bs=256):
    net.eval()
    return np.concatenate([net(torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev)).cpu().numpy()
                           for i in range(0, len(X), bs)])


def load_recon(path, recon_fs, fs, seconds):
    a = np.load(path).astype(np.float32)
    if a.shape[0] != 12:
        a = a.T
    n = int(fs * seconds)
    out = np.zeros((12, n), np.float32)
    for k in range(12):
        x = a[k]
        valid = ~np.isnan(x)
        # resample with NaN gaps kept as gaps
        xr = resample(np.nan_to_num(x), n)
        vr = resample(valid.astype(float), n) > 0.5
        out[k] = np.where(vr, xr, np.nan)
    return out


def evaluate(cfg, codes, args):
    S = cfg["signal_baseline"]
    ck = torch.load(out_dir(cfg, "e07") / "xresnet1d101.pt", map_location="cpu", weights_only=False)
    shared, mu, sd = ck["codes"], ck["mu"], ck["sd"]
    dev = device_of(S["device"])
    net = XResNet1d(n_out=len(shared)).to(dev); net.load_state_dict(ck["state"])
    db, _, _, d, wfdb = load_ptbxl(cfg, codes)
    m = read_manifest(cfg)
    Yall = read_labels(cfg, codes)[shared]
    P = probs_from_logits(read_logits(p(cfg, "predictions_dir") / f"{cfg['final_model']}.csv", codes),
                          load_calibration(cfg, cfg["final_model"]))[shared]
    rdir = p(cfg, "reconstructed_signals_dir")
    out = {}
    for s in args.sets:
        g = m[(m.split == "test") & (m.set == s)]
        g = g[g.image_id.isin(Yall.index)]
        has_rec = g.image_id.apply(lambda i: (rdir / f"{i}.npy").exists())
        g = g[has_rec & g.record_id.astype(int).isin(db.index)]
        if g.empty:
            print(f"[skip] {s}: no reconstructed signals / PTB-XL ids"); continue
        Y = Yall.loc[g.image_id].values
        Xo = np.stack([read_record(d, wfdb, db.loc[int(r), "filename_lr"]) for r in g.record_id])
        Xr = np.stack([load_recon(rdir / f"{i}.npy", args.recon_fs, S["fs"], S["seconds"]) for i in g.image_id])
        Xr = np.nan_to_num((Xr - mu) / sd)  # missing samples -> 0 (= channel mean)
        res = {}
        for name, Sx in [("signal_original", 1 / (1 + np.exp(-infer(net, (Xo - mu) / sd, dev)))),
                         ("signal_reconstructed", 1 / (1 + np.exp(-infer(net, Xr, dev)))),
                         ("image_cnn", P.loc[g.image_id].values)]:
            auc = macro_auroc(Y, Sx)
            lo, hi, _ = grouped_bootstrap(lambda idx: macro_auroc(Y[idx], Sx[idx]), g.record_id.values,
                                          cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
            res[name] = {"macro_auroc": auc, "ci": [lo, hi]}
            print(f"{s:18s} {name:22s} macro-AUROC {fmt(auc)} ({fmt(lo)}-{fmt(hi)})")
        out[s] = {"n_images": len(g), "shared_codes": shared, **res}
    save_json(out, out_dir(cfg, "e07") / "signal_baseline.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "evaluate"])
    ap.add_argument("--config")
    ap.add_argument("--sets", nargs="*", default=["genecg_test", "ptbxl_f10_eik"])
    ap.add_argument("--recon-fs", type=float, default=500.0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    torch.manual_seed(0); np.random.seed(0)
    (train if a.mode == "train" else evaluate)(cfg, codes, a)


if __name__ == "__main__":
    main()
