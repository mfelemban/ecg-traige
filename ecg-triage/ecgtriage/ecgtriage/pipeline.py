"""End-to-end pipeline.

Batch mode (evaluation): runs Layers 1-3 on all test and dev images (CPU, parallel), combines them with
the calibrated CNN probabilities of the final model, and writes in work/eval/:
  pipeline_output.csv       image_id, predicted_tier, mask_C, inconclusive, fused score per code
  rule_scores.csv           Layer-3 rule score per code
  layer2_measurements.csv   hr, pr, qrs, qt, qtc, axis, p_present, st_elev, st_dep, mean_lead_quality
  reconstructed/<image_id>.npy   digitized 12-lead signals (for the digitize-then-classify baseline)
  calibration_<model>.json  temperature fitted on the validation split
    python -m ecgtriage.pipeline batch --config my.yaml [--model convnext_4src_aug] [--workers 32]

Single image (demo / latency):
    python -m ecgtriage.pipeline predict --config my.yaml ecg.pdf [--mc 20] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .layer1 import preprocess as L1
from .layer2.digitize import digitize
from .layer2.measure import flat, measure
from .layer3.rules import evaluate
from .layer4.fusion_triage import Narrator, describe, fuse, tier_map, triage


def layers123(path, codes, recon_dir=None, image_id=None, bias=None):
    t0 = time.perf_counter()
    r1 = L1.run(path)
    t1 = time.perf_counter()
    out = {"mask_C": r1.get("C", 0.0), "layer1_ok": r1.get("ok", False), "t_layer1": t1 - t0}
    if not r1.get("ok"):
        return {**out, "ok": False, "rules": {}, "suppressed": [], "meas": {}, "t_layer2": 0, "t_layer3": 0}
    d = digitize(r1["mask"], r1["page"])
    if not d.get("ok"):
        return {**out, "ok": False, "rules": {}, "suppressed": [], "meas": {}, "t_layer2": time.perf_counter() - t1, "t_layer3": 0}
    M = measure(d["signal"], bias)
    t2 = time.perf_counter()
    R = evaluate(M, codes)
    t3 = time.perf_counter()
    if recon_dir is not None and image_id is not None:
        np.save(Path(recon_dir) / f"{image_id}.npy", d["signal"].astype(np.float16))
    return {**out, "ok": True, "rules": R["scores"], "suppressed": sorted(R["suppressed"]), "fired": R["fired"],
            "meas": flat(M), "global": M["global"], "calibration": d["calibration"],
            "t_layer2": t2 - t1, "t_layer3": t3 - t2}


def _job(args):
    image_id, path, codes, recon, bias = args
    try:
        return image_id, layers123(path, codes, recon, image_id, bias)
    except Exception as e:  # noqa: BLE001
        return image_id, {"ok": False, "error": repr(e)[:200], "rules": {}, "suppressed": [], "meas": {}, "mask_C": 0.0}


def load_bias(cfg):
    f = cfg.path("work", "index") / "measurement_bias.json"
    return json.loads(f.read_text()) if f.exists() else None


def fit_temperature(L, Y):
    from scipy.optimize import minimize_scalar
    m = ~np.isnan(Y)

    def nll(lt):
        p = 1 / (1 + np.exp(-L / np.exp(lt)))
        p = np.clip(p[m], 1e-7, 1 - 1e-7)
        y = Y[m]
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def batch(cfg, model, workers):
    ev = cfg.path("work", "eval")
    codes = (cfg.path("work", "index") / "codes.txt").read_text().split()
    man = pd.read_csv(ev / "manifest.csv", dtype=str).fillna("")
    lab = pd.read_csv(ev / "labels.csv", dtype={"image_id": str}).set_index("image_id")[codes]
    logits = pd.read_csv(ev / "predictions" / f"{model}.csv", dtype={"image_id": str}).set_index("image_id")[codes]
    val = [i for i in man[man.split == "val"].image_id if i in logits.index]
    T = fit_temperature(logits.loc[val].values, lab.loc[val].values)
    C.dump_json({"model": model, "fitted_on": "val", "temperature": T, "n_val_images": len(val)}, ev / f"calibration_{model}.json")
    print(f"temperature {T:.3f} (fitted on {len(val)} validation images)")
    P = 1 / (1 + np.exp(-logits / T))
    todo = man[man.split.isin(["test", "dev"])].drop_duplicates("image_id")
    recon = C.ensure(ev / "reconstructed")
    bias = load_bias(cfg)
    jobs = [(r.image_id, r.image_path, codes, str(recon), bias) for r in todo.itertuples()]
    tmap, thr = tier_map(), cfg["thresholds"]
    res = {}
    with ProcessPoolExecutor(workers) as ex:
        for n, (iid, r) in enumerate(ex.map(_job, jobs, chunksize=16)):
            res[iid] = r
            if n % 1000 == 0:
                print(f"  layers 1-3: {n}/{len(jobs)}", flush=True)
    rows, rrows, mrows = [], [], []
    for iid, r in res.items():
        c = P.loc[iid].to_dict() if iid in P.index else {k: 0.0 for k in codes}
        f = fuse(c, r["rules"], set(r["suppressed"]), cfg)
        tier, _ = triage(f, thr["safety"], tmap)
        inconcl = (r.get("mask_C", 0) < 0.5) or not r.get("ok", False)
        rows.append({"image_id": iid, "predicted_tier": tier, "mask_C": r.get("mask_C", 0.0),
                     "inconclusive": int(inconcl), "layers123_ok": int(r.get("ok", False)), **f})
        rrows.append({"image_id": iid, **{k: r["rules"].get(k, 0.0) for k in codes}})
        mrows.append({"image_id": iid, **r.get("meas", {})})
    pd.DataFrame(rows).to_csv(ev / "pipeline_output.csv", index=False)
    pd.DataFrame(rrows).to_csv(ev / "rule_scores.csv", index=False)
    pd.DataFrame(mrows).to_csv(ev / "layer2_measurements.csv", index=False)
    ok = np.mean([r.get("ok", False) for r in res.values()])
    print(f"wrote pipeline_output.csv, rule_scores.csv, layer2_measurements.csv for {len(rows)} images "
          f"(layers 1-3 succeeded on {ok:.1%})")


def predict_one(cfg, path, mc=0, model_name="final"):
    import torch
    from PIL import Image
    from .layer4.data import ECGImages
    from .layer4.infer import load_model, mc_dropout
    t = {}
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, codes = load_model(cfg, model_name, dev)
    t["load_model"] = time.perf_counter() - t0
    r = layers123(path, codes, bias=load_bias(cfg))
    t.update(layer1=r.get("t_layer1", 0), layer2=r.get("t_layer2", 0), layer3=r.get("t_layer3", 0))
    page = L1.load_image(path) if str(path).lower().endswith(".pdf") else None
    t1 = time.perf_counter()
    tmp = None
    if page is not None:
        tmp = Path("/tmp/_ecg_page.png"); Image.fromarray(page).save(tmp)
    ds = ECGImages(pd.DataFrame({"image_path": [str(tmp or path)]}), np.zeros((1, len(codes))), cfg["model"]["img_h"], cfg["model"]["img_w"])
    x = ds[0][0][None].to(dev)
    cal = cfg.path("work", "eval") / "calibration_convnext_4src_aug.json"
    T = json.loads(cal.read_text())["temperature"] if cal.exists() else 1.0
    with torch.no_grad():
        logit = model(x)[0].float().cpu().numpy()
    t["cnn_single"] = time.perf_counter() - t1
    p = 1 / (1 + np.exp(-logit / T))
    unc = None
    if mc:
        t2 = time.perf_counter()
        _, sd = mc_dropout(model, x, mc)
        unc = dict(zip(codes, sd[0].cpu().numpy().round(3).tolist()))
        t["cnn_mc"] = time.perf_counter() - t2
    t3 = time.perf_counter()
    f = fuse(dict(zip(codes, p)), r["rules"], set(r["suppressed"]), cfg)
    tier, _ = triage(f, cfg["thresholds"]["safety"], tier_map())
    report = [k for k, v in sorted(f.items(), key=lambda kv: -kv[1]) if v >= cfg["thresholds"]["report"]]
    quality_flag = r.get("mask_C", 0) < 0.5 or not r.get("ok")
    t["fusion_triage"] = time.perf_counter() - t3
    t4 = time.perf_counter()
    text, mode = Narrator(cfg, codes)(tier, report, r.get("global", {}), quality_flag, describe(codes, cfg))
    t["narrative"] = time.perf_counter() - t4
    return {"triage": tier, "inconclusive": bool(quality_flag), "conditions": {k: round(f[k], 3) for k in report},
            "safety_list": [k for k, v in f.items() if v >= cfg["thresholds"]["safety"]], "narrative": text,
            "narrative_mode": mode, "uncertainty": unc, "measurements": r.get("meas", {}), "timing_s": t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["batch", "predict"])
    ap.add_argument("image", nargs="?")
    ap.add_argument("--config")
    ap.add_argument("--model", default="convnext_4src_aug")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mc", type=int, default=0)
    ap.add_argument("--json")
    ap.add_argument("-o", "--override", nargs="*", default=[])
    a = ap.parse_args()
    cfg = C.load(a.config, a.override)
    if a.mode == "batch":
        batch(cfg, a.model, a.workers)
    else:
        out = predict_one(cfg, a.image, a.mc)
        s = json.dumps(out, indent=2, default=float)
        print(s)
        if a.json:
            Path(a.json).write_text(s)


if __name__ == "__main__":
    main()
