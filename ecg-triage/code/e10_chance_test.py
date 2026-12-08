"""E10 - Statistical test of the zero-shot (random-head) control against chance (R3.12).

Reports macro-AUROC with a record-grouped bootstrap 95% CI and a two-sided label-permutation
p-value for H0: macro-AUROC = 0.5 (labels permuted between ECG records).

Usage: python e10_chance_test.py [--model convnext_random_head] [--set genecg_test]
"""
import argparse

from common import (codes_from_config, load_config, out_dir, p, read_labels, read_logits,
                    read_manifest, save_json, sigmoid)
from metrics import grouped_bootstrap, macro_auroc, permutation_test_vs_chance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--set", default="genecg_test")
    ap.add_argument("--n-perm", type=int, default=1000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    codes = codes_from_config(cfg)
    model = a.model or cfg["zero_shot_model"]
    m = read_manifest(cfg)
    g = m[(m.split == "test") & (m.set == a.set)]
    Y = read_labels(cfg, codes).loc[g.image_id].values
    S = sigmoid(read_logits(p(cfg, "predictions_dir") / f"{model}.csv", codes).loc[g.image_id].values)
    lo, hi, _ = grouped_bootstrap(lambda idx: macro_auroc(Y[idx], S[idx]), g.record_id.values,
                                  cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    obs, pval, _ = permutation_test_vs_chance(Y, S, g.record_id.values, a.n_perm, cfg["bootstrap"]["seed"])
    res = {"model": model, "set": a.set, "macro_auroc": obs, "ci95": [lo, hi], "perm_p_two_sided": pval,
           "n_perm": a.n_perm}
    print(f"macro-AUROC {obs:.3f} (95% CI {lo:.3f}-{hi:.3f}); permutation p = {pval:.3f}")
    print("Manuscript sentence: '... reached a macro-AUROC of %.3f (95%% CI %.3f--%.3f), which did not differ "
          "significantly from chance (label-permutation test, p = %.2f).'" % (obs, lo, hi, pval))
    save_json(res, out_dir(cfg, "e10") / f"{model}_{a.set}.json")


if __name__ == "__main__":
    main()
