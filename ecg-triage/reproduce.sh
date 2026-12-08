#!/usr/bin/env bash
# Reproduce all tables of the paper.
#
#   bash reproduce.sh <CONFIG> <BUNDLE> <LEVEL>
#
#   CONFIG  copy of ecgtriage/configs/release.yaml with `root` set (data + outputs go there)
#   BUNDLE  unpacked Zenodo archive (weights/, index/, splits/, eval/)
#   LEVEL   tables   - recompute every table from the released model outputs (no GPU, no data download; minutes)
#           weights  - download the public datasets, rebuild the index and test images from fixed seeds, run
#                      inference and the full pipeline with the RELEASED weights, then all tables (1 GPU; hours)
#           full     - as `weights`, but retrain the three CNNs and the signal baseline first (1 GPU; days)
#
# Outputs: <root>/work/eval/results/REPORT.md and the LaTeX table rows written by code/make_tables.py.
# Compare with <BUNDLE>/eval/results_reported/ (the results reported in the paper): python compare_results.py
set -euo pipefail
CFG=$(realpath "$1"); BUNDLE=$(realpath "$2"); LEVEL=${3:-tables}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
ROOT=$($PY -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['root'])" "$CFG")
W=$ROOT/work
cd "$HERE/ecgtriage"
mkdir -p "$W/index" "$W/eval/predictions" "$W/runs"

restore_index() {   # released index and splits (identical to what data.index produces from the raw data and seed 2026)
  cp "$BUNDLE"/index/* "$W/index/"
}

case "$LEVEL" in
tables)
  restore_index
  cp "$BUNDLE"/eval/{labels.csv,pipeline_output.csv,rule_scores.csv,layer2_measurements.csv} "$W/eval/"
  cp "$BUNDLE"/eval/predictions/*.csv "$W/eval/predictions/"
  cp "$BUNDLE"/eval/manifest.csv "$W/eval/"
  mkdir -p "$W/eval/results/e07" "$W/eval/results/e12"
  cp "$BUNDLE"/weights/xresnet1d101.pt "$W/eval/results/e07/"
  cp "$BUNDLE"/eval/results_reported/e12/*.json "$W/eval/results/e12/"       # latency is hardware-specific; not recomputed here
  # E07 (evaluate) and E08/E09 need the raw PTB-XL / PTB-XL+ files and reconstructed signals; they are skipped
  # with a message if those are absent.
  $PY -m ecgtriage.eval.run_suite --config "$CFG"
  ;;
weights|full)
  bash scripts/00_download.sh "$ROOT" ptbxl ptbxl_plus code15 cinc2020 chapman eik
  $PY -m ecgtriage.data.index --config "$CFG"
  for f in codes.txt benchmark.csv development.csv; do      # the rebuilt index must match the released one
    cmp "$W/index/$f" "$BUNDLE/index/$f" || { echo "!! $f differs from the released split"; exit 1; }
  done
  $PY -m ecgtriage.render.make_images --config "$CFG"
  $PY -m ecgtriage.layer2.dev_calibration --config "$CFG"
  if [ "$LEVEL" = full ]; then
    for e in final_nogenecg ptbxl_only three_src_noaug; do $PY -m ecgtriage.layer4.train --config "$CFG" --experiment $e; done
    (cd "$HERE/code" && $PY e07_signal_baseline.py train --config config/config_ecgtriage.yaml) || true
  else
    cp -r "$BUNDLE"/weights/runs/* "$W/runs/"
    mkdir -p "$W/eval/results/e07"; cp "$BUNDLE"/weights/xresnet1d101.pt "$W/eval/results/e07/"
  fi
  for e in final_nogenecg ptbxl_only three_src_noaug; do $PY -m ecgtriage.layer4.infer --config "$CFG" --experiment $e; done
  $PY -m ecgtriage.layer4.infer --config "$CFG" --random-head
  $PY -m ecgtriage.pipeline batch --config "$CFG" --model convnext_3src_aug
  $PY -m ecgtriage.eval.latency --config "$CFG" --set ptbxl_f10_inhouse
  $PY -m ecgtriage.eval.run_suite --config "$CFG"
  ;;
*) echo "LEVEL must be tables, weights or full"; exit 2;;
esac
echo "done: $W/eval/results/REPORT.md"
