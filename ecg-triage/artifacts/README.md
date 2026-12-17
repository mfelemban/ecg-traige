# Artifacts: trained weights, split files and model outputs

Everything needed to check the results in the paper without retraining. Used by `../ecg-triage/reproduce.sh`
(pass this folder as `BUNDLE`).

## 1. Rebuild the weights (once)

GitHub limits file size, so each weight file is stored as 20 MB parts. Rebuild and verify them with

```bash
bash artifacts/weights/join_weights.sh
```

This writes the files below and checks them against `CHECKSUMS.sha256`.

| File | Model |
|---|---|
| `weights/runs/final_nogenecg/best.pt` | Final model: ConvNeXt-T, PTB-XL + CODE-15% + CinC 2020, renderer augmentation (`convnext_3src_aug`) |
| `weights/runs/ptbxl_only/best.pt` | Ablation: PTB-XL only (`convnext_ptbxl_aug`) |
| `weights/runs/three_src_noaug/best.pt` | Ablation: three sources, no renderer augmentation (`convnext_3src_noaug`) |
| `weights/xresnet1d101.pt` | Signal-domain baseline for the digitize-then-classify comparison |

`weights/runs/*/config_used.yaml` and `train_log.csv` are the exact training configuration and per-epoch log of each model.

## 2. Reproduce the tables

```bash
cp ecg-triage/ecgtriage/configs/release.yaml my.yaml          # set `root` to an empty folder
bash ecg-triage/reproduce.sh my.yaml artifacts tables          # all tables from the released outputs (CPU, minutes)
bash ecg-triage/reproduce.sh my.yaml artifacts weights         # rebuild test images, run the released weights (1 GPU)
python ecg-triage/compare_results.py <root>/work/eval/results artifacts/eval/results_reported
```

A clean run of the `tables` level from this folder alone matched all 1341 compared values in
`eval/results_reported` (tolerance 0.002). The analyses that need the raw signals (signal baseline,
measurement accuracy, baseline window) run only at the `weights` level, after the public datasets are downloaded.

## Contents

| Path | Content |
|---|---|
| `splits/train.csv`, `val.csv` | image, record and patient IDs of the training and validation sets |
| `splits/test_*.csv` | the test sets: PTB-XL fold 10 rendered in-house and by ECG-Image-Kit (2163 records each), CODE-15% held-out patients (500), Chapman–Shaoxing (500), 35-case benchmark |
| `splits/dev_dev100.csv` | development records (PTB-XL fold 9) used to estimate the Layer-2 measurement bias |
| `splits/excluded_from_fold10_benchmark_records.csv` | the 35 benchmark records (70 images), removed from both fold-10 test sets because they were used to develop the rules |
| `splits/overlap_report.json` | split audit: no record or patient is shared between training/validation and any test set |
| `index/` | full record list with source, split and fold (`records.csv`), harmonized labels for the 56 codes (`labels_records.csv`, NaN = not annotated by the source), the 56 codes, benchmark and development lists, Layer-2 measurement bias, excluded records with the reason |
| `eval/manifest.csv`, `eval/labels.csv` | every evaluated image with its set and reference labels |
| `eval/predictions/*.csv` | CNN logits of the three models and of the random-head chance control, per image and code |
| `eval/pipeline_output.csv` | full pipeline output per test image: predicted triage tier, mask confidence, fused score per code |
| `eval/rule_scores.csv` | Layer-3 rule scores per image and code |
| `eval/layer2_measurements.csv` | Layer-2 measurements per image (HR, PR, QRS, QT, QTc, axis, P wave, ST) |
| `eval/results_reported/` | all results exactly as reported in the paper (JSON per analysis, `REPORT.md`, LaTeX table rows) |
| `CHECKSUMS.sha256` | SHA-256 of every file (weights listed as the rebuilt files) |

Image paths in `manifest.csv` are relative to the `root` of the configuration; the images themselves are
regenerated from fixed seeds by `reproduce.sh ... weights`.

## Data licences

The raw datasets are not redistributed. The label files here are derived from PTB-XL, CODE-15%, the PhysioNet/CinC
Challenge 2020 data and Chapman–Shaoxing, which are distributed under CC BY 4.0; please cite the original datasets.
