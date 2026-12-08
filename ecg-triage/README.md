# ECG image triage pipeline — code, weights and splits

Code for *An Image-Based Deep Learning Pipeline for Prehospital ECG Triage: A Multi-Source, Renderer-Diverse Approach
Evaluated on Rendered and Synthetically Degraded Images* ([[journal, year, DOI]]).

Trained weights, split files and the model outputs behind every table: Zenodo [[DOI]] (the "bundle").

## Contents

```
ecgtriage/            pipeline package
  ecgtriage/          data index, renderer, Layer 1 (preprocessing), Layer 2 (digitization, measurement),
                      Layer 3 (rules), Layer 4 (CNN training/inference, fusion, triage, narrative), evaluation bridge
  configs/            default.yaml, release.yaml (configuration of all reported results), experiments/, triage_map.csv
  scripts/            00_download.sh (public datasets)
  tests/              synthetic end-to-end test (no data needed)
  environment.yml     conda environment; requirements-lock.txt has the exact versions used
code/                 evaluation suite: e01–e15 (one script per analysis) and make_tables.py
reproduce.sh          one command for all tables (three levels, below)
compare_results.py    compares a reproduction with the reported results
```

Bundle (Zenodo):

```
weights/runs/final_nogenecg/best.pt    final model (ConvNeXt-T, PTB-XL + CODE-15% + CinC 2020, renderer augmentation)
weights/runs/ptbxl_only/best.pt        ablation: PTB-XL only
weights/runs/three_src_noaug/best.pt   ablation: no renderer augmentation
weights/xresnet1d101.pt                signal-domain baseline (digitize-then-classify)
index/                                 record list, harmonized labels, 56 codes, 35-case benchmark, development set
splits/                                record and patient IDs of every split; overlap_report.json (split audit)
eval/                                  manifest, labels, CNN predictions (logits), pipeline output, rule scores,
                                       Layer-2 measurements, results_reported/ (all results as in the paper)
CHECKSUMS.sha256
```

## Environment

```bash
conda env create -f ecgtriage/environment.yml && conda activate ecgtriage
pip install -r ecgtriage/requirements-lock.txt     # exact versions used for the paper (optional)
```

Results in the paper: Python 3.11, PyTorch 2.15 (CUDA 13.2), one NVIDIA RTX 5090, Ubuntu (Linux 7.0).
The ECG-Image-Kit renderer (cross-renderer test set only) needs its own environment; see
https://github.com/alphanumericslab/ecg-image-kit and set `render.eik.python` in the config.

## Reproducing the tables

```bash
cp ecgtriage/configs/release.yaml my.yaml        # set `root` (data and outputs)
bash reproduce.sh my.yaml /path/to/bundle tables     # or: weights | full
python compare_results.py <root>/work/eval/results /path/to/bundle/eval/results_reported
```

| Level | What runs | Needs | Time (RTX 5090) |
|---|---|---|---|
| `tables` | every metric, CI, triage matrix, ablation and table from the released model outputs | bundle only, CPU | [[~30 min]] |
| `weights` | download data → rebuild index and all test images from fixed seeds → Layers 1–3 → inference with the released weights → all tables | ~90 GB disk, 1 GPU | [[~N h]] |
| `full` | as `weights`, but retrains the three CNNs and the signal baseline | 1 GPU | [[~N h]] |

At the `tables` level the analyses that need the raw signals (signal baseline, measurement accuracy vs PTB-XL+,
baseline-window analysis) are skipped; they run at the `weights` level. Latency depends on hardware and is
re-measured only at the `weights` level.

GPU training and inference are not bit-for-bit deterministic; reproduced values may differ in the third decimal.

## Which script produces which result

| Paper | Script |
|---|---|
| Split counts (Table 3), split audit | `code/e01_split_audit.py` |
| Calibration (Table S8) | `code/e02_calibration.py` |
| Classification results (Table cnn5), per-code results (Table S7) | `code/e03_evaluate.py` |
| Triage confusion matrices, under-/over-triage | `code/e04_triage.py` |
| 35-case benchmark (dual operating points, per condition) | `code/e05_benchmark.py` |
| Controlled ablation | `code/e03_evaluate.py --model convnext_ptbxl_aug / convnext_3src_noaug` |
| Digitize-then-classify baseline | `code/e07_signal_baseline.py` |
| Measurement accuracy | `code/e08_measurement_accuracy.py` |
| Baseline-window analysis | `code/e09_baseline_window.py` |
| Chance control | `code/e10_chance_test.py` |
| Latency | `ecgtriage/ecgtriage/eval/latency.py` |
| Fusion sensitivity (Table S6) | `code/e14_sensitivity.py` |
| Component ablation | `code/e15_component_ablation.py` |
| All tables | `code/make_tables.py` → `REPORT.md` |

## Notes on the evaluation

- PTB-XL fold 10 is the test fold. The 35-case benchmark used to develop the rules was drawn from fold 10;
  its records are removed from both fold-10 test sets (`exclude_benchmark_records_from` in the suite config),
  which therefore contain 2163 records.
- Over-triage = share of non-critical ECGs (reference URGENT or ROUTINE) assigned a higher tier; under-triage =
  share of URGENT/CRITICAL ECGs assigned a lower tier.
- Global thresholds 0.30 (safety) and 0.60 (report) on temperature-calibrated scores; no per-class thresholds.

## Data

The public datasets are not redistributed; `scripts/00_download.sh` fetches them: PTB-XL 1.0.3 and PTB-XL+ 1.0.1
(PhysioNet), CODE-15% (Zenodo 4916206), PhysioNet/CinC Challenge 2020 1.0.2 (CPSC 2018, CPSC-Extra,
St. Petersburg INCART, Georgia; PTB and PTB-XL subsets excluded), Chapman–Shaoxing (figshare 4560497).
The bundle contains derived label files (SCP-ECG codes harmonized from these sources) under the sources'
CC BY 4.0 licences; please cite the original datasets.

## Licence and citation

Code: [[MIT / Apache-2.0]]. Weights and bundle: [[CC BY 4.0]]. Please cite the paper and the Zenodo record.
# ecg-traige
# ecg-traige
# ecg-traige
# ecg-traige
