# ecgtriage: re-implementation for the major revision

This is a clean re-implementation of the four-layer image-based ECG triage pipeline. It also contains every
experiment the reviewers asked for. Everything runs from the public datasets on a Linux GPU server. The scripts
produce the numbers for the revised manuscript, and the analyses run through the evaluation suite in `../code`.

> **Important for the manuscript.** This code base re-implements the system; it does not reproduce the submitted
> one. Every number in the revised paper must come from these runs, and the paper must say the pipeline was
> re-implemented and re-evaluated on new, scripted splits (see "Data design" below).

## What is in the box

| Manuscript part | Module | Notes |
|---|---|---|
| 3.1–3.3 Datasets, labels, splits | `ecgtriage/data/` (`sources.py`, `labelmap.py`, `index.py`) | PTB-XL, GenECG, CODE-15%, CinC 2020 (CPSC, CPSC-Extra, INCART, Georgia; **PTB/PTB-XL excluded**), Chapman–Shaoxing; SCP harmonisation with label masks; patient-level splits |
| 3.4 Development vs evaluation data | `data/index.py`, `layer2/dev_calibration.py` | development = PTB-XL fold 9; test = fold 10 + external sets |
| Rendering | `render/inhouse.py`, `render/eik.py`, `render/make_images.py` | in-house renderer (random styles R, fixed style F); ECG-Image-Kit only for the cross-renderer test |
| 3.6 Layer 1 | `layer1/preprocess.py` | gamma (Eq. 1), FFT grid suppression, morphological line suppression, CLAHE blend (Eq. 2), regional Otsu/Sauvola (Eq. 3), confidence C (Eq. 4) |
| 3.7 Layer 2 | `layer2/digitize.py`, `layer2/measure.py` | grid/pulse calibration, row detection, trace tracking; spatial-velocity QRS, PR-segment baseline, tangent QT, Bazett, rhythm features, 8-factor lead confidence |
| 3.8 Layer 3 | `layer3/rules.py` | ~45 deterministic rules with morphology gates and a two-pass suppression matrix |
| 3.9 Layer 4 | `layer4/train.py`, `infer.py`, `fusion_triage.py`, `pipeline.py` | ConvNeXt-T + masked ASL, DDP; MC dropout; fusion (Table 7); triage (Table 8); template / LLM narrative with guard |
| Experiments | `configs/experiments/*.yaml` | `final`, `genecg_only`, `four_src_noaug` (controlled ablation) |
| Evaluation | `eval/run_suite.py`, `eval/latency.py` + `../code/e01–e14` | writes the suite config and runs it |

## Data design (answers to the reviewers' "where do these sets come from")

All sets are built by `ecgtriage.data.index` from fixed rules with seed 2026, so the paper can describe them exactly:

- **Training**: PTB-XL folds 1–8. These are rendered as GenECG A and B images and by the in-house renderer. Training also uses
  CODE-15% patients (hash-assigned 90%), and the CinC 2020 CPSC/CPSC-Extra/INCART/Georgia subsets.
- **Validation / development**: PTB-XL fold 9 and 5% of the CODE-15% and CinC patients. This data is used for early stopping,
  temperature scaling, and the Layer-2 interval-bias calibration. The **development set** (`dev100`) is GenECG A and B images of 100 random fold-9 records.
  It is used to design the rules and preprocessing parameters (replacing the former "61 development images" and "1220-image set").
- **Clinical benchmark** (`benchmark35`): 20 critical and 15 benign records from **PTB-XL fold 10**, restricted to
  `validated_by_human` records. Critical cases are chosen round-robin over the critical codes; benign cases are NORM-only.
  Reference labels are the PTB-XL cardiologist annotations. The benchmark is never used for development.
- **Test sets** (never used for any decision):
  - `genecg_test`: GenECG A and B images of all fold-10 records.
  - `ptbxl_f10_inhouse`: fold 10, in-house renderer, unseen styles.
  - `ptbxl_f10_eik`: fold 10, **ECG-Image-Kit**, a renderer never seen in training.
  - `code15_test`: held-out patients.
  - `chapman`: external.

## Requirements

- Linux and at least one NVIDIA GPU (24 GB or more recommended; 4 GPUs bring a training run down to a few hours).
- ~250 GB of disk for raw data, the signal cache and rendered images (GenECG is the largest download).
- Conda: `conda env create -f environment.yml && conda activate ecgtriage`.
- ECG-Image-Kit needs its own environment because it requires TensorFlow:
  `conda create -n eik python=3.10 && conda run -n eik pip install -r $ROOT/raw/ecg-image-kit/codes/ecg-image-generator/requirements.txt`,
  then set `render.eik.python` in your config to that interpreter (for example `~/miniconda3/envs/eik/bin/python`).
- Optional, for the narrative LLM and its latency: [Ollama](https://ollama.com) with `ollama pull llama3.1:8b`, and `narrative.llm: true`.

## Run

```bash
cd Revision_R1/ecgtriage
bash tests/test_end_to_end.sh /tmp/ecgt          # 10-min smoke test on fake data (CPU), recommended first
export ECGTRIAGE_ROOT=/scratch/$USER/ecgtriage   # big disk
cp configs/default.yaml my.yaml                  # edit sizes / workers if needed, then: export CFG=my.yaml
bash scripts/run_all.sh                          # or:  sbatch scripts/slurm/run_all.sbatch
```

The stages are `download index render devcal train infer pipeline suite signal latency`. You can run any subset, e.g.
`bash scripts/run_all.sh train infer`, and finished work is skipped. Rough timings on 4×A100 with 32 CPU cores:

| Stage | Time |
|---|---|
| Download | several hours (bandwidth-bound) |
| Index | about 1 h |
| Render | about 2–4 h (ECG-Image-Kit is the slowest part) |
| Training | about 2–4 h per experiment |
| Pipeline | about 1–2 h |
| Suite and signal baseline | about 1–2 h |

## Outputs, mapped to the manuscript

`$ECGTRIAGE_ROOT/work/eval/results/REPORT.md` lists every number. The detailed files are:

| Table | Source |
|---|---|
| Table 3 (splits) | `work/index/split_counts_records.csv`, `results/e01/` |
| Table 12 (measurement accuracy) | `results/e08/` |
| Table 14 (held-out sets, K, micro/macro, CIs) | `results/e03/convnext_4src_aug_report_summary.json` |
| Table 15/16 (ablation) | `results/e03/convnext_genecg_aug_*`, `results/e03/convnext_4src_noaug_*` |
| Table 17 (signal baseline) | `results/e07/` |
| Table 18 (components) | `pipeline_output.csv` vs logits vs `rule_scores.csv` |
| Table 19 (triage) | `results/e04/` |
| Tables 20–21 (benchmark) | `results/e05/`, `results/e03/*S7*` (benchmark35 rows) |
| Table 22 (latency) | `results/e12/` |
| Tables S6–S8 | `results/e14/`, `results/e03/*S7_perclass*`, `calibration_*.json` |

## Things to check on the first real run

1. **GenECG folder names**: `make_images` reports how many A/B images it found. It expects files named
   `<ecg_id>_hr_1R.png` under folders whose names contain `Dataset_A`/`Dataset_B` (or `without`/`with_imperfections`).
2. **PTB-XL+ columns**: `run_suite` prints the columns it detected. Check them against `features/feature_description.csv`.
3. **Label vocabularies**: Chapman beat tokens and the CinC SNOMED mapping are in `data/labelmap.py`.
   Unknown tokens are ignored, so extend the dictionaries if `Diagnostics.xlsx` contains tokens you want mapped.
4. **E1 must report no leakage** before any result is interpreted.
5. **Known limits of the re-implementation**, which the paper should state:
   - Pacing spikes, 2AVB and VT/VF have no rules.
   - Image-derived intervals carry a resolution bias. It is estimated on fold 9 and subtracted before the rules are applied.
   - All test images are rendered from digital signals. ECG-Image-Database (real photographs and scans) can be added as an extra test set.
