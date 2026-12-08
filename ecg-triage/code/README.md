# Revision experiments (MDPI *Data*, major revision R1)

These scripts produce every new number that the revised manuscript needs. Each value
is marked in `main.tex` as a blue **[TBD: …]** placeholder. They run on your own computer
and read your existing pipeline outputs. Your pipeline code is not modified.

| Script | Plan item | Manuscript target | Needs |
|---|---|---|---|
| `e01_split_audit.py` | E1 split/overlap audit | Table 3, Section 3.3, File S1 | manifest |
| `e02_calibration.py` | E2 temperature (+ per-class thresholds) on **validation only** | Tables 4, 5, S8 | manifest, labels, logits |
| `e03_evaluate.py` | E3/E11 evaluation, K evaluable codes, micro+macro, grouped bootstrap | Table 14, Table S7 | logits |
| `e04_triage.py` | E4 triage confusion matrix, under-/over-triage | Table 19 | logits or full-pipeline output |
| `e05_benchmark.py` | E3/E5 benchmark recomputed on 33 evaluable cases | Table 20, Section 4.6 | logits or fused scores |
| `e06_train_ablation.py` | E6 controlled ablation (ConvNeXt-T) | Table 16 | GPU, images |
| `e07_signal_baseline.py` | E7 digitize-then-classify baseline (xresnet1d101) | Table 17 | GPU, PTB-XL, reconstructed signals |
| `e08_measurement_accuracy.py` | E8 Layer-2 vs PTB-XL+ | Table 12 | Layer-2 CSV, PTB-XL+ |
| `e09_baseline_window.py` | E9 isoelectric window 280–240 ms vs PR segment | Section 3.7, response to R2.3g/R3.9 | PTB-XL |
| `e10_chance_test.py` | E10 CI + permutation test of zero-shot model | Section 4.4 | zero-shot logits |
| `e11_genecg_fold10_manifest.py` | E11 larger in-domain test set | Table 14 extra row | GenECG, PTB-XL |
| `e12_latency.py` | E12 latency per component, template vs LLM | Table 22 | `pipeline_adapter.py` |
| `e14_sensitivity.py` | E14 sensitivity of heuristic weights | Table S6 | rule scores (+ adapter) |
| `make_tables.py` | collects everything into `results/REPORT.md` | all | – |

## 1. Install (macOS, once)

```bash
cd "Revision_R1/code"
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
On Apple Silicon, PyTorch uses the GPU (`mps`) automatically. For E6 and E7, a CUDA machine is
much faster. Copy the `code` folder there and set `device: cuda` in the config.

## 2. Smoke test with synthetic data (2 minutes, no real data needed)

```bash
bash run_all.sh --demo
open demo/results/REPORT.md
```
The demo numbers are meaningless. The test only checks that everything runs.

## 3. Prepare your files (once)

Put them under `Revision_R1/data/`, or change the paths in `config/config.yaml`.

**`manifest.csv`**: one row per image, for all splits.

| column | meaning |
|---|---|
| `image_id` | unique id of the image file |
| `record_id` | id of the underlying ECG recording (PTB-XL `ecg_id`, CODE exam id, …) |
| `patient_id` | patient id (use `record_id` if the source has none) |
| `source` | `genecg`, `code15`, `ptbxl`, `cinc`, `chapman`, … |
| `split` | `train`, `val`, `test`, or `dev` (61 development images, 35-case benchmark) |
| `set` | for test rows: `genecg_test`, `code15_test`, `ptbxl_f10_eik`, `ptbxl_f10_inhouse`, `chapman`; for the benchmark: `benchmark35` |
| `variant` | `A` / `B` for GenECG, else empty |
| `image_path` | absolute path to the image (needed only for E6) |

**`labels.csv`**: `image_id`, plus one column per SCP code (the 52 codes listed in `config.yaml`).
Use `1` for present, `0` for absent, and leave the cell **empty** if the source does not annotate that code.

**`predictions/<model>.csv`**: `image_id`, plus one column per code holding the **raw logit**
(before sigmoid and temperature) of the final model, for every val, test and dev image.
Export it with your inference code. If you only have probabilities `p`, convert them with `logit = log(p/(1-p))`.
Also export the zero-shot model (random head) as `predictions/convnext_random_head.csv`.

**Optional:**
- `pipeline_output.csv`: `image_id`, `predicted_tier`, plus fused scores per code, from the **complete**
  pipeline (rules + fusion). With it, E4/E5 evaluate the full pipeline instead of the CNN alone.
- `rule_scores.csv`: Layer-3 rule score per code and image (for E14).
- `layer2_measurements.csv`: `image_id, hr, pr, qrs, qt, qtc, axis, p_present, st_elev, st_dep` (for E8).
- `reconstructed/<image_id>.npy`: Layer-2 signals, array (12, T) in mV (for E7).
- PTB-XL (`ptb-xl/`) and PTB-XL+ (`ptbxl_plus/`) from PhysioNet (for E7–E9, E11).

Then edit `config/config.yaml`. Set the exact 52 codes, the `ptbxl_plus_columns` (look them up in
`ptbxl_plus/features/feature_description.csv`), `benchmark_exclude` (the two non-evaluable cases),
and the `ablation` settings so they equal your final model.

## 4. Run

```bash
bash run_all.sh             # E1-E5, E8-E10, E14  (minutes, CPU)
bash run_all.sh --train     # + E6 ablation and E7 signal baseline (hours, GPU)
python e11_genecg_fold10_manifest.py --pattern-a "A/{ecg_id:05d}.png" --pattern-b "B/{ecg_id:05d}.png"
python e12_latency.py --images some.pdf other.png        # after filling pipeline_adapter.py
```
Everything is written to `Revision_R1/results/`. `results/REPORT.md` lists the value for each placeholder.
LaTeX row snippets are in `results/e0*/…_rows.tex`, and Table S7 is `results/tables/S7_perclass.tex`
(Supplementary S1 picks it up automatically).

E1 exits with an error if any record or patient of a test set also appears in train/val. In that case, fix the
splits before going further. It also writes `results/e01/manifest_clean.csv`, which drops the three shared
PTB-XL records (16260, 16261, 16264) from the fold-10 sets, and all later steps use it.

## 5. Fill the manuscript and build the PDFs

1. Replace each `\TBD{…}` in `../main.tex` with the value from `REPORT.md`, or with the requested fact.
2. `bash ../build_paper.sh` builds `main.pdf` (changes in blue), `main_clean.pdf` and
   `supplementary_S1.pdf`, and lists any placeholders that remain.
3. Update the `[TBD: …]` items in `../Response_to_Reviewers.docx`.

## Notes on the definitions (match Section 3.10 of the paper)
- **Evaluable code**: at least one positive and one negative annotated case in the set. Codes that are not
  annotated (empty cells) never count as negatives.
- **Bootstrap**: resamples ECG **records**, so the GenECG A and B images of one record stay together.
  Codes without positives are dropped inside every replicate.
- **Precision** of a code with no predicted positive is 0.
- **Triage reference tier**: the highest tier among the positive reference codes (`config/triage_map.csv`).
  In CNN-only mode, the predicted tier uses only the codes the test set annotates (`--all-codes` overrides this).
