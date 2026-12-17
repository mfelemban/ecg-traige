# Revision results report

## E2 calibration (Table 5, Table S8)
- temperature 0.345 fitted on 8452 validation images
- ECE 0.1728 -> 0.0508; Brier 0.0579 -> 0.0328

## E3 Table 14 (report threshold)
| set | N rec | K | macro-AUROC (CI) | AUPRC | macro P | macro R | micro P | micro R |
|---|---|---|---|---|---|---|---|---|
| ptbxl_f10_inhouse | 2163 | 56 | 0.922 (0.915-0.937) | 0.434 | 0.408 | 0.485 | 0.620 | 0.779 |
| ptbxl_f10_eik | 2163 | 56 | 0.869 (0.855-0.880) | 0.347 | 0.344 | 0.322 | 0.543 | 0.633 |
| code15_test | 500 | 6 | 0.973 (0.948-0.990) | 0.581 | 0.552 | 0.797 | 0.531 | 0.782 |
| chapman | 500 | 22 | 0.904 (0.888-0.926) | 0.536 | 0.446 | 0.570 | 0.491 | 0.676 |
| benchmark35 | 35 | 35 | 0.897 (0.866-0.945) | 0.584 | 0.341 | 0.453 | 0.648 | 0.699 |
| benchmark35 variant T | | 35 | 0.897 | | | | | |

## E4 triage (Table 19) - source: full pipeline
- ptbxl_f10_inhouse: matrix (rows ref C/U/R, cols pred C/U/R) [[532, 33, 37], [124, 106, 12], [421, 260, 638]]; critical sensitivity 0.884, under-triage 0.097, critical under-triage 0.116, over-triage 0.516
- ptbxl_f10_eik: matrix (rows ref C/U/R, cols pred C/U/R) [[526, 52, 24], [156, 81, 5], [440, 391, 488]]; critical sensitivity 0.874, under-triage 0.096, critical under-triage 0.126, over-triage 0.632
- code15_test: matrix (rows ref C/U/R, cols pred C/U/R) [[0, 0, 0], [12, 6, 0], [347, 100, 35]]; critical sensitivity ---, under-triage 0.000, critical under-triage ---, over-triage 0.918
- chapman: matrix (rows ref C/U/R, cols pred C/U/R) [[0, 0, 0], [70, 39, 0], [202, 114, 75]]; critical sensitivity ---, under-triage 0.000, critical under-triage ---, over-triage 0.772
- benchmark35: matrix (rows ref C/U/R, cols pred C/U/R) [[20, 0, 0], [0, 0, 0], [1, 2, 12]]; critical sensitivity 1.000, under-triage 0.000, critical under-triage 0.000, over-triage 0.200

## E4 triage (Table 19) - source: full pipeline
- benchmark35: matrix (rows ref C/U/R, cols pred C/U/R) [[20, 0, 0], [0, 0, 0], [1, 2, 12]]; critical sensitivity 1.000, under-triage 0.000, critical under-triage 0.000, over-triage 0.200

## E5 benchmark (Tables 20)
- safety: P 0.365, R 0.681, F1 0.475, TP 77, FP 134, FP/case 3.83, fully 1/35, partially 34/35
- report: P 0.492, R 0.566, F1 0.527, TP 64, FP 66, FP/case 1.89, fully 1/35, partially 33/35

## E8 measurement accuracy (Table 12)
```
{
 "all": {
  "n": 2163,
  "hr": {
   "n": 2050,
   "mae": 4.7911513895133515,
   "bias": -1.9304932120331513,
   "sd": 13.582222107519074,
   "within_10ms_or_5bpm": 0.8575609756097561
  },
  "pr": {
   "n": 1997,
   "mae": 43.20480721081623,
   "bias": -15.798698047070605,
   "sd": 50.637839848716666,
   "within_10ms_or_5bpm": 0.12919379068602904
  },
  "qrs": {
   "n": 2048,
   "mae": 23.1669921875,
   "bias": -4.8818359375,
   "sd": 33.18187484914518,
   "within_10ms_or_5bpm": 0.33837890625
  },
  "qt": {
   "n": 2039,
   "mae": 35.92972768585859,
   "bias": 17.007525518561813,
   "sd": 88.64152833899621,
   "within_10ms_or_5bpm": 0.3737126042177538
  },
  "qtc": {
   "n": 2039,
   "mae": 32.84367616068143,
   "bias": 9.647614043596459,
   "sd": 80.36891706743313,
   "within_10ms_or_5bpm": 0.3589995095635115
  },
  "axis": {
   "n": 1983,
   "mae": 19.881822364975577,
   "bias": -3.785346060342612,
   "sd": 38.08802099103463,
   "within_10ms_or_5bpm": 0.578416540595058
  },
  "p_present_accuracy": 0.14939172749391727,
  "st_elev_accuracy": 0.7614424410540915,
  "st_dep_accuracy": 0.5067036523347203
 }
}
```

## E9 baseline window
```
{
 "n_records": 500,
 "n_lead_beats": 58764,
 "baseline_abs_diff_mV_median": 0.02387339105778867,
 "baseline_abs_diff_mV_p90": 0.06783704183256171,
 "share_abs_diff_ge_0.05mV": 0.18698522905180043,
 "share_st_class_flipped": 0.17403512354502756,
 "share_st_class_flipped_hr_gt_100": 0.3345771144278607
}
```

## E7 signal baseline (Table 16)
```
{
 "ptbxl_f10_inhouse": {
  "n_images": 2055,
  "shared_codes": [
   "SR",
   "NORM",
   "ABQRS",
   "IMI",
   "ASMI",
   "LVH",
   "NDT",
   "LAFB",
   "AFIB",
   "ISC_",
   "PVC",
   "IRBBB",
   "STD_",
   "VCLVH",
   "STACH",
   "1AVB",
   "IVCD",
   "SARRH",
   "NST_",
   "ISCAL",
   "SBRAD",
   "QWAVE",
   "CRBBB",
   "CLBBB",
   "ILMI",
   "LOWT",
   "LAO/LAE",
   "NT_",
   "PAC",
   "AMI",
   "LPR",
   "PACE",
   "INVT",
   "ALMI",
   "ISCIN",
   "INJAS",
   "LMI",
   "LVOLT",
   "DIG",
   "ISCIL",
   "LPFB",
   "ISCAS",
   "SVARR",
   "INJAL",
   "ISCLA",
   "RVH",
   "LNGQT",
   "ANEUR",
   "RAO/RAE",
   "EL",
   "BIGU",
   "WPW",
   "3AVB",
   "2AVB",
   "AFLT",
   "STE_"
  ],
  "signal_original": {
   "macro_auroc": 0.9247079313668155,
   "ci": [
    0.915139120450605,
    0.9316815750190685
   ]
  },
  "signal_reconstructed": {
   "macro_auroc": 0.7291364740331605,
   "ci": [
    0.7146684904969228,
    0.7485504571473324
   ]
  },
  "image_cnn": {
   "macro_auroc": 0.9232105903766646,
   "ci": [
    0.9145973914026353,
    0.9363617116763915
   ]
  }
 },
 "ptbxl_f10_eik": {
  "n_images": 2070,
  "shared_codes": [
   "SR",
   "NORM",
   "ABQRS",
   "IMI",
   "ASMI",
   "LVH",
   "NDT",
   "LAFB",
   "AFIB",
   "ISC_",
   "PVC",
   "IRBBB",
   "STD_",
   "VCLVH",
   "STACH",
   "1AVB",
   "IVCD",
   "SARRH",
   "NST_",
   "ISCAL",
   "SBRAD",
   "QWAVE",
   "CRBBB",
   "CLBBB",
   "ILMI",
   "LOWT",
   "LAO/LAE",
   "NT_",
   "PAC",
   "AMI",
   "LPR",
   "PACE",
   "INVT",
   "ALMI",
   "ISCIN",
   "INJAS",
   "LMI",
   "LVOLT",
   "DIG",
   "ISCIL",
   "LPFB",
   "ISCAS",
   "SVARR",
   "INJAL",
   "ISCLA",
   "RVH",
   "LNGQT",
   "ANEUR",
   "RAO/RAE",
   "EL",
   "BIGU",
   "WPW",
   "3AVB",
   "2AVB",
   "AFLT",
   "STE_"
  ],
  "signal_original": {
   "macro_auroc": 0.9254462145328782,
   "ci": [
    0.9169925003802017,
    0.9326000225873491
   ]
  },
  "signal_reconstructed": {
   "macro_auroc": 0.5018618349810451,
   "ci": [
    0.48628290204946445,
    0.5207201207065594
   ]
  },
  "image_cnn": {
   "macro_auroc": 0.868946771055828,
   "ci": [
    0.8559808153968096,
    0.8806965687805032
   ]
  }
 },
 "benchmark35": {
  "n_images": 31,
  "shared_codes": [
   "SR",
   "NORM",
   "ABQRS",
   "IMI",
   "ASMI",
   "LVH",
   "NDT",
   "LAFB",
   "AFIB",
   "ISC_",
   "PVC",
   "IRBBB",
   "STD_",
   "VCLVH",
   "STACH",
   "1AVB",
   "IVCD",
   "SARRH",
   "NST_",
   "ISCAL",
   "SBRAD",
   "QWAVE",
   "CRBBB",
   "CLBBB",
   "ILMI",
   "LOWT",
   "LAO/LAE",
   "NT_",
   "PAC",
   "AMI",
   "LPR",
   "PACE",
   "INVT",
   "ALMI",
   "ISCIN",
   "INJAS",
   "LMI",
   "LVOLT",
   "DIG",
   "ISCIL",
   "LPFB",
   "ISCAS",
   "SVARR",
   "INJAL",
   "ISCLA",
   "RVH",
   "LNGQT",
   "ANEUR",
   "RAO/RAE",
   "EL",
   "BIGU",
   "WPW",
   "3AVB",
   "2AVB",
   "AFLT",
   "STE_"
  ],
  "signal_original": {
   "macro_auroc": 0.8983498990518696,
   "ci": [
    0.8443346756617517,
    0.9616876124791053
   ]
  },
  "signal_reconstructe
```

## E12 latency, template narrative (Table 22)
```
{
 "layer1": {
  "median": 144.80721049767453,
  "min": 97.36857601092197,
  "max": 265.34978600102477,
  "n": 20
 },
 "layer2": {
  "median": 95.18771601142362,
  "min": 72.88782199611887,
  "max": 119.91906102048233,
  "n": 20
 },
 "layer3": {
  "median": 0.08397299097850919,
  "min": 0.05810300353914499,
  "max": 0.13616698561236262,
  "n": 20
 },
 "cnn_single": {
  "median": 17.04396201239433,
  "min": 13.298288977239281,
  "max": 21.70616597868502,
  "n": 20
 },
 "cnn_mc": {
  "median": 69.16272599482909,
  "min": 68.93212100840174,
  "max": 69.39389900071546,
  "n": 20
 },
 "fusion_triage": {
  "median": 0.6362624990288168,
  "min": 0.5765270034316927,
  "max": 0.9902089950628579,
  "n": 20
 },
 "narrative": {
  "median": 0.517399501404725,
  "min": 0.496024003950879,
  "max": 0.607601017691195,
  "n": 20
 },
 "total": {
  "median": 313.3112094801618,
  "min": 240.54311096551828,
  "max": 447.30846700258553,
  "n": 20
 },
 "narrative_mode": "template"
}
```

## E10 chance control
- macro-AUROC 0.503 (95% CI 0.482-0.517), permutation p = 0.808

