# Analysis Code Release — Clinical Feature Dependence and CT Image Contribution in Multimodal AI for Diagnostically Challenging Liver Malignancies

Analysis code, experiment configurations, and seed/split protocol lists accompanying the manuscript
*"Clinical Feature Dependence and CT Image Contribution in Multimodal AI for Diagnostically
Challenging Liver Malignancies"* (current version, December 2026). This release corresponds to the
experimental version reported in that manuscript: every table, figure, and supplementary analysis
cited below is produced by the scripts listed here under the documented protocols.

> **Scope.** This repository contains analysis code only. No patient data, no CT volumes or caches,
> no model weights, no per-patient prediction files, no label CSVs, and no patient-identifier lists
> are distributed here (see [Privacy & Data Availability](#privacy--data-availability)).

---

## Repository layout

```
├── model.py                  Route 1 (Read-Films) core fusion model
├── BiGRUmodel.py             BiGRU temporal encoder
├── simclr_model.py           SimCLR self-supervised ResNet-50 encoder (frozen feature extractor)
├── gated_fusion_model.py     Route 2 gated-fusion heads (GatedFusionHead / BranchHead / Head)
├── dataset.py                CT volume + auxiliary feature dataset/loading (patient-level filtering)
├── unlabeled_data.py         Unlabeled-CT manifest builder for SimCLR pretraining
├── train67.py                Shared training utilities (incl. FocalLoss)
├── train.py                  Route 1 training entry point
├── train_simclr.py           SimCLR pretraining entry point
├── train_simclr_val.py       SimCLR pretraining with validation split
├── yazu4.py                  Subgroup definitions (criteria; ID membership redacted) + shared metrics
├── rerun/                    Read-Films campaign (manuscript Table 2) + campaign analyses
│   ├── run_campaign.py       Campaign orchestrator (13 variants incl. blank-CT and ImageNet controls)
│   ├── train_rerun.py        Campaign trainer (raw scale, fixed 5-fold partition, 10 seeds)
│   ├── build_cache.py        CT cache builder (512×128×128 slice sequences)
│   ├── smoke_test.py         Pipeline smoke test
│   ├── data/make_bin_csv.py  Label-CSV builder (binned 51/56-feature sets)
│   └── analysis/
│       ├── common.py                 Shared analysis helpers
│       ├── aggregate_results.py      Campaign aggregation (Table 2 source)
│       ├── shortcut_test.py          Read-Films-route history permutation (Table 8, RF row)
│       └── pretrain_overlap_sensitivity.py
│                               SimCLR pretraining deduplication audit: 950 candidate → 941
│                               examinations after excluding 9 cohort-overlapping patients
│                               (manuscript Methods: "no patient-level overlap"); conservative
│                               re-scoring with the 9 patients excluded
├── preprocess_transfer/      Gated-fusion / stacking experiments + 20-partition campaigns
│   ├── train_ctfusion.py     Gated-fusion training (clinical / CT-only / gated heads; real/blank CT)
│   ├── train_stack_ct.py     Stacked prediction-model and stacked prediction-feature model (scale 56)
│   ├── run_scale_grid.py     20-partition × 5-seed full-scale grid (Tables 3/4/6 upstream)
│   ├── blank_content_subgroup.py  Blank-CT content control with subgroup breakdown (Table 4/6)
│   ├── repeatcv_ct_stats.py  Fixed-seed (2026) 20-partition paired statistics (Table 5)
│   │                         + leave-one-patient-out sensitivity (Supplementary Table S1)
│   ├── extract_ct_features.py  Frozen-encoder CT embedding extraction (ct_embeddings.npy input
│   │                         for train_ctfusion.py)
│   └── run_gated_shortcut.py  History-feature permutation at inference and shuffle-all during
│                               training (Table 8)
└── stats/                    Manuscript-table aggregation (from OOF probabilities)
    ├── master_stats.py       Full-scale main table (Table 3) + subgroup accuracy (Table 6)
    └── gap_analysis.py       Patient-level bootstrap CIs and adjusted P (Table 7), calibration
                              (Table 9), decision-curve analysis (Figure 4)
```

## Manuscript item → code map

| Manuscript item | Code |
|---|---|
| Table 1 (baseline characteristics) | Descriptive EMR statistics; no model code |
| Table 2 (campaign: clinical-only / CT-only / end-to-end fusion, blank-CT and ImageNet controls; raw scale, fixed partition × 10 seeds) | `rerun/run_campaign.py`, `rerun/train_rerun.py`, `rerun/build_cache.py`, `rerun/analysis/aggregate_results.py` |
| Table 3 (clinical-only vs gated fusion across four feature sets, 20 partitions × 5 seeds) | `preprocess_transfer/run_scale_grid.py`, `train_ctfusion.py` → `stats/master_stats.py` |
| Table 4 (architecture-matched real-CT vs blank-CT comparisons) | Campaign blank arm (`rerun/`, `ct_input=blank`); `preprocess_transfer/train_ctfusion.py --ct_input blank`; `blank_content_subgroup.py` |
| Table 5 (paired AUC differences, 20 partitions, fixed training seed 2026) | `preprocess_transfer/repeatcv_ct_stats.py`; stacked models: `train_stack_ct.py` |
| Table 6 (subgroup accuracy, 8 models × 4 subgroups, 20 × 5) | `stats/master_stats.py` + `yazu4.py`; `blank_content_subgroup.py` |
| Table 7 (eight exploratory contrasts, patient-level bootstrap CIs, adjusted P) | `stats/gap_analysis.py` |
| Table 8 (history permutation at inference; shuffle-all during training) | `preprocess_transfer/run_gated_shortcut.py`; Read-Films row: `rerun/analysis/shortcut_test.py` |
| Table 9 (calibration, 8 models, fixed partition × 5 seeds) | `stats/gap_analysis.py` |
| Figure 3 (mean ROC, 20 partitions, seed 2026) | `preprocess_transfer/repeatcv_ct_stats.py` outputs |
| Figure 4 (decision curves, 8 models) | `stats/gap_analysis.py` |
| SimCLR pretraining list (950 candidates → 941 after deduplication; no patient-level overlap) | `rerun/analysis/pretrain_overlap_sensitivity.py`; `train_simclr.py`, `train_simclr_val.py`, `simclr_model.py`, `unlabeled_data.py` |
| Supplementary Table S1 (leave-one-patient-out sensitivity, seed 2026) | `preprocess_transfer/repeatcv_ct_stats.py` (leave-one-out block) |
| Supplementary Table S2 (histopathological findings / primary sites) | Descriptive pathology records; no model code |
| Subgroups A/B/C/D | `yazu4.py` (criteria documented; ID membership redacted) |
| Route 1 architecture (Figure 2a) | `model.py`, `BiGRUmodel.py`, `train.py`, `dataset.py` |
| Route 2 gated architecture (Figure 2b) | `gated_fusion_model.py`, `preprocess_transfer/train_ctfusion.py` |

## Reproduction

**Environment.** Python ≥ 3.10; PyTorch (float32 — mixed precision overflows on this task),
scikit-learn, pandas, numpy, scipy, statsmodels, matplotlib. A single NVIDIA GPU (≥ 12 GB) is
sufficient; all experiments are single-process per run.

**Workspace convention.** Scripts resolve the workspace root via the `STUDY_WORKSPACE` environment
variable, falling back to the script's own location. Set `STUDY_WORKSPACE=/path/to/this/repo`.
Data roots are given by CLI arguments (`--data_root`, `--cache_dir`, `--pretrained_path`) and default
to repository-relative placeholders (`data/`, `cache/`, `pretrained/`) that you must populate.

**Steps.**

1. **Label dictionary** (private). Build the binned feature-label CSVs with
   `python rerun/data/make_bin_csv.py` from the study's label dictionary (51/56-feature scales).
2. **CT cache**: `python rerun/build_cache.py` — resamples multiphasic CT to 128×128, windows
   (−150–1,000 HU), fixes sequences at 512 frames (zero-pad/truncate), writes `.npy` caches.
   See `CONFIGS.md` for the exact pipeline parameters.
3. **SimCLR pretraining**: `python train_simclr.py` / `python train_simclr_val.py` on the 941-exam
   unlabeled same-center set (assembled from 950 candidates; 9 cohort-overlapping patients excluded —
   audit script: `rerun/analysis/pretrain_overlap_sensitivity.py`).
4. **Campaign (Table 2)**: `python rerun/run_campaign.py` — 13 variants × 10 seeds, raw scale,
   fixed split seed 1988; aggregate with `rerun/analysis/aggregate_results.py`.
5. **CT embeddings for the gated route**: `python preprocess_transfer/extract_ct_features.py`
   (produces `preprocess_transfer/ct_features/ct_embeddings.npy`, consumed by `train_ctfusion.py`).
6. **20 × 5 campaign (Tables 3/4/6)**: `python preprocess_transfer/run_scale_grid.py --gpu 0
   --shard 0 --nshards 2` (and `--ct_input blank` for the blank arm) — scales {5,50,51,55,56} ×
   heads {clinical, fusion_gated} × 20 split seeds {1988, 2001–2019} × 5 training seeds
   {22,53,84,115,146}; per-fold standardization.
7. **Fixed-seed paired statistics (Table 5) and LOO (S1)**: `python preprocess_transfer/repeatcv_ct_stats.py`
   (training seed 2026, 20 partitions; stacked models via `train_stack_ct.py`).
8. **Permutation experiments (Table 8)**: `python preprocess_transfer/run_gated_shortcut.py`
   (inference-time history permutation; shuffle-all during training);
   `python rerun/analysis/shortcut_test.py` (Read-Films route).
9. **Aggregation & statistics**: `python stats/master_stats.py` (Tables 3/6),
   `python stats/gap_analysis.py` (Table 7 CIs/adjusted P, Table 9 calibration, Figure 4 DCA).
10. **Subgroup analyses** require a private membership CSV: set `SUBGROUP_CSV=/path/subgroup_ids.csv`
    (columns `id,subgroup`) before running `yazu4`-based scripts. Criteria are documented in
    `yazu4.py` and the manuscript Methods.

All seed and split lists are in `seeds/SEEDS.md`; folds are generated deterministically by
`StratifiedKFold(n_splits=5, shuffle=True, random_state=<split_seed>)`, so the published numbers are
reproducible from the code plus the private label dictionary without any further random state.

## Privacy & Data Availability

Per the manuscript's Data Availability Statement and ethics approval, the following are **not**
distributed with this repository:

- CT volumes, image caches, and the unlabeled pretraining set;
- model weights/checkpoints (frozen SimCLR encoder available from the corresponding author on request);
- label CSVs and per-patient prediction (OOF) files, which carry patient identifiers;
- subgroup ID membership lists (`yazu4.py` originally hard-coded the ID lists for subgroups A–D;
  these were removed and replaced by a criteria-documented loader — `SUBGROUP_CSV`);
- the 9 pretraining-overlap patient IDs (computed at runtime by
  `rerun/analysis/pretrain_overlap_sensitivity.py` from the cache directories);
- training logs and result archives.

De-identified data are available from the corresponding author upon reasonable request, subject to
ethics committee approval and a data access agreement. The subgroup *criteria* (primary/metastatic
malignancy × extrahepatic cancer history, n = 121/13/35/60) are fully described in the manuscript
Methods and in `yazu4.py`.

## Notes

- The `rf` family denotes the imaging/fusion neural model family (CT encoder + fusion), not random forests.
- "yuanfa" is the internal column name of the extrahepatic cancer-history feature (the manuscript's
  "history feature").
- The 20×5 grid script also produces scale-50 runs; the manuscript's main tables report the four
  feature sets {5, 51, 55, 56}.
- This package corresponds to the current manuscript version (Tables 1–9, Figures 1–4, Supplementary
  Tables S1–S2). Analyses from earlier manuscript revisions that are no longer reported (e.g., the
  Read-Films 5-partition pilot, the scale-51 two-route comparison, threshold-sensitivity analyses)
  are deliberately not included.