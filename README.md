# Analysis Code Release — Multimodal AI for Primary vs. Metastatic Liver Malignancies

Analysis code, experiment configurations, and seed/split protocol lists accompanying the manuscript
*"Multimodal Artificial Intelligence for Differentiating Primary and Metastatic Liver Malignancies"*
(Frontiers submission, December 2026 revised version). This release corresponds to the experimental
version reported in that manuscript: every table and figure number cited below is produced by the
scripts listed here under the documented protocols.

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
├── dataset.py                CT volume + auxiliary feature dataset/loading
├── unlabeled_data.py         Unlabeled-CT manifest builder for SimCLR pretraining
├── train67.py                Shared training utilities (incl. FocalLoss)
├── train.py                  Route 1 training entry point
├── train_simclr.py           SimCLR pretraining entry point
├── train_simclr_val.py       SimCLR pretraining with validation split
├── yazu4.py                  Subgroup definitions (criteria; ID membership redacted) + shared metrics
├── rerun/                    Read-Films campaign (manuscript Table 3) + campaign analyses
│   ├── run_campaign.py       Campaign orchestrator (13 model variants)
│   ├── train_rerun.py        Campaign trainer (raw scale, 5-fold, per-variant configs)
│   ├── build_cache.py        CT cache builder (512×128×128 slice sequences)
│   ├── smoke_test.py         Pipeline smoke test
│   ├── data/make_bin_csv.py  Label-CSV builder (binned 51/56-feature sets)
│   └── analysis/             Aggregation, subgroup, calibration, repeat-CV, shortcut analyses
├── preprocess_transfer/      Fusion-head / route / stacking experiments + 20×5 campaign
│   ├── train_ctfusion.py     Gated-fusion training (clinical / CT-only / gated heads; real/blank CT)
│   ├── train_transfer.py     Per-fold-standardized transfer experiments
│   ├── train_stack_ct.py     Stacked prediction-feature model (scale 56)
│   ├── train_rf_ct.py        Read-Films route with real CT at scale 51 (end-to-end)
│   ├── run_scale_grid.py     20-partition × 5-seed full-scale grid (Tables 4/5/8 upstream)
│   ├── two_route_scale51.py  Two-route comparison at scale 51 (Table 9)
│   ├── full_package_analysis.py  Consolidated comparison (clinical51 / gated51 / rf+51)
│   ├── blank_content_subgroup.py  Blank-CT content control with subgroup breakdown
│   ├── run_rf_pilot.py       5-partition Read-Films pilot (specificity control)
│   ├── compare_rfct_vs_blank.py  Pilot CT-minus-blank comparison
│   ├── repeatcv_ct_stats.py  Fixed-seed (2026) repeat-CV paired statistics (Table 4)
│   ├── extract_ct_features.py  Frozen-encoder CT embedding extraction
│   ├── extract_gate_values.py  Gate-value extraction for the gated route
│   ├── run_gated_shortcut.py  Inference-time history-feature shuffle (shortcut battery)
│   └── summarize_ctfusion.py  Result summarization helper
├── stats/                    Manuscript-table aggregation (from OOF probabilities)
│   ├── master_stats.py       T01 full-scale main table (Table 5), T02 three-way decomposition (Table 8)
│   ├── gap_analysis.py       Patient-level bootstrap CIs (Table 6), 40-contrast FDR sensitivity
│   │                         (Table 7), calibration (Table 10), decision-curve analysis (Fig. 4)
│   └── p3_bonus.py           Supplementary statistics (power, thresholds, dual-route)
├── CONFIGS.md                Experiment configurations (data pipeline, feature scales, hyperparameters)
└── seeds/SEEDS.md            Seed and data-split protocol lists (reproducibility)
```

## Manuscript item → code map

| Manuscript item | Code |
|---|---|
| Table 1 (analysis protocols) | `CONFIGS.md` + `seeds/SEEDS.md` |
| Table 2 (baseline characteristics) | Descriptive EMR statistics (SPSS); no model code |
| Table 3 (Read-Films campaign, raw scale, n=13 variants) | `rerun/run_campaign.py`, `rerun/train_rerun.py`, `rerun/build_cache.py`, `rerun/analysis/aggregate_results.py` |
| Table 4 (paired differences, 20 partitions) | `preprocess_transfer/repeatcv_ct_stats.py` (seed-2026 CV), `preprocess_transfer/run_scale_grid.py` |
| Table 5 (full-scale main table, 20×5) | `preprocess_transfer/run_scale_grid.py` → `stats/master_stats.py` (T01) |
| Table 6 (primary 8-contrast family, patient-level CIs) | `stats/gap_analysis.py` (T31) |
| Table 7 (40-contrast FDR sensitivity) | `stats/gap_analysis.py` + BH reanalysis (T41) |
| Table 8 (three-way decomposition: rescue = content + architecture) | `stats/master_stats.py` (T02) |
| Table 9 (two fusion routes at scale 51) | `preprocess_transfer/two_route_scale51.py`, `train_ctfusion.py`, `train_rf_ct.py`; rf+51-blank row from `rerun/` campaign |
| Table 10 (probability calibration) | `stats/gap_analysis.py` (T32), `rerun/analysis/calibration_analysis.py` |
| Figure 4 (decision-curve analysis) | `stats/gap_analysis.py` |
| Shortcut tests (history-feature shuffle flip rates) | `rerun/analysis/shortcut_test.py`, `preprocess_transfer/run_gated_shortcut.py` |
| Blank-CT controls | `preprocess_transfer/train_ctfusion.py --ct_input blank`; `blank_content_subgroup.py`; Read-Films pilot: `run_rf_pilot.py`, `compare_rfct_vs_blank.py` |
| Subgroups A/B/C/D | `yazu4.py` (criteria documented; ID membership redacted) |
| Route 1 architecture (Read-Films) | `model.py`, `BiGRUmodel.py`, `train.py`, `dataset.py` |
| Route 2 (gated ct_embeddings fusion) | `gated_fusion_model.py`, `preprocess_transfer/train_ctfusion.py` |
| SimCLR pretraining (950 unlabeled CT studies) | `train_simclr.py`, `train_simclr_val.py`, `simclr_model.py`, `unlabeled_data.py` |

## Reproduction

**Environment.** Python ≥ 3.10; PyTorch (float32 — mixed precision overflows on this task),
scikit-learn, pandas, numpy, scipy, statsmodels, matplotlib. A single NVIDIA GPU (≥ 12 GB) is
sufficient; all experiments are single-process per run.

**Workspace convention.** Scripts resolve the workspace root via the `STUDY_WORKSPACE` environment
variable, falling back to the script's own location two levels up. Set `STUDY_WORKSPACE=/path/to/this/repo`.
Data roots are given by CLI arguments (`--data_root`, `--cache_dir`, `--pretrained_path`) and default
to repository-relative placeholders (`data/`, `cache/`, `pretrained/`) that you must populate.

**Steps.**

1. **Label dictionary** (private). Build the binned feature-label CSVs with
   `python rerun/data/make_bin_csv.py` from the study's label dictionary (51/56-feature scales).
2. **CT cache**: `python rerun/build_cache.py` — resamples multiphasic CT to 128×128, windows
   (−150–1,000 HU), fixes sequences at 512 frames (zero-pad/truncate), writes `.npy` caches.
   See `CONFIGS.md` for the exact pipeline parameters.
3. **SimCLR pretraining** (optional to reproduce; frozen encoder weights available on request):
   `python train_simclr.py` / `python train_simclr_val.py` on the unlabeled same-center CT set.
4. **Campaign (Table 3)**: `python rerun/run_campaign.py` — 13 variants × 10 seeds, raw scale,
   split seed 1988; aggregate with `rerun/analysis/aggregate_results.py`.
5. **20×5 campaign (Tables 4/5/8)**: `python preprocess_transfer/run_scale_grid.py --gpu 0 --shard 0 --nshards 2`
   (and `--ct_input blank` for the blank arm) — scales {5,50,51,55,56} × heads {clinical, fusion_gated}
   × 20 split seeds {1988, 2001–2019} × 5 training seeds {22,53,84,115,146}; per-fold standardization.
6. **Head/route/stacking experiments (Tables 9/10)**: `train_ctfusion.py --head {clinical,ct,fusion_gated}`,
   `two_route_scale51.py`, `train_rf_ct.py`, `train_stack_ct.py` under the split-1988 × 5-seed protocol.
7. **Fixed-seed repeat CV (Table 4)**: `repeatcv_ct_stats.py` (training seed 2026, 20 partitions).
8. **Aggregation & statistics**: `stats/master_stats.py` (T01/T02), `stats/gap_analysis.py`
   (CIs, FDR sensitivity, calibration, DCA), `stats/p3_bonus.py`.
9. **Subgroup analyses** require a private membership CSV: set `SUBGROUP_CSV=/path/subgroup_ids.csv`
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
- training logs and result archives.

De-identified data are available from the corresponding author upon reasonable request, subject to
ethics committee approval and a data access agreement. The subgroup *criteria* (primary/metastatic
malignancy × extrahepatic cancer history, n = 121/13/35/60) are fully described in the manuscript
Methods and in `yazu4.py`.

## Notes

- The `rf` family denotes the imaging/fusion neural model family (CT encoder + fusion), not random forests.
- "yuanfa" is the internal column name of the extrahepatic cancer-history feature (the manuscript's
  "history feature").
- This package corresponds to the December 2026 revised manuscript version (raw-scale campaign
  values, e.g., rf+51-blank 0.8109 / rf+51 0.8137, and the 20×5 standardized campaign).