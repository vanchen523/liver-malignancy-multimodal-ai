# Experiment Configurations

All values below are taken verbatim from the manuscript Methods (December 2026 revised version) and
the default argument values of the scripts in this repository.

## 1. CT acquisition and preprocessing

| Parameter | Value | Source |
|---|---|---|
| Scanner | 64-slice multidetector CT (Siemens Somatom Definition) | Methods |
| Reconstruction slice thickness / increment | 5.0 mm / 5.0 mm | Methods |
| Contrast injection | Bolus tracking; trigger region = descending aorta at the diaphragmatic level; trigger threshold = 100 HU | Methods |
| Phases acquired | Unenhanced; arterial (15-s delay); portal/parenchymal (55-s delay); delayed/excretory (150-s delay) | Methods |
| Spatial resampling | Bilinear interpolation to 128 × 128 pixels per slice | Methods; `rerun/build_cache.py` |
| Intensity window | Window level/width −150 to 1,000 HU, then normalization | Methods; `rerun/build_cache.py` |
| Sequence assembly | Slices concatenated in acquisition order, stored as `.npy` | Methods |
| Sequence length | Fixed at 512 frames per patient: zero-padding for shorter sequences, truncation for longer ones | Methods; `rerun/build_cache.py` |
| Cache tensor shape | (512, 128, 128) per patient (campaign cache) | `rerun/build_cache.py` |
| Tumor-free slices | Deliberately retained (anatomical context) | Methods |

## 2. Auxiliary features (five scales)

| Scale | Composition |
|---|---|
| 5 | Five structured CT-report features: lesion count, lesion distribution, rim enhancement, vascular invasion, lymph node metastasis |
| 50 | Six baseline characteristics (sex, age, hepatitis B, hepatitis C, liver cirrhosis, alcohol consumption) + 22 laboratory parameters + 22 binary missingness indicators |
| 51 | Scale 50 + history feature (extrahepatic primary-malignancy history; column name `yuanfa` in code) |
| 55 | Scale 50 + five CT-report features |
| 56 | Scale 55 + history feature |

- Missing laboratory values: replaced with 0 plus a 22-dimensional missingness-indicator vector.
- **Standardization**: Read-Films campaign (Table 3) uses the **raw** feature vector (no additional
  standardization; CT branch uses the fixed HU windowing above). All other analyses (20×5 campaign,
  seed-2026 repeat CV, split-1988 × 5-seed protocol) standardize auxiliary features **per fold**:
  scaler fitted on the internal training data only, standardized values clipped to **±5**.
  Raw-scale and standardized AUCs are therefore not directly comparable (manuscript Table 1).
- Label assignment and training are at the **patient level** (no scan-level leakage).

## 3. Models

| Component | Configuration |
|---|---|
| CT encoder (Route 1) | 2D ResNet-50, SimCLR-pretrained initialization (`encoder_init=simclr`); ImageNet-initialized control variant (`encoder_init=imagenet`) |
| Route 1 fusion | Auxiliary-feature expansion + feature-level fusion → BiGRU (hidden 64) → two-layer FC classification head (`model.py`, `BiGRUmodel.py`) |
| Route 2 gated fusion | Frozen SimCLR encoder per-patient CT embeddings injected into a clinical trunk via per-sample gate `g = sigmoid(gate([c, t]))`; CT embeddings optionally reduced by PCA to 32 dims (`ct_pca_dim=32`) (`gated_fusion_model.py`, `preprocess_transfer/train_ctfusion.py`) |
| Heads (Route 2 trainer) | `clinical` (auxiliary only) / `ct` (CT only) / `fusion_gated` (gated fusion); `ct_input ∈ {real, blank}` for blank-CT controls |
| CT-only Read-Films | `rerun/train_rerun.py` variant `rf` (`aux_feature_size=0`) |
| Blank-CT control | CT volume zeroed (`ct_input=blank`), architecture and capacity otherwise identical |
| Loss | FocalLoss (`train67.py`) |
| Precision | Float32 (fp16 overflows on this task) |

## 4. Training hyperparameters (code defaults)

| Parameter | Campaign (`rerun/train_rerun.py`) | Fusion trainer (`preprocess_transfer/train_ctfusion.py`) | Base trainer (`train67.py`) |
|---|---|---|---|
| epochs | 100 | 100 | 100 |
| early-stopping patience | 15 | 15 | 15 |
| learning rate | 5e-4 | (trainer default) | 5e-4 |
| batch size | 4 | (trainer default) | 1 |
| optimizer | Adam | Adam | Adam |
| fold scheme | StratifiedKFold, 5 folds | StratifiedKFold, 5 folds | — |
| inner validation split | 20% of training fold, stratified, `random_state=3407` | same | — |

Model selection: best validation epoch by early stopping (patience 15); merged out-of-fold (OOF)
predictions — each patient predicted once by the fold that never trained on them — combined into a
single 229-patient ROC/AUC per run.

## 5. SimCLR pretraining

| Parameter | Value |
|---|---|
| unlabeled set | 950 unlabeled same-center liver CT studies |
| encoder | ResNet-50 projection head; frozen after pretraining |
| feature output | 2,048-dim per-slice features (stored f16) |
| entry points | `train_simclr.py`, `train_simclr_val.py` |

## 6. Clinical subgroups (criteria; membership private)

| Subgroup | Definition | n |
|---|---|---|
| A | Primary liver malignancy, **no** extrahepatic cancer history | 121 |
| B | Primary liver malignancy, **with** extrahepatic cancer history | 13 |
| C | Metastatic liver malignancy, **no** history | 35 |
| D | Metastatic liver malignancy, **with** history | 60 |

Total n = 229 (134 primary, 95 metastatic). ID-level membership is held in the private data
dictionary; `yazu4.py` provides a criteria-documented loader (`SUBGROUP_CSV`).

## 7. Statistics

- Patient-level bootstrap confidence intervals for accuracy differences (`stats/gap_analysis.py`,
  `yazu4.bootstrap_ci`).
- Benjamini–Hochberg FDR correction over the primary 8-contrast family (Tables 6) and over the full
  40-contrast sensitivity family (Table 7).
- Calibration: Brier score, ECE, calibration-slope (Table 10).
- Decision-curve analysis (Fig. 4).
- Power/threshold supplementary analyses (`stats/p3_bonus.py`).