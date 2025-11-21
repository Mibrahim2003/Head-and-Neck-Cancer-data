# Head and Neck Cancer Multimodal Pipeline

## Scope

This project builds a full, reproducible pipeline to explore head and neck cancer data, extract multimodal features (WSI tiles + clinical), train baseline classifiers, and evaluate performance from tile level up to patient/slide level. All code lives in this repo; large data/WSI assets are stored externally (Google Drive link to be shared).

## What's included

### Step 1: Data exploration (step1_data_exploration.py)

- Creates folder structure (data/raw, data/processed, notebooks).
- Robust loading of tab/comma TXT tables (clinical, exposure, follow_up, methylation, mutations, pathology_detail, transcriptomics).
- ID column guessing, patient index construction, SVS slide indexing, label candidate search, and slide index creation.

### Step 2: ID harmonization + labels (step2_id_and_labels.py)

- Maps case UUIDs to TCGA submitter IDs.
- Builds per-patient index with TCGA IDs.
- Extracts omics sample IDs (methylation/transcriptomics), links them to slides via TCGA prefix.
- Derives patient-level labels (stage, grade, smoking, alcohol) and sample-level labels (tumor vs normal).
- Saves: `patient_index_with_tcga.csv`, `omics_samples_index.csv`, `sample_slide_index.csv`, `patient_labels.csv`, `omics_sample_labels.csv`.

### Step 3: WSI tiling (step3_build_tile_dataset.py)

- Indexes SVS slides, computes tissue masks, samples up to 300 tiles/slide (256×256).
- Saves tiles to `data/tiles` and tile index to `data/processed/tile_index.csv`.

### Step 3b: Tile subset (step3b_select_10k_tiles.py)

- Builds a balanced 10k tile subset (5k per class where possible).
- Copies to `data/tiles_small/{cancer,normal}`.
- Writes `data/processed/tile_manifest_small.csv` (updated paths).

### Step 4: Tile-level CNN (step4_train_tile_cnn.py)

- ResNet18 (ImageNet weights) → binary head.
- Train/val split by sample_id to avoid leakage.
- Outputs: `models/tile_cnn.pt`, `data/processed/tile_predictions.csv`, `data/processed/sample_predictions_from_tiles.csv`.

### Step 5: Tile CNN evaluation (step5_evaluate_tile_cnn.py)

- Loads sample-level predictions, prints metrics (accuracy/ROC AUC/PR AUC/report/CM).
- Saves ROC/PR curves: `figures/tile_cnn_roc.png`, `figures/tile_cnn_pr.png`.

### Step 6: Feature extraction (step6_extract_image_features.py)

- Loads tiles from `tile_manifest_small.csv`.
- Uses trained ResNet18 backbone (penultimate layer) to get 512-dim features per tile.
- Aggregates mean per sample.
- Saves `data/processed/image_features_per_sample.csv`.

### Step 7: Patient-level image classifier (step7_train_patient_image_model.py)

- Logistic regression on aggregated image features.
- Saves model: `models/patient_image_logreg.joblib`.
- Predictions: `data/processed/patient_image_predictions.csv`.

### Step 8: Multimodal classifier (step8_train_multimodal_model.py)

- Merges image features with clinical labels (stage, grade, smoking, alcohol) via TCGA prefix.
- One-hot encodes stage/grade, adds numeric risk factors, concatenates with image features.
- Logistic regression with class balancing.
- Saves model: `models/multimodal_logreg.joblib`.
- Predictions: `data/processed/multimodal_predictions.csv`.
- Plots: `figures/multimodal_roc.png`, `figures/multimodal_pr.png`.

### Step 9: Model comparison (step9_compare_models.py)

- Compares image-only vs multimodal predictions.
- Prints metrics and saves bar chart `figures/model_comparison.png`.
- Summary CSV: `data/processed/model_metrics_summary.csv`.

## Data locations (not in repo)

Omitted due to size (~20GB):
- `WSI/` (SVS slides)
- `data/raw/` and `data/tiles*/` (tile PNGs)

**Access:** These are hosted on Google Drive (link to be provided). Place them under the repo root following the same folder names (`WSI`, `data/raw`, `data/tiles`, `data/tiles_small`).

## Project structure (key items)

```
Hackathon/
├─ step1_data_exploration.py
├─ step2_id_and_labels.py
├─ step3_build_tile_dataset.py
├─ step3b_select_10k_tiles.py
├─ step4_train_tile_cnn.py
├─ step5_evaluate_tile_cnn.py
├─ step6_extract_image_features.py
├─ step7_train_patient_image_model.py
├─ step8_train_multimodal_model.py
├─ step9_compare_models.py
├─ data/
│  ├─ processed/        # CSV artifacts (labels, indices, features, predictions)
│  ├─ tiles/            # full tile set (omitted; via Drive)
│  └─ tiles_small/      # 10k subset (omitted; via Drive)
├─ models/              # trained model weights (small)
├─ figures/             # evaluation plots
└─ WSI/                 # SVS slides (omitted; via Drive)
```

## How to run (high level)

1. Download data/WSI from the provided Google Drive link and place under repo root.
2. Run steps in order (adjust paths in scripts if needed):

```bash
python step1_data_exploration.py
python step2_id_and_labels.py
python step3_build_tile_dataset.py
python step3b_select_10k_tiles.py
python step4_train_tile_cnn.py
python step5_evaluate_tile_cnn.py
python step6_extract_image_features.py
python step7_train_patient_image_model.py
python step8_train_multimodal_model.py
python step9_compare_models.py
```

3. Check outputs in `data/processed`, models in `models`, plots in `figures`.

## Notes

- All scripts default to CPU use; adjust batch sizes if needed.
- Clinical merges rely on TCGA prefix; ensure your data matches expected naming.
- Large assets are excluded from Git to keep the repo lean; use the Drive link to restore them locally.

## Next steps

- Add the Google Drive link for data/WSI.
- Tag milestones (e.g., v0.1 after feature extraction), and use branches for experiments to keep history clean.
