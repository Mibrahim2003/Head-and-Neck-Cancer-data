"""
Step 6: Extract per-sample image features from tiles using the trained tile CNN.
Loads tiles listed in data/processed/tile_manifest_small.csv, runs the ResNet18
backbone to get 512-dim features per tile, aggregates by sample (mean), and saves
data/processed/image_features_per_sample.csv.
"""

from pathlib import Path
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

try:
    from step4_train_tile_cnn import build_model, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD  # type: ignore
except Exception as exc:  # pragma: no cover
    print(f"Could not import from step4_train_tile_cnn.py: {exc}")
    sys.exit(1)


MANIFEST_PATH = Path("data/processed/tile_index_small.csv")
MODEL_PATH = Path("models/tile_cnn.pt")
OUTPUT_FEATURES_PATH = Path("data/processed/image_features_per_sample.csv")
OMICS_SAMPLE_LABELS_PATH = Path("data/processed/omics_sample_labels.csv")
DEVICE = "cpu"
BATCH_SIZE = 64


def get_val_transform():
    return T.Compose(
        [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class TileDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["tile_path"]).convert("RGB")
        img = self.transform(img)
        label = int(row["is_cancer_sample"])
        sample_id = row["sample_id"]
        return img, sample_id, label


def load_manifest() -> pd.DataFrame:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    df = pd.read_csv(MANIFEST_PATH)
    required_cols = ["tile_path", "is_cancer_sample", "sample_id"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Manifest missing required column: {col}")
    df["tile_path"] = df["tile_path"].astype(str)
    df["is_cancer_sample"] = df["is_cancer_sample"].astype(int)
    df["exists"] = df["tile_path"].apply(lambda p: Path(p).exists())
    df = df[df["exists"]].drop(columns=["exists"])
    if df.empty:
        raise RuntimeError("No tiles found after filtering for existing paths.")
    return df


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")
    model = build_model()
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    # feature extractor: everything except final fc
    backbone = nn.Sequential(*(list(model.children())[:-1])).to(DEVICE)
    backbone.eval()
    return backbone


def extract_features(backbone: nn.Module, loader: torch.utils.data.DataLoader):
    sample_feats: Dict[str, List[np.ndarray]] = {}
    sample_labels: Dict[str, int] = {}
    processed = 0
    with torch.no_grad():
        for imgs, sample_ids, labels in loader:
            imgs = imgs.to(DEVICE)
            feats = backbone(imgs)  # (B, 512, 1, 1)
            feats = feats.view(feats.size(0), -1).cpu().numpy()
            for sid, lbl, vec in zip(sample_ids, labels, feats):
                if sid not in sample_feats:
                    sample_feats[sid] = []
                    sample_labels[sid] = int(lbl)
                sample_feats[sid].append(vec)
            processed += len(sample_ids)
            if processed % 500 == 0:
                print(f"Processed {processed} tiles...")
    return sample_feats, sample_labels


def aggregate_features(sample_feats: Dict[str, List[np.ndarray]], sample_labels: Dict[str, int]) -> pd.DataFrame:
    records = []
    for sid, vecs in sample_feats.items():
        arr = np.stack(vecs, axis=0)
        mean_feat = arr.mean(axis=0)
        rec = {"sample_id": sid, "is_cancer_sample": sample_labels.get(sid, np.nan)}
        for i, v in enumerate(mean_feat):
            rec[f"feat_{i}"] = v
        records.append(rec)
    return pd.DataFrame(records)


def maybe_merge_stage(df: pd.DataFrame) -> pd.DataFrame:
    if not OMICS_SAMPLE_LABELS_PATH.exists():
        print("omics_sample_labels.csv not found; skipping stage merge.")
        return df
    labels = pd.read_csv(OMICS_SAMPLE_LABELS_PATH)
    if "sample_id" not in labels.columns or "stage_overall" not in labels.columns:
        print("omics_sample_labels.csv missing sample_id or stage_overall; skipping stage merge.")
        return df
    merged = df.merge(labels[["sample_id", "stage_overall"]], on="sample_id", how="left")
    return merged


def main():
    df = load_manifest()
    print(f"Loaded manifest with {len(df)} tiles across {df['sample_id'].nunique()} samples.")

    transform = get_val_transform()
    dataset = TileDataset(df, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False
    )

    backbone = load_model()
    sample_feats, sample_labels = extract_features(backbone, loader)
    feat_df = aggregate_features(sample_feats, sample_labels)
    feat_df = maybe_merge_stage(feat_df)

    OUTPUT_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(OUTPUT_FEATURES_PATH, index=False)

    print("\nFeature extraction complete.")
    print(f"  Samples: {len(feat_df)}")
    print(f"  Feature dim: 512")
    if "is_cancer_sample" in feat_df.columns:
        print("  Class balance:")
        print(feat_df["is_cancer_sample"].value_counts(dropna=False))
    print(f"  Saved to: {OUTPUT_FEATURES_PATH.resolve()}")


if __name__ == "__main__":
    main()
