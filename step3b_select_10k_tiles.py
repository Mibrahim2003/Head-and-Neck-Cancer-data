"""
Build a balanced 10k tile subset for training.
Reads data/processed/tile_manifest.csv and writes:
  - data/tiles_small/{cancer,normal}/... copied tiles
  - data/processed/tile_manifest_small.csv with updated tile_path values
"""

import os
import shutil
from pathlib import Path

import pandas as pd


TARGET_TOTAL = 10_000
TARGET_PER_CLASS = TARGET_TOTAL // 2  # 5k per class

MANIFEST_PATH = Path("data/processed/tile_index.csv")
SMALL_MANIFEST_PATH = Path("data/processed/tile_index_small.csv")
TILES_SMALL_DIR = Path("data/tiles_small")


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    df = pd.read_csv(MANIFEST_PATH)
    if "is_cancer_sample" not in df.columns:
        raise ValueError("Manifest missing 'is_cancer_sample' column.")
    df["is_cancer_sample"] = df["is_cancer_sample"].astype(int)

    # Original counts
    orig_total = len(df)
    orig_counts = df["is_cancer_sample"].value_counts(dropna=False)

    # Sample per class
    samples = []
    for cls in [0, 1]:
        df_cls = df[df["is_cancer_sample"] == cls]
        n = min(TARGET_PER_CLASS, len(df_cls))
        sample_cls = df_cls.sample(n=n, random_state=42, replace=False)
        samples.append(sample_cls)
    subset = pd.concat(samples).sample(frac=1, random_state=42).reset_index(drop=True)

    # Prepare output dirs
    cancer_dir = TILES_SMALL_DIR / "cancer"
    normal_dir = TILES_SMALL_DIR / "normal"
    cancer_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)

    # Copy files and update paths
    new_paths = []
    for _, row in subset.iterrows():
        src = Path(row["tile_path"])
        cls_dir = cancer_dir if row["is_cancer_sample"] == 1 else normal_dir
        dest = cls_dir / os.path.basename(src)
        shutil.copy2(src, dest)
        new_paths.append(str(dest))

    subset = subset.copy()
    subset["tile_path"] = new_paths
    SMALL_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(SMALL_MANIFEST_PATH, index=False)

    # Summary
    small_counts = subset["is_cancer_sample"].value_counts(dropna=False)
    print("Original tiles:", orig_total)
    print("Original per-class counts:")
    print(orig_counts)
    print("Small subset tiles:", len(subset))
    print("Small subset per-class counts:")
    print(small_counts)
    print(f"Tiles copied to: {TILES_SMALL_DIR.resolve()}")
    print(f"Manifest saved to: {SMALL_MANIFEST_PATH.resolve()}")


if __name__ == "__main__":
    main()
