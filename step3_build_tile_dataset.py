"""
Step 3: Build a tile image dataset from WSIs and save a tile index.
Requires Step 2 outputs in data/processed:
  - sample_slide_index.csv
  - omics_sample_labels.csv
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Constants
TILE_SIZE = 256
MAX_TILES_PER_SLIDE = 300
TISSUE_THRESHOLD = 0.2
OUTPUT_TILE_DIR = Path("data/tiles")
TILE_INDEX_PATH = Path("data/processed/tile_index.csv")
OUTPUT_TILE_DIR.mkdir(parents=True, exist_ok=True)


def try_import_openslide():
    try:
        import openslide  # noqa: F401
        return openslide
    except ImportError:
        print(
            "openslide-python is required. Install with:\n"
            "  pip install openslide-python\n"
            "Also ensure OpenSlide library is installed on your system."
        )
        return None


def open_slide_safe(openslide_module, path: Path):
    try:
        return openslide_module.OpenSlide(str(path))
    except Exception as exc:
        print(f"  !! Failed to open slide {path}: {exc}")
        return None


def compute_tissue_mask(slide, downsample: int = 32) -> np.ndarray:
    w, h = slide.dimensions
    thumb_size = (max(1, w // downsample), max(1, h // downsample))
    thumb = slide.get_thumbnail(thumb_size).convert("RGB")
    arr = np.array(thumb)
    gray = arr.mean(axis=2)
    threshold = np.percentile(gray, 80)
    mask = gray < threshold  # darker regions assumed tissue
    return mask


def sample_tile_coords(mask: np.ndarray, tile_size_px: int, max_tiles: int, downsample: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(42)
    mask_h, mask_w = mask.shape
    tile_size_mask = max(1, tile_size_px // downsample)
    stride = tile_size_mask  # non-overlapping coarse grid

    candidates = []
    for y in range(0, mask_h - tile_size_mask + 1, stride):
        for x in range(0, mask_w - tile_size_mask + 1, stride):
            patch = mask[y : y + tile_size_mask, x : x + tile_size_mask]
            tissue_fraction = patch.mean()
            if tissue_fraction >= TISSUE_THRESHOLD:
                # Convert mask coords to level-0 coords
                x0 = x * downsample
                y0 = y * downsample
                candidates.append((x0, y0))

    if len(candidates) > max_tiles:
        candidates = list(rng.choice(candidates, size=max_tiles, replace=False))
    return candidates


def main():
    openslide_module = try_import_openslide()
    if openslide_module is None:
        return

    # Load metadata
    sample_slide_path = Path("data/processed/sample_slide_index.csv")
    sample_labels_path = Path("data/processed/omics_sample_labels.csv")
    sample_slide = pd.read_csv(sample_slide_path)
    sample_labels = pd.read_csv(sample_labels_path)

    merged = sample_slide.merge(sample_labels, on="sample_id", how="inner", suffixes=("", "_label"))
    merged["svs_path"] = merged["svs_path"].astype(str)
    merged["svs_exists"] = merged["svs_path"].apply(lambda p: Path(p).exists())
    merged = merged[merged["svs_exists"]]
    if merged.empty:
        print("No slides to process after filtering for existing svs files.")
        return
    print(f"Slides to process: {merged['svs_path'].nunique()}")

    tiles = []
    for _, row in tqdm(merged.iterrows(), total=len(merged), desc="Processing slides"):
        svs_path = Path(row["svs_path"])
        slide = open_slide_safe(openslide_module, svs_path)
        if slide is None:
            continue

        try:
            mask = compute_tissue_mask(slide, downsample=32)
            coords = sample_tile_coords(mask, TILE_SIZE, MAX_TILES_PER_SLIDE, downsample=32)
            for idx, (x0, y0) in enumerate(coords):
                region = slide.read_region((x0, y0), level=0, size=(TILE_SIZE, TILE_SIZE)).convert("RGB")
                tile_id = f"{row['tcga_prefix']}_{row['sample_id']}_{idx:04d}"
                tile_path = OUTPUT_TILE_DIR / f"{tile_id}.png"
                region.save(tile_path, format="PNG")
                tiles.append(
                    {
                        "tile_id": tile_id,
                        "tile_path": str(tile_path),
                        "sample_id": row["sample_id"],
                        "tcga_prefix": row["tcga_prefix"],
                        "svs_path": row["svs_path"],
                        "x": x0,
                        "y": y0,
                        "tile_size": TILE_SIZE,
                        "is_cancer_sample": row.get("is_cancer_sample"),
                        "stage_overall": row.get("stage_overall"),
                        "tumor_grade": row.get("tumor_grade"),
                        "is_smoker": row.get("is_smoker"),
                        "drinks_alcohol": row.get("drinks_alcohol"),
                    }
                )
        finally:
            slide.close()

    if not tiles:
        print("No tiles were generated.")
        return

    tile_df = pd.DataFrame(tiles)
    TILE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    tile_df.to_csv(TILE_INDEX_PATH, index=False)

    print("\nSummary:")
    print(f"  Slides processed: {merged['svs_path'].nunique()}")
    print(f"  Total tiles: {len(tile_df)}")
    if "is_cancer_sample" in tile_df.columns:
        print("  is_cancer_sample counts:")
        print(tile_df["is_cancer_sample"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
