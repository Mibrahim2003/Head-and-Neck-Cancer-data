"""
Step 4: Train a tile-level CNN to predict is_cancer_sample from tiles.
Outputs:
  - models/tile_cnn.pt
  - data/processed/tile_predictions.csv
  - data/processed/sample_predictions_from_tiles.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models
from PIL import Image


# Config
TILE_INDEX_PATH = Path("data/processed/tile_index_small.csv")
OUTPUT_DIR = Path("models")
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 5
LR = 1e-4
VAL_FRACTION = 0.2
DEVICE = "cpu"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_tile_index():
    df = pd.read_csv(TILE_INDEX_PATH)
    df["tile_path"] = df["tile_path"].astype(str)
    df["exists"] = df["tile_path"].apply(lambda p: Path(p).exists())
    df = df[df["exists"]]
    if df.empty:
        raise RuntimeError("No tiles found (tile paths missing).")
    return df.drop(columns=["exists"])


class TileDataset(data.Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["tile_path"]).convert("RGB")
        img = self.transform(img)
        label = torch.tensor(row["is_cancer_sample"], dtype=torch.float32)
        return img, label


def build_dataloaders(df: pd.DataFrame):
    # Split by sample_id with stratification on sample label
    sample_labels = (
        df.groupby("sample_id")["is_cancer_sample"]
        .agg(lambda s: s.value_counts().index[0] if not s.empty else 0)
        .reset_index()
    )
    train_samples, val_samples = train_test_split(
        sample_labels,
        test_size=VAL_FRACTION,
        stratify=sample_labels["is_cancer_sample"],
        random_state=42,
    )
    train_ids = set(train_samples["sample_id"])
    val_ids = set(val_samples["sample_id"])
    train_df = df[df["sample_id"].isin(train_ids)].copy()
    val_df = df[df["sample_id"].isin(val_ids)].copy()

    train_transform = T.Compose(
        [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_transform = T.Compose(
        [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_ds = TileDataset(train_df, transform=train_transform)
    val_ds = TileDataset(val_df, transform=val_transform)

    num_workers = 2
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers, drop_last=False)
    return train_loader, val_loader, val_transform


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model.to(DEVICE)


def compute_pos_weight(train_df: pd.DataFrame):
    n_pos = (train_df["is_cancer_sample"] == 1).sum()
    n_neg = (train_df["is_cancer_sample"] == 0).sum()
    # Avoid divide by zero
    if n_pos == 0:
        return torch.tensor([1.0], device=DEVICE)
    return torch.tensor([n_neg / n_pos], device=DEVICE)


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        optimizer.zero_grad()
        logits = model(imgs).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
    return running_loss / len(loader.dataset)


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(imgs).squeeze(1)
            loss = criterion(logits, labels)
            running_loss += loss.item() * imgs.size(0)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    probs = torch.sigmoid(all_logits).numpy()
    labels_np = all_labels.numpy()
    preds_bin = (probs >= 0.5).astype(int)
    acc = (preds_bin == labels_np).mean()
    try:
        auc = roc_auc_score(labels_np, probs)
    except Exception:
        auc = float("nan")
    val_loss = running_loss / len(loader.dataset)
    return val_loss, acc, auc


def train_model(model, train_loader, val_loader, criterion):
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    best_state = None
    best_auc = -float("inf")
    best_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_auc = evaluate(model, val_loader, criterion)
        scheduler.step()

        print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_auc={val_auc:.4f}"
        )

        better = False
        if not np.isnan(val_auc) and val_auc > best_auc:
            better = True
        elif np.isnan(val_auc) and val_loss < best_loss:
            better = True

        if better:
            best_auc = val_auc if not np.isnan(val_auc) else best_auc
            best_loss = val_loss
            best_state = model.state_dict()

    if best_state is None:
        best_state = model.state_dict()
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), OUTPUT_DIR / "tile_cnn.pt")
    print(f"Saved best model to {OUTPUT_DIR / 'tile_cnn.pt'}")
    return model


def predict_all(model, df: pd.DataFrame, transform):
    ds = TileDataset(df, transform=transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    model.eval()
    probs = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs).squeeze(1)
            batch_probs = torch.sigmoid(logits).cpu().numpy()
            probs.append(batch_probs)
    probs = np.concatenate(probs)
    df_out = df.copy()
    df_out["prob_cancer"] = probs
    return df_out


def aggregate_sample_preds(tile_preds: pd.DataFrame) -> pd.DataFrame:
    agg = tile_preds.groupby("sample_id").agg(
        mean_prob_cancer=("prob_cancer", "mean"),
        max_prob_cancer=("prob_cancer", "max"),
        is_cancer_sample=("is_cancer_sample", "first"),
    )
    agg = agg.reset_index()
    return agg


def main():
    df = load_tile_index()
    train_loader, val_loader, val_transform = build_dataloaders(df)

    # Compute pos_weight from training tiles
    train_df = pd.DataFrame(train_loader.dataset.df)
    pos_weight = compute_pos_weight(train_df)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model()
    model = train_model(model, train_loader, val_loader, criterion)

    # Predict on all tiles
    all_pred_df = predict_all(model, df, transform=val_transform)
    tile_pred_path = Path("data/processed/tile_predictions.csv")
    all_pred_df.to_csv(tile_pred_path, index=False)
    print(f"Saved tile predictions to {tile_pred_path}")

    sample_pred_df = aggregate_sample_preds(all_pred_df)
    sample_pred_path = Path("data/processed/sample_predictions_from_tiles.csv")
    sample_pred_df.to_csv(sample_pred_path, index=False)
    print(f"Saved sample predictions to {sample_pred_path}")


if __name__ == "__main__":
    main()
