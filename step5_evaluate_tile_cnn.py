"""
Step 5: Evaluate tile-level CNN sample predictions.
Reads data/processed/sample_predictions_from_tiles.csv, infers label/pred columns,
prints metrics, and saves ROC/PR curves.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics


FIG_DIR = Path("figures")
PRED_PATH = Path("data/processed/sample_predictions_from_tiles.csv")


def find_columns(df: pd.DataFrame):
    label_col = None
    pred_col = None
    for col in df.columns:
        lc = col.lower()
        if label_col is None and ("label" in lc or "is_cancer" in lc):
            label_col = col
        if pred_col is None and ("prob" in lc or "pred" in lc):
            pred_col = col
    if label_col is None:
        raise ValueError("Could not find label column (expected substring 'label' or 'is_cancer').")
    if pred_col is None:
        raise ValueError("Could not find prediction column (expected substring 'prob' or 'pred').")
    return label_col, pred_col


def plot_roc(labels, probs, out_path: Path):
    fpr, tpr, _ = metrics.roc_curve(labels, probs)
    auc = metrics.roc_auc_score(labels, probs)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return auc


def plot_pr(labels, probs, out_path: Path):
    precision, recall, _ = metrics.precision_recall_curve(labels, probs)
    ap = metrics.average_precision_score(labels, probs)
    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return ap


def main():
    if not PRED_PATH.exists():
        raise FileNotFoundError(f"Prediction file not found: {PRED_PATH}")
    df = pd.read_csv(PRED_PATH)
    label_col, pred_col = find_columns(df)
    labels = df[label_col].astype(int)
    probs = df[pred_col].astype(float)
    preds = (probs >= 0.5).astype(int)

    print(f"Samples: {len(df)}")
    print("Class balance:")
    print(labels.value_counts())

    acc = metrics.accuracy_score(labels, preds)
    roc_auc = metrics.roc_auc_score(labels, probs)
    ap = metrics.average_precision_score(labels, probs)
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Average Precision (PR AUC): {ap:.4f}")
    print("Classification report:")
    print(metrics.classification_report(labels, preds, digits=4))
    print("Confusion matrix:")
    print(metrics.confusion_matrix(labels, preds))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    roc_path = FIG_DIR / "tile_cnn_roc.png"
    pr_path = FIG_DIR / "tile_cnn_pr.png"
    plot_roc(labels, probs, roc_path)
    plot_pr(labels, probs, pr_path)
    print(f"Saved ROC to {roc_path}")
    print(f"Saved PR to {pr_path}")


if __name__ == "__main__":
    main()
