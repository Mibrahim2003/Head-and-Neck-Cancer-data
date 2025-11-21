"""
Step 9: Compare image-only vs multimodal model performance.
Reads patient_image_predictions.csv and multimodal_predictions.csv,
computes metrics, prints summaries, and saves a comparison bar chart and metrics CSV.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


IMG_PRED_PATH = Path("data/processed/patient_image_predictions.csv")
MM_PRED_PATH = Path("data/processed/multimodal_predictions.csv")
FIG_OUT = Path("figures/model_comparison.png")
METRICS_OUT = Path("data/processed/model_metrics_summary.csv")


def load_preds(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    df = pd.read_csv(path)
    # Allow alternate naming (is_cancer_sample) per earlier steps
    col_map = {}
    if "y_true" not in df.columns and "is_cancer_sample" in df.columns:
        col_map["is_cancer_sample"] = "y_true"
    if "y_pred" not in df.columns and "pred_label" in df.columns:
        col_map["pred_label"] = "y_pred"
    if "y_proba" not in df.columns and "prob_cancer" in df.columns:
        col_map["prob_cancer"] = "y_proba"
    if col_map:
        df = df.rename(columns=col_map)
    for col in ["y_true", "y_pred", "y_proba"]:
        if col not in df.columns:
            raise ValueError(f"{path} missing required column: {col}")
    return df


def compute_metrics(df: pd.DataFrame):
    y_true = df["y_true"].astype(int).values
    y_pred = df["y_pred"].astype(int).values
    y_proba = df["y_proba"].astype(float).values
    acc = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    report = classification_report(y_true, y_pred, digits=4)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "report": report,
        "confusion_matrix": cm,
    }


def plot_bar(metrics_img, metrics_mm, out_path: Path):
    models = ["Image-only", "Multimodal"]
    accs = [metrics_img["accuracy"], metrics_mm["accuracy"]]
    rocs = [metrics_img["roc_auc"], metrics_mm["roc_auc"]]

    x = range(len(models))
    width = 0.35

    plt.figure(figsize=(6, 4))
    plt.bar([xi - width / 2 for xi in x], accs, width=width, label="Accuracy")
    plt.bar([xi + width / 2 for xi in x], rocs, width=width, label="ROC AUC")
    plt.xticks(list(x), models)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def main():
    img_df = load_preds(IMG_PRED_PATH)
    mm_df = load_preds(MM_PRED_PATH)

    metrics_img = compute_metrics(img_df)
    metrics_mm = compute_metrics(mm_df)

    print("\nImage-only model:")
    print(f"  Accuracy: {metrics_img['accuracy']:.4f}")
    print(f"  ROC AUC: {metrics_img['roc_auc']:.4f}")
    print(f"  PR AUC: {metrics_img['pr_auc']:.4f}")
    print("  Classification report:")
    print(metrics_img["report"])
    print("  Confusion matrix:")
    print(metrics_img["confusion_matrix"])

    print("\nMultimodal model:")
    print(f"  Accuracy: {metrics_mm['accuracy']:.4f}")
    print(f"  ROC AUC: {metrics_mm['roc_auc']:.4f}")
    print(f"  PR AUC: {metrics_mm['pr_auc']:.4f}")
    print("  Classification report:")
    print(metrics_mm["report"])
    print("  Confusion matrix:")
    print(metrics_mm["confusion_matrix"])

    plot_bar(metrics_img, metrics_mm, FIG_OUT)
    print(f"\nSaved comparison figure to {FIG_OUT}")

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(
        [
            {"model_name": "image_only", "accuracy": metrics_img["accuracy"], "roc_auc": metrics_img["roc_auc"], "pr_auc": metrics_img["pr_auc"]},
            {"model_name": "multimodal", "accuracy": metrics_mm["accuracy"], "roc_auc": metrics_mm["roc_auc"], "pr_auc": metrics_mm["pr_auc"]},
        ]
    )
    summary_df.to_csv(METRICS_OUT, index=False)
    print(f"Saved metrics summary to {METRICS_OUT}")


if __name__ == "__main__":
    main()
