"""
Step 8: Train a multimodal classifier combining image features and clinical labels.
Input: image_features_per_sample.csv, patient_labels.csv
Output: models/multimodal_logreg.joblib, data/processed/multimodal_predictions.csv, ROC/PR plots.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


IMAGE_FEATURES_PATH = Path("data/processed/image_features_per_sample.csv")
PATIENT_LABELS_PATH = Path("data/processed/patient_labels.csv")
MODEL_OUT = Path("models/multimodal_logreg.joblib")
PRED_OUT = Path("data/processed/multimodal_predictions.csv")
ROC_FIG = Path("figures/multimodal_roc.png")
PR_FIG = Path("figures/multimodal_pr.png")


def plot_roc(y_true, y_score, out_path: Path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multimodal ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    return auc


def plot_pr(y_true, y_score, out_path: Path):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Multimodal PR Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    return ap


def main():
    # Load image features
    img_df = pd.read_csv(IMAGE_FEATURES_PATH)
    print(f"Loaded image features: {img_df.shape}")
    print("Columns head:", img_df.columns[:10].tolist())

    # Add tcga_prefix from sample_id
    img_df["tcga_prefix"] = img_df["sample_id"].astype(str).str.slice(0, 12)

    # Load clinical labels
    clin_df = pd.read_csv(PATIENT_LABELS_PATH)
    if "tcga_prefix" not in clin_df.columns and "tcga_id" in clin_df.columns:
        clin_df["tcga_prefix"] = clin_df["tcga_id"].astype(str).str.slice(0, 12)

    # Merge on tcga_prefix
    merged_df = img_df.merge(clin_df, on="tcga_prefix", how="left", suffixes=("", "_clin"))
    if merged_df.empty:
        print("Warning: merged dataframe is empty; proceeding with image features only.")

    # Build features
    image_cols = [c for c in merged_df.columns if c.startswith("feat_")]
    if not image_cols:
        raise ValueError("No image feature columns found (feat_*).")

    # Clinical feature prep
    clinical_features = []

    # One-hot encode stage_overall and tumor_grade if present
    for cat_col in ["stage_overall", "tumor_grade"]:
        if cat_col in merged_df.columns:
            dummies = pd.get_dummies(merged_df[cat_col], prefix=cat_col, drop_first=True, dummy_na=True)
            if dummies.shape[1] > 0:
                clinical_features.append(dummies)
        else:
            print(f"Warning: {cat_col} not found; skipping.")

    # Numeric clinical features
    for num_col in ["is_smoker", "drinks_alcohol"]:
        if num_col in merged_df.columns:
            clinical_features.append(merged_df[[num_col]].fillna(0))
        else:
            print(f"Warning: {num_col} not found; skipping.")

    if clinical_features:
        clin_mat = pd.concat(clinical_features, axis=1)
    else:
        clin_mat = pd.DataFrame(index=merged_df.index)

    print(f"Clinical feature columns added: {clin_mat.shape[1]}")

    X_image = merged_df[image_cols]
    X = pd.concat([X_image, clin_mat], axis=1).values
    y = merged_df["is_cancer_sample"].astype(int).values

    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print("Class balance:")
    print(pd.Series(y).value_counts())

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, merged_df, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",
    )
    clf.fit(X_train_scaled, y_train)

    y_proba = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save model
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler, "image_cols": image_cols}, MODEL_OUT)
    print(f"Saved model to {MODEL_OUT}")

    # Save predictions
    pred_df = pd.DataFrame(
        {
            "sample_id": df_test["sample_id"].values,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
    )
    pred_df.to_csv(PRED_OUT, index=False)
    print(f"Saved predictions to {PRED_OUT}")

    # Plots
    plot_roc(y_test, y_proba, ROC_FIG)
    plot_pr(y_test, y_proba, PR_FIG)
    print(f"Saved ROC to {ROC_FIG}")
    print(f"Saved PR to {PR_FIG}")


if __name__ == "__main__":
    main()
