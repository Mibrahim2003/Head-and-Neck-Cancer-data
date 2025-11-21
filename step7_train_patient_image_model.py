"""
Step 7: Train and evaluate a patient-level classifier using image features.
Reads data/processed/image_features_per_sample.csv and trains a logistic regression
to predict is_cancer_sample. Saves model and validation predictions.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES_PATH = Path("data/processed/image_features_per_sample.csv")
MODEL_PATH = Path("models/patient_image_logreg.joblib")
PRED_PATH = Path("data/processed/patient_image_predictions.csv")


def load_features():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Features file not found: {FEATURES_PATH}")
    df = pd.read_csv(FEATURES_PATH)
    required = ["sample_id", "is_cancer_sample"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    return df


def build_X_y(df: pd.DataFrame):
    drop_cols = ["sample_id", "is_cancer_sample", "stage_overall"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols].values
    y = df["is_cancer_sample"].values
    return X, y, feature_cols


def main():
    df = load_features()
    X, y, feature_cols = build_X_y(df)

    print(f"Samples: {len(y)}")
    print(f"Feature dim: {X.shape[1]}")
    print("Class balance:")
    print(pd.Series(y).value_counts())

    X_train, X_val, y_train, y_val, df_train, df_val = train_test_split(
        X, y, df, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = LogisticRegression(
        solver="liblinear",
        max_iter=1000,
        class_weight="balanced",
    )
    model.fit(X_train_scaled, y_train)

    val_probs = model.predict_proba(X_val_scaled)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)

    acc = accuracy_score(y_val, val_preds)
    roc_auc = roc_auc_score(y_val, val_probs)
    pr_auc = average_precision_score(y_val, val_probs)

    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print("Classification report:")
    print(classification_report(y_val, val_preds, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, val_preds))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "feature_cols": feature_cols}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    pred_df = pd.DataFrame(
        {
            "sample_id": df_val["sample_id"].values,
            "is_cancer_sample": y_val,
            "prob_cancer": val_probs,
            "pred_label": val_preds,
        }
    )
    PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(PRED_PATH, index=False)
    print(f"Saved predictions to {PRED_PATH}")


if __name__ == "__main__":
    main()
