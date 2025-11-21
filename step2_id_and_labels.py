"""
Step 2: ID harmonization + label construction.
Uses Step 1 outputs and enforces uniqueness for patient and sample labels.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd


# Base paths (user may adjust if needed)
BASE_DIR = Path("c:/Users/ibrah/Desktop/Hackathon")  # user: adjust if needed
TXT_DIR = BASE_DIR / "FinalNeoHacksTextSet"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_table(file_path: Path) -> pd.DataFrame:
    """
    Robust loader for tab- or comma-separated tables.
    """
    print(f"\nLoading table: {file_path}")
    if not file_path.exists():
        print(f"  !! File not found: {file_path}")
        return pd.DataFrame()
    seps = ["\t", ","]
    last_exc = None
    for sep in seps:
        try:
            df = pd.read_csv(file_path, sep=sep)
            if df.shape[1] == 1 and sep == "\t":
                print("  Detected single column with tab separator, retrying with comma...")
                continue
            print(f"  Loaded '{file_path.name}' with shape {df.shape}")
            print(f"  First 5 columns: {list(df.columns[:5])}")
            print("  Preview (first 3 rows):")
            print(df.head(3))
            return df
        except Exception as exc:  # pragma: no cover
            last_exc = exc
            print(f"  Failed with sep='{sep}': {exc}")
    print(f"  !! Could not load {file_path.name}. Last error: {last_exc}")
    return pd.DataFrame()


def find_column(df: pd.DataFrame, pattern: str) -> str | None:
    pat = pattern.lower()
    for col in df.columns:
        if pat in col.lower():
            return col
    print(f"  !! Column containing '{pattern}' not found.")
    return None


def parse_tcga_from_col(col_name: str):
    tcga_prefix_pattern = re.compile(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")
    sample_type_pattern = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})")
    prefix = None
    sample_type = None
    m_prefix = tcga_prefix_pattern.search(col_name)
    if m_prefix:
        prefix = m_prefix.group(1)
    m_type = sample_type_pattern.search(col_name)
    if m_type:
        sample_type = m_type.group(1)
    return prefix, sample_type


def build_omics_sample_index(df: pd.DataFrame, modality_name: str) -> pd.DataFrame:
    if df.empty:
        print(f"  !! {modality_name} table empty; returning empty sample index.")
        return pd.DataFrame(columns=["modality", "sample_id", "tcga_prefix", "sample_type_code"])
    gene_col = df.columns[0]
    sample_cols = df.columns[1:]
    print(f"  Building {modality_name} sample index (gene column: {gene_col})")
    records = []
    for col in sample_cols:
        prefix, stype = parse_tcga_from_col(str(col))
        records.append(
            {"modality": modality_name, "sample_id": col, "tcga_prefix": prefix, "sample_type_code": stype}
        )
    out = pd.DataFrame(records)
    before = len(out)
    out = out[~out["tcga_prefix"].isna()].copy()
    dropped = before - len(out)
    if dropped:
        print(f"  Dropped {dropped} columns without tcga_prefix from {modality_name}.")
    return out


def normalize_stage(value: str):
    if not isinstance(value, str):
        return np.nan
    v = value.strip()
    if not v or v in ("--", "Not Reported"):
        return np.nan
    v_up = v.upper().replace("STAGE", "").strip()
    # Check longer prefixes first so IVA/IVB map to IV.
    mapping_ordered = [("IV", "IV"), ("III", "III"), ("II", "II"), ("I", "I")]
    for key, val in mapping_ordered:
        if v_up.startswith(key):
            return val
    return np.nan


def stage_rank(stage: str) -> int:
    order = {"I": 1, "II": 2, "III": 3, "IV": 4}
    return order.get(stage, -1)


def build_patient_stage(clinical: pd.DataFrame, case_id_col: str, submitter_col: str) -> pd.DataFrame:
    path_col = find_column(clinical, "diagnoses.ajcc_pathologic_stage")
    clin_col = find_column(clinical, "diagnoses.ajcc_clinical_stage")
    cols = [c for c in [case_id_col, submitter_col, path_col, clin_col] if c]
    if not cols:
        return pd.DataFrame(columns=["patient_id_raw", "stage_overall"])
    df = clinical[cols].copy()
    for c in [path_col, clin_col]:
        if c in df.columns:
            df[c] = df[c].apply(normalize_stage)
    df["stage_overall"] = df[[path_col, clin_col]].bfill(axis=1).iloc[:, 0]
    df["stage_rank"] = df["stage_overall"].apply(stage_rank)
    df = df.sort_values("stage_rank", ascending=False)
    df = df.drop_duplicates(subset=[case_id_col], keep="first")
    return df.rename(columns={case_id_col: "patient_id_raw"})[["patient_id_raw", "stage_overall"]]


def build_patient_grade(clinical: pd.DataFrame, case_id_col: str, submitter_col: str) -> pd.DataFrame:
    grade_col = find_column(clinical, "diagnoses.tumor_grade")
    if not grade_col:
        return pd.DataFrame(columns=["patient_id_raw", "tumor_grade"])
    tmp = clinical[[case_id_col, grade_col]].copy()
    tmp[grade_col] = tmp[grade_col].replace({"--": np.nan})
    if tmp[grade_col].dropna().empty:
        return pd.DataFrame(columns=["patient_id_raw", "tumor_grade"])
    agg = (
        tmp.dropna(subset=[grade_col])
        .groupby(case_id_col)[grade_col]
        .agg(lambda s: s.value_counts().index[0] if not s.empty else np.nan)
        .reset_index()
        .rename(columns={case_id_col: "patient_id_raw", grade_col: "tumor_grade"})
    )
    return agg


def build_patient_smoking(exposure: pd.DataFrame, case_id_col: str) -> pd.DataFrame:
    smoking_col = find_column(exposure, "tobacco_smoking_status")
    if not smoking_col:
        return pd.DataFrame(columns=["patient_id_raw", "is_smoker"])

    def map_smoking(status: str):
        if not isinstance(status, str):
            return np.nan
        s = status.strip()
        if s in [
            "Current Smoker",
            "Current Reformed Smoker for < or = 15 yrs",
            "Current Reformed Smoker for > 15 yrs",
        ]:
            return 1
        if s == "Lifelong Non-Smoker":
            return 0
        if s in ("--", "Not Reported", ""):
            return np.nan
        return np.nan

    tmp = exposure[[case_id_col, smoking_col]].copy()
    tmp["is_smoker"] = tmp[smoking_col].apply(map_smoking)
    agg = (
        tmp.groupby(case_id_col)["is_smoker"]
        .apply(lambda s: s.dropna().max() if not s.dropna().empty else np.nan)
        .reset_index()
        .rename(columns={case_id_col: "patient_id_raw"})
    )
    return agg


def build_patient_alcohol(exposure: pd.DataFrame, case_id_col: str) -> pd.DataFrame:
    hist_col = find_column(exposure, "alcohol_history")
    days_col = find_column(exposure, "alcohol_days_per_week")
    if not hist_col and not days_col:
        return pd.DataFrame(columns=["patient_id_raw", "drinks_alcohol"])
    cols = [case_id_col]
    if hist_col:
        cols.append(hist_col)
    if days_col:
        cols.append(days_col)
    tmp = exposure[cols].copy()
    if hist_col not in tmp.columns:
        tmp[hist_col] = ""
    if days_col not in tmp.columns:
        tmp[days_col] = np.nan

    def map_alcohol(hist, days):
        hist = hist.strip() if isinstance(hist, str) else ""
        try:
            days = float(days)
        except Exception:
            days = np.nan
        if hist == "Yes" or (pd.notna(days) and days > 0):
            return 1
        if hist == "No":
            return 0
        return np.nan

    tmp["drinks_alcohol"] = [map_alcohol(h, d) for h, d in zip(tmp[hist_col], tmp[days_col])]
    agg = (
        tmp.groupby(case_id_col)["drinks_alcohol"]
        .apply(lambda s: s.dropna().max() if not s.dropna().empty else np.nan)
        .reset_index()
        .rename(columns={case_id_col: "patient_id_raw"})
    )
    return agg


def main():
    # Load raw tables
    clinical = load_table(TXT_DIR / "clinical.txt")
    exposure = load_table(TXT_DIR / "exposure.txt")
    methylation = load_table(TXT_DIR / "methylation.txt")
    transcriptomics = load_table(TXT_DIR / "transcriptomics.txt")
    slides_index = pd.read_csv(PROCESSED_DIR / "slides_index_raw.csv")

    # Base patient index
    patient_index_base = pd.read_csv(PROCESSED_DIR / "patient_index_with_tcga.csv")
    patient_index_base["patient_id_raw"] = patient_index_base["patient_id_raw"].astype(str).str.strip()

    # Detect ID columns in clinical/exposure
    case_id_col = find_column(clinical, "cases.case_id") or find_column(clinical, "case_id")
    submitter_col = find_column(clinical, "cases.submitter_id") or find_column(clinical, "submitter_id")

    # Patient-level summaries
    stage_df = build_patient_stage(clinical, case_id_col, submitter_col)
    grade_df = build_patient_grade(clinical, case_id_col, submitter_col)
    smoke_df = build_patient_smoking(exposure, case_id_col)
    alcohol_df = build_patient_alcohol(exposure, case_id_col)

    patient_labels = patient_index_base.copy()
    for df_merge in [stage_df, grade_df, smoke_df, alcohol_df]:
        if not df_merge.empty:
            patient_labels = patient_labels.merge(df_merge, on="patient_id_raw", how="left")

    # Enforce uniqueness
    assert patient_labels["patient_id_raw"].nunique() == len(patient_labels), "Duplicate patients found."
    assert len(patient_labels) == 82, "Expected 82 patients."

    patient_labels.to_csv(PROCESSED_DIR / "patient_labels.csv", index=False)
    print("\nPatient label distributions:")
    for col in ["stage_overall", "tumor_grade", "is_smoker", "drinks_alcohol"]:
        if col in patient_labels.columns:
            print(f"{col} value counts:")
            print(patient_labels[col].value_counts(dropna=False))

    # Omics sample index (rebuild for script completeness)
    methyl_samples = build_omics_sample_index(methylation, "methylation")
    tx_samples = build_omics_sample_index(transcriptomics, "transcriptomics")
    omics_samples = pd.concat([methyl_samples, tx_samples], ignore_index=True)
    SAMPLE_TYPE_MAP = {"01": "Primary Tumor", "11": "Solid Tissue Normal"}
    omics_samples["sample_type"] = omics_samples["sample_type_code"].map(SAMPLE_TYPE_MAP).fillna("Unknown")
    omics_samples.to_csv(PROCESSED_DIR / "omics_samples_index.csv", index=False)

    # Sample-level labels
    omics_samples["is_cancer_sample"] = omics_samples["sample_type_code"].apply(
        lambda st: 1 if str(st).startswith("01") else 0 if str(st).startswith("11") else np.nan
    )
    sample_labels = omics_samples.merge(
        patient_labels[
            ["tcga_id", "stage_overall", "tumor_grade", "is_smoker", "drinks_alcohol"]
        ],
        left_on="tcga_prefix",
        right_on="tcga_id",
        how="left",
    )
    assert sample_labels["sample_id"].nunique() == len(sample_labels), "Duplicate samples found."
    assert len(sample_labels) == 188, "Expected 188 samples."
    sample_labels.to_csv(PROCESSED_DIR / "omics_sample_labels.csv", index=False)
    print("\nSample-level stats:")
    print("is_cancer_sample counts:")
    print(sample_labels["is_cancer_sample"].value_counts(dropna=False))
    print("stage_overall counts:")
    print(sample_labels["stage_overall"].value_counts(dropna=False))

    # Optional mutations parsing
    print("\nAttempting to parse mutations.txt (optional)...")
    mut_path = TXT_DIR / "mutations.txt"
    if mut_path.exists():
        try:
            mutations = pd.read_table(
                mut_path, sep="\t", engine="python", encoding="latin1", on_bad_lines="skip"
            )
            print("  Loaded mutations.txt with shape:", mutations.shape)
            mutations.to_csv(PROCESSED_DIR / "mutations_parsed.csv", index=False)
        except Exception as e:
            print("  Warning: could not parse mutations.txt; skipping. Error:", e)
    else:
        print("  mutations.txt not found; skipping.")

    # Final summary
    print("\nFinal summary:")
    print(f"  Patients in patient_index_with_tcga: {len(patient_index_base)}")
    print(f"  Patients in patient_labels: {len(patient_labels)}")
    print(f"  Omics samples in omics_samples_index: {len(omics_samples)}")
    print(f"  Omics samples in omics_sample_labels: {len(sample_labels)}")
    print(f"  Patient labels path: {PROCESSED_DIR / 'patient_labels.csv'}")
    print(f"  Sample labels path: {PROCESSED_DIR / 'omics_sample_labels.csv'}")


if __name__ == "__main__":
    main()
