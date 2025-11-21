"""
Initial data setup and exploration script.
Runs end-to-end once TXT_DIR and SVS_DIR point to your local folders.
"""

import os
import re
import glob
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np


# Pandas configuration: show plenty of rows/cols for quick inspection.
pd.set_option("display.max_columns", 200)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 240)

# ### IMPORTANT: Change TXT_DIR and SVS_DIR to point to your local folders.
TXT_DIR = Path("C:\Users\ibrah\Desktop\Hackathon\FinalNeoHacksTextSet")  # user: update this
SVS_DIR = Path("C:\Users\ibrah\Desktop\Hackathon\WSI")  # user: update this

# Basic folder structure
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
NOTEBOOKS_DIR = Path("notebooks")
for _dir in [RAW_DIR, PROCESSED_DIR, NOTEBOOKS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


def load_table(file_path: Path) -> pd.DataFrame:
    """
    Load a delimited text table with best-effort separator detection.
    Tries tab first, then comma. Returns an empty DataFrame on failure.
    """
    print(f"\nLoading table: {file_path}")
    if not file_path.exists():
        print(f"  !! File not found: {file_path}")
        return pd.DataFrame()

    seps = ["\t", ","]
    last_exception: Optional[Exception] = None
    df = pd.DataFrame()

    for sep in seps:
        try:
            candidate = pd.read_csv(file_path, sep=sep)
            if candidate.shape[1] == 1 and sep == "\t":
                # Likely wrong separator; try next.
                print("  Detected single column with tab separator, retrying with comma...")
                continue
            df = candidate
            break
        except Exception as exc:  # pragma: no cover - defensive logging
            last_exception = exc
            print(f"  Failed with sep='{sep}': {exc}")
            continue

    if df.empty and last_exception:
        print(f"  !! Could not load {file_path.name}. Last error: {last_exception}")
        return pd.DataFrame()
    if df.empty:
        print(f"  !! Loaded empty DataFrame from {file_path.name}")
        return pd.DataFrame()

    print(f"  Loaded '{file_path.name}' with shape {df.shape}")
    print(f"  First 5 columns: {list(df.columns[:5])}")
    print("  Preview (first 3 rows):")
    print(df.head(3))
    return df


def guess_id_columns(df: pd.DataFrame) -> List[str]:
    id_cols: List[str] = []
    patterns = ["patient", "case", "sample", "submitter", "barcode", "bcr", "slide"]
    for col in df.columns:
        lower = col.lower()
        if any(pat in lower for pat in patterns):
            id_cols.append(col)
    return id_cols


def choose_main_id_column(df: pd.DataFrame) -> Optional[str]:
    """
    Pick a primary identifier column for a table, prioritizing patient/case fields.
    """
    candidate_cols = guess_id_columns(df)
    if not candidate_cols:
        return None
    for col in candidate_cols:
        lower = col.lower()
        if "patient" in lower or "case" in lower:
            return col
    return candidate_cols[0]


def build_patient_index(
    tables: Dict[str, pd.DataFrame], id_column_map: Dict[str, Optional[str]]
) -> pd.DataFrame:
    patients_by_table: Dict[str, pd.Series] = {}
    for table_name, df in tables.items():
        id_col = id_column_map.get(table_name)
        if not id_col:
            print(f"[patient index] No ID column for table '{table_name}'")
            continue
        if df.empty:
            print(f"[patient index] Table '{table_name}' is empty; skipping.")
            continue
        if id_col not in df.columns:
            print(f"[patient index] Column '{id_col}' missing from '{table_name}'; skipping.")
            continue
        ids = (
            df[id_col]
            .astype(str)
            .str.strip()
            .replace({"": np.nan})
            .dropna()
            .unique()
        )
        patients_by_table[table_name] = pd.Series(ids, name="id")

    all_ids = pd.Index([])
    for series in patients_by_table.values():
        all_ids = all_ids.union(pd.Index(series))
    patient_index = pd.DataFrame({"patient_id_raw": all_ids})

    for table_name, series in patients_by_table.items():
        present_ids = set(series)
        patient_index[f"has_{table_name}"] = patient_index["patient_id_raw"].isin(present_ids)

    print("\nPatient index preview:")
    print(patient_index.head())
    for col in patient_index.columns:
        if col.startswith("has_"):
            print(f"  {col}: {patient_index[col].sum()} patients")

    output_path = PROCESSED_DIR / "patient_index_raw.csv"
    patient_index.to_csv(output_path, index=False)
    print(f"Saved patient index to {output_path}")
    return patient_index


def explore_label_candidates(tables: Dict[str, pd.DataFrame]) -> None:
    label_patterns = [
        "diagnosis",
        "tumor",
        "cancer",
        "stage",
        "smoking",
        "smoker",
        "alcohol",
        "drinker",
        "exposure",
        "risk",
    ]
    output_file = PROCESSED_DIR / "label_candidates.txt"
    lines: List[str] = []

    print("\nExploring potential label columns...")
    for table_name, df in tables.items():
        lines.append(f"\n==== {table_name} ====\n")
        print(f"Table: {table_name}")
        if df.empty:
            lines.append("Table is empty.\n")
            print("  Empty table; skipping.")
            continue
        matching_cols = [
            col for col in df.columns if any(pat in col.lower() for pat in label_patterns)
        ]
        if not matching_cols:
            lines.append("No label-like columns found.\n")
            print("  No candidate columns found.")
            continue

        for col in matching_cols:
            lines.append(f"Column: {col}\n")
            counts = df[col].value_counts(dropna=False).head(10)
            lines.append(counts.to_string())
            lines.append("\n\n")
            print(f"  Candidate column: {col}")
            print(counts)

    output_file.write_text("".join(lines))
    print(f"Label candidates saved to {output_file}")


def extract_tcga_prefix(filename: str) -> Optional[str]:
    match = re.match(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", filename)
    return match.group(1) if match else None


def index_slides(svs_dir: Path) -> pd.DataFrame:
    print("\nIndexing SVS slides...")
    if not svs_dir.exists():
        print(f"  !! SVS directory does not exist: {svs_dir}")
        return pd.DataFrame(columns=["svs_path", "svs_filename", "tcga_prefix"])

    svs_paths = sorted(Path(p) for p in glob.glob(str(svs_dir / "*.svs")))
    data = []
    for path in svs_paths:
        prefix = extract_tcga_prefix(path.name)
        data.append(
            {
                "svs_path": str(path.resolve()),
                "svs_filename": path.name,
                "tcga_prefix": prefix,
            }
        )
    slides_df = pd.DataFrame(data)

    print(f"  Found {len(slides_df)} slides.")
    print(slides_df.head())
    print("  Unique tcga_prefix counts:")
    print(slides_df["tcga_prefix"].value_counts(dropna=False))

    output_path = PROCESSED_DIR / "slides_index_raw.csv"
    slides_df.to_csv(output_path, index=False)
    print(f"Saved slides index to {output_path}")
    return slides_df


def main() -> None:
    print(f"Using TXT_DIR={TXT_DIR.resolve()}")
    print(f"Using SVS_DIR={SVS_DIR.resolve()}")

    base_tables = [
        "clinical",
        "exposure",
        "follow_up",
        "methylation",
        "mutations",
        "pathology_detail",
        "transcriptomics",
    ]

    tables: Dict[str, pd.DataFrame] = {}
    for name in base_tables:
        path = TXT_DIR / f"{name}.txt"
        tables[name] = load_table(path)

    print("\nTables loaded (rows, cols):")
    for name, df in tables.items():
        print(f"  {name}: {df.shape}")

    id_column_map: Dict[str, Optional[str]] = {}
    print("\nGuessing ID columns...")
    for name, df in tables.items():
        guessed = guess_id_columns(df)
        chosen = choose_main_id_column(df)
        id_column_map[name] = chosen
        print(f"Table: {name}")
        print(f"  Guessed ID columns: {guessed}")
        if guessed:
            print(f"  Example values:\n{df[guessed].head(3)}")
        print(f"  Chosen ID column: {chosen}")

    print("\nID column map:")
    for name, col in id_column_map.items():
        print(f"  {name}: {col}")

    patient_index = build_patient_index(tables, id_column_map)

    explore_label_candidates(tables)

    slides_df = index_slides(SVS_DIR)

    print("\nFinal summary:")
    print(f"  Patients (raw IDs): {len(patient_index)}")
    for col in patient_index.columns:
        if col.startswith("has_"):
            print(f"  {col}: {patient_index[col].sum()} patients")

    print(f"  Slides: {len(slides_df)}")
    unique_prefixes = slides_df["tcga_prefix"].nunique(dropna=True) if not slides_df.empty else 0
    print(f"  Unique tcga_prefix entries: {unique_prefixes}")
    print(f"  Patient index saved to: {PROCESSED_DIR / 'patient_index_raw.csv'}")
    print(f"  Slides index saved to: {PROCESSED_DIR / 'slides_index_raw.csv'}")
    print(f"  Label candidates saved to: {PROCESSED_DIR / 'label_candidates.txt'}")


if __name__ == "__main__":
    main()
