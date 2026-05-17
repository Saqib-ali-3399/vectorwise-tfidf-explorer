from pathlib import Path

import pandas as pd


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_text_dataset.csv"


def load_default_dataset() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_DATASET_PATH)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"text", "label"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    cleaned = df[["text", "label"]].copy()
    cleaned["text"] = cleaned["text"].fillna("").astype(str).str.strip()
    cleaned["label"] = cleaned["label"].fillna("").astype(str).str.strip()
    cleaned = cleaned[(cleaned["text"] != "") & (cleaned["label"] != "")]

    if cleaned.empty:
        raise ValueError("Dataset has no usable rows after removing empty text or label values.")

    if cleaned["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least two different labels.")

    return cleaned.reset_index(drop=True)
