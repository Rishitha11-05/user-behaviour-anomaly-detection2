"""
clean_dataset.py  (Task 1.2)
----------------------------
Data preprocessing: remove missing values and duplicate rows.

Run:  python clean_dataset.py
"""
import pandas as pd

from  load_dataset import load_dataset


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with missing values, then remove duplicate rows."""
    rows_before = len(df)

    missing = int(df.isna().sum().sum())
    df = df.dropna()
    print(f"[preprocess] missing values found: {missing:,} -> rows left: {len(df):,}")

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()
    print(f"[preprocess] duplicate rows found: {duplicates:,} -> rows left: {len(df):,}")

    df = df.reset_index(drop=True)
    print(f"[preprocess] removed {rows_before - len(df):,} rows in total")
    return df


if __name__ == "__main__":
    cleaned = preprocess_data(load_dataset())
    print(cleaned.shape)