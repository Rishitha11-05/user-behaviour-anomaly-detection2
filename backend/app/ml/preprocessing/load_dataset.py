"""
load_dataset.py  (Task 1.1)
---------------------------
Load features.csv from datasets/raw/ into a pandas DataFrame.

Folder layout:
    datasets/
    |-- raw/features.csv
    |-- preprocessing/   <- this file lives here
    |-- processed/

Run:  python load_dataset.py
"""
from pathlib import Path

import pandas as pd  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "data_sets"

def load_dataset(path=RAW_PATH) -> pd.DataFrame:
    """Read the CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"[load]       loaded {Path(path).name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    data = load_dataset()
    print(data.head()) # head method return first 5 rows of dataset 
