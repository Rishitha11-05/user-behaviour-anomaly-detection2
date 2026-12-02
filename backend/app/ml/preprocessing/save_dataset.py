"""
save_dataset.py  (Task 1.3)
---------------------------
Save the cleaned data into datasets/processed/.

Running this file runs the whole pipeline: load -> clean -> save.

Run:  python save_dataset.py
"""
from pathlib import Path

import pandas as pd

from clean_dataset import preprocess_data
from load_dataset import load_dataset

DATASETS_DIR = Path(__file__).resolve().parents[4] / "data_sets"   # .../datasets
PROCESSED_PATH = DATASETS_DIR / "processed" / "features_processed.csv"


def save_processed_dataset(df: pd.DataFrame, path=PROCESSED_PATH) -> Path:
    """Write the cleaned DataFrame to datasets/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[save]       saved cleaned data to {path}")
    return path


if __name__ == "__main__":
    data = load_dataset()
    data = preprocess_data(data)
    save_processed_dataset(data)