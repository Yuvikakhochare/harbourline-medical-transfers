
import sys
from pathlib import Path

import pandas as pd


def inspect_dataset(file_path):
    path = Path(file_path)

    if not path.exists():
        print(f"File not found: {path}")
        return

    df = pd.read_csv(path)

    print("\n========== DATASET OVERVIEW ==========")
    print("File:", path.name)
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== FIRST 5 RECORDS ==========")
    print(df.head())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE RECORDS ==========")
    print("Duplicate rows:", df.duplicated().sum())

    print("\n========== NUMERICAL SUMMARY ==========")
    print(df.describe())

    print("\n========== CATEGORICAL SUMMARY ==========")
    print(df.describe(include="object"))

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python scripts/inspect_dataset.py data/raw/filename.csv")
    else:
        inspect_dataset(sys.argv[1])
