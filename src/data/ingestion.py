"""Reusable ingestion utilities for raw Olist datasets."""

from pathlib import Path

import pandas as pd


def load_table(
    table_name: str,
    schemas: dict,
    raw_data_dir: Path,
) -> pd.DataFrame:
    """Load a configured raw dataset and verify its structure."""

    if table_name not in schemas:
        raise KeyError(f"Unknown dataset: {table_name}")

    specification = schemas[table_name]

    file_path = raw_data_dir / specification["filename"]

    if not file_path.is_file():
        raise FileNotFoundError(f"Required dataset not found: {file_path}")

    df = pd.read_csv(
        file_path,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )

    missing_columns = [
        column
        for column in specification["required_columns"]
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset '{table_name}' is missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError(f"Dataset '{table_name}' contains no records.")

    return df
