"""Unit tests for the ShipIntel data inspection module."""

import pandas as pd
import pytest

from src.data.inspection import inspect_csv


def test_inspect_csv_structure(tmp_path):
    """Verify dataset dimensions and column names."""

    file_path = tmp_path / "sample.csv"

    sample_data = pd.DataFrame(
        {
            "order_id": ["A", "B", "C"],
            "price": [100, 200, 300],
        }
    )

    sample_data.to_csv(file_path, index=False)

    result = inspect_csv(file_path)

    assert result["rows"] == 3
    assert result["columns"] == 2
    assert result["column_names"] == [
        "order_id",
        "price",
    ]


def test_duplicate_detection(tmp_path):
    """Verify that duplicate rows are detected."""

    file_path = tmp_path / "duplicates.csv"

    sample_data = pd.DataFrame(
        {
            "order_id": ["A", "B", "A"],
            "price": [100, 200, 100],
        }
    )

    sample_data.to_csv(file_path, index=False)

    result = inspect_csv(file_path)

    assert result["duplicate_rows"] == 1


def test_missing_value_detection(tmp_path):
    """Verify missing-value counts and percentages."""

    file_path = tmp_path / "missing.csv"

    sample_data = pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "price": [100, None],
        }
    )

    sample_data.to_csv(file_path, index=False)

    result = inspect_csv(file_path)

    assert result["missing_values"]["price"] == 1
    assert result["missing_percentages"]["price"] == 50.0


def test_missing_file(tmp_path):
    """Verify that a missing CSV raises an exception."""

    file_path = tmp_path / "nonexistent.csv"

    with pytest.raises(FileNotFoundError):
        inspect_csv(file_path)
