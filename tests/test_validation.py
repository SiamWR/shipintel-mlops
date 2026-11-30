"""Unit tests for ShipIntel structural data validation."""

import pandas as pd

from src.data.validation import (
    validate_columns,
    validate_dataset,
    validate_primary_key,
)


def test_valid_columns():
    """Verify that complete schemas pass validation."""

    df = pd.DataFrame(
        {
            "order_id": ["O001"],
            "price": [100],
        }
    )

    result = validate_columns(
        df,
        ["order_id", "price"],
    )

    assert result["passed"] is True
    assert result["missing_columns"] == []


def test_missing_required_column():
    """Verify detection of missing required columns."""

    df = pd.DataFrame(
        {
            "order_id": ["O001"],
        }
    )

    result = validate_columns(
        df,
        ["order_id", "price"],
    )

    assert result["passed"] is False
    assert result["missing_columns"] == ["price"]


def test_valid_primary_key():
    """Verify that unique primary keys pass."""

    df = pd.DataFrame(
        {
            "order_id": ["O001", "O002"],
        }
    )

    result = validate_primary_key(
        df,
        ["order_id"],
    )

    assert result["status"] == "passed"


def test_duplicate_primary_key():
    """Verify detection of duplicate identifiers."""

    df = pd.DataFrame(
        {
            "order_id": ["O001", "O001"],
            "price": [100, 200],
        }
    )

    result = validate_primary_key(
        df,
        ["order_id"],
    )

    assert result["status"] == "failed"
    assert result["duplicate_key_rows"] == 1


def test_missing_and_blank_primary_keys():
    """Verify detection of null and blank identifiers."""

    df = pd.DataFrame(
        {
            "order_id": ["O001", None, "   "],
        }
    )

    result = validate_primary_key(
        df,
        ["order_id"],
    )

    assert result["status"] == "failed"
    assert result["missing_key_rows"] == 2


def test_composite_primary_key():
    """Verify uniqueness across multiple key columns."""

    df = pd.DataFrame(
        {
            "order_id": ["O001", "O001", "O002"],
            "order_item_id": [1, 2, 1],
        }
    )

    result = validate_primary_key(
        df,
        ["order_id", "order_item_id"],
    )

    assert result["status"] == "passed"


def test_duplicate_composite_primary_key():
    """Verify detection of repeated composite keys."""

    df = pd.DataFrame(
        {
            "order_id": ["O001", "O001"],
            "order_item_id": [1, 1],
        }
    )

    result = validate_primary_key(
        df,
        ["order_id", "order_item_id"],
    )

    assert result["status"] == "failed"
    assert result["duplicate_key_rows"] == 1


def test_primary_key_not_configured():
    """Verify intentional skipping of key validation."""

    df = pd.DataFrame(
        {
            "zip_prefix": ["12345", "12345"],
        }
    )

    result = validate_primary_key(df, [])

    assert result["status"] == "skipped"


def test_empty_dataset():
    """Verify that an empty dataset fails validation."""

    df = pd.DataFrame(columns=["order_id"])

    specification = {
        "required_columns": ["order_id"],
        "primary_key": ["order_id"],
    }

    result = validate_dataset(df, specification)

    assert result["passed"] is False
    assert result["empty_dataset"] is True
