"""Unit tests for foreign-key relationship validation."""

import pandas as pd

from src.data.relationships import validate_foreign_key


def test_valid_foreign_key():
    """Verify that valid references pass."""

    child = pd.Series(["A", "B", "A"])
    parent = pd.Series(["A", "B", "C"])

    result = validate_foreign_key(child, parent)

    assert result["passed"] is True
    assert result["matched_rows"] == 3
    assert result["orphan_rows"] == 0


def test_orphan_foreign_key():
    """Verify that unmatched references are detected."""

    child = pd.Series(["A", "B", "X"])
    parent = pd.Series(["A", "B"])

    result = validate_foreign_key(child, parent)

    assert result["passed"] is False
    assert result["orphan_rows"] == 1
    assert result["matched_rows"] == 2


def test_missing_foreign_key():
    """Verify that null and blank references are detected."""

    child = pd.Series(["A", None, "   "])
    parent = pd.Series(["A", "B"])

    result = validate_foreign_key(child, parent)

    assert result["passed"] is False
    assert result["missing_key_rows"] == 2
    assert result["orphan_rows"] == 0


def test_repeated_child_keys():
    """Verify that repeated foreign keys are permitted."""

    child = pd.Series(["A", "A", "A"])
    parent = pd.Series(["A", "B"])

    result = validate_foreign_key(child, parent)

    assert result["passed"] is True
    assert result["matched_rows"] == 3


def test_duplicate_parent_keys():
    """Verify detection of ambiguous parent keys."""

    child = pd.Series(["A"])
    parent = pd.Series(["A", "A"])

    result = validate_foreign_key(child, parent)

    assert result["passed"] is False
    assert result["parent_duplicate_rows"] == 1


def test_empty_parent_table():
    """Verify that references to an empty parent fail."""

    child = pd.Series(["A", "B"])
    parent = pd.Series([], dtype="string")

    result = validate_foreign_key(child, parent)

    assert result["passed"] is False
    assert result["orphan_rows"] == 2
