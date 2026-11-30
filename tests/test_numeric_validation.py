"""Unit tests for numeric data validation."""

import pandas as pd

from src.data.numeric_validation import validate_numeric


def test_valid_numeric_values():
    """Verify that valid numerical values pass."""

    series = pd.Series(["10", "20", "30"])

    rule = {
        "min": 0,
        "allow_missing": False,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "passed"
    assert result["invalid_rows"] == 0
    assert result["observed_min"] == 10.0
    assert result["observed_max"] == 30.0


def test_minimum_and_maximum_constraints():
    """Verify detection of out-of-range values."""

    series = pd.Series([0, 1, 5, 6])

    rule = {
        "min": 1,
        "max": 5,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "failed"
    assert result["below_min_rows"] == 1
    assert result["above_max_rows"] == 1
    assert result["invalid_rows"] == 2


def test_non_numeric_values():
    """Verify detection of invalid numerical strings."""

    series = pd.Series(["100", "invalid", "200"])

    result = validate_numeric(series, {"min": 0})

    assert result["status"] == "failed"
    assert result["non_numeric_rows"] == 1
    assert result["invalid_rows"] == 1


def test_missing_values_allowed():
    """Verify that permitted missing values do not fail."""

    series = pd.Series([100, None, 200])

    rule = {
        "min": 0,
        "allow_missing": True,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "passed"
    assert result["missing_rows"] == 1
    assert result["invalid_rows"] == 0


def test_missing_values_disallowed():
    """Verify detection of prohibited missing values."""

    series = pd.Series(["100", None, "   "])

    rule = {
        "min": 0,
        "allow_missing": False,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "failed"
    assert result["missing_rows"] == 2
    assert result["disallowed_missing_rows"] == 2
    assert result["invalid_rows"] == 2


def test_integer_constraint():
    """Verify detection of fractional values."""

    series = pd.Series([1, 2, 2.5, 4])

    rule = {
        "min": 1,
        "integer": True,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "failed"
    assert result["non_integer_rows"] == 1


def test_zero_value_warning():
    """Verify that suspicious zero values produce warnings."""

    series = pd.Series([100, 0, 200])

    rule = {
        "min": 0,
        "warn_on_zero": True,
    }

    result = validate_numeric(series, rule)

    assert result["status"] == "warning"
    assert result["passed"] is True
    assert result["zero_warning_rows"] == 1
    assert result["invalid_rows"] == 0


def test_infinite_values():
    """Verify detection of infinite numerical values."""

    series = pd.Series([10, float("inf"), float("-inf")])

    result = validate_numeric(series, {"min": 0})

    assert result["status"] == "failed"
    assert result["non_finite_rows"] == 2
    assert result["invalid_rows"] == 2


def test_overlapping_violations():
    """Verify that invalid rows are not counted twice."""

    series = pd.Series([-2.5, 3])

    rule = {
        "min": 1,
        "integer": True,
    }

    result = validate_numeric(series, rule)

    assert result["below_min_rows"] == 1
    assert result["non_integer_rows"] == 1
    assert result["invalid_rows"] == 1
