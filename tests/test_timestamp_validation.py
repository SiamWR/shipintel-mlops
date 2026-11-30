"""Unit tests for timestamp and chronology validation."""

import pandas as pd

from src.data.timestamp_validation import (
    validate_chronology,
    validate_timestamp,
)


def test_valid_timestamps():
    """Verify that valid timestamps are parsed."""

    series = pd.Series(
        [
            "2018-01-01 10:00:00",
            "2018-01-02 12:30:00",
        ]
    )

    parsed, result = validate_timestamp(series)

    assert result["status"] == "passed"
    assert result["valid_rows"] == 2
    assert result["invalid_rows"] == 0
    assert parsed.notna().all()


def test_invalid_timestamps():
    """Verify detection of malformed and impossible dates."""

    series = pd.Series(
        [
            "2018-01-01 10:00:00",
            "invalid_date",
            "2018-02-30 10:00:00",
            "2018/01/01 10:00:00",
        ]
    )

    _, result = validate_timestamp(series)

    assert result["status"] == "failed"
    assert result["invalid_format_rows"] == 3
    assert result["invalid_rows"] == 3


def test_missing_timestamps_allowed():
    """Verify that permitted missing values pass."""

    series = pd.Series(
        [
            "2018-01-01 10:00:00",
            None,
            "",
        ]
    )

    _, result = validate_timestamp(
        series,
        allow_missing=True,
    )

    assert result["status"] == "passed"
    assert result["missing_rows"] == 2
    assert result["invalid_rows"] == 0


def test_missing_timestamps_disallowed():
    """Verify that mandatory missing timestamps fail."""

    series = pd.Series(
        [
            "2018-01-01 10:00:00",
            None,
        ]
    )

    _, result = validate_timestamp(
        series,
        allow_missing=False,
    )

    assert result["status"] == "failed"
    assert result["disallowed_missing_rows"] == 1
    assert result["invalid_rows"] == 1


def test_valid_chronology():
    """Verify valid chronological relationships."""

    earlier = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01",
                "2018-01-02",
            ]
        )
    )

    later = pd.Series(
        pd.to_datetime(
            [
                "2018-01-02",
                "2018-01-03",
            ]
        )
    )

    result = validate_chronology(earlier, later)

    assert result["status"] == "passed"
    assert result["violation_rows"] == 0
    assert result["comparable_rows"] == 2


def test_chronological_violation():
    """Verify detection of reversed event order."""

    earlier = pd.Series(
        pd.to_datetime(
            [
                "2018-01-03",
            ]
        )
    )

    later = pd.Series(
        pd.to_datetime(
            [
                "2018-01-02",
            ]
        )
    )

    result = validate_chronology(earlier, later)

    assert result["status"] == "warning"
    assert result["violation_rows"] == 1


def test_chronology_with_missing_values():
    """Verify that incomplete comparisons are skipped."""

    earlier = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01",
                None,
            ]
        )
    )

    later = pd.Series(
        pd.to_datetime(
            [
                "2018-01-02",
                "2018-01-03",
            ]
        )
    )

    result = validate_chronology(earlier, later)

    assert result["comparable_rows"] == 1
    assert result["skipped_rows"] == 1
    assert result["violation_rows"] == 0


def test_calendar_date_comparison():
    """Verify calendar-date and timestamp comparisons."""

    earlier = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01 14:30:00",
            ]
        )
    )

    later = pd.Series(
        pd.to_datetime(
            [
                "2018-01-01 00:00:00",
            ]
        )
    )

    date_result = validate_chronology(
        earlier,
        later,
        date_only=True,
    )

    timestamp_result = validate_chronology(
        earlier,
        later,
        date_only=False,
    )

    assert date_result["violation_rows"] == 0
    assert timestamp_result["violation_rows"] == 1
