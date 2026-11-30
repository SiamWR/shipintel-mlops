"""Validate order timestamps and chronological relationships."""

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "configs" / "data_schema.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

TIMESTAMP_PATTERN = r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"


def validate_timestamp(
    series: pd.Series,
    allow_missing: bool = False,
) -> tuple[pd.Series, dict]:
    """Parse timestamps and identify invalid or missing values."""

    text_values = series.astype("string").str.strip()

    missing_mask = text_values.isna() | text_values.eq("").fillna(False)

    format_mask = text_values.str.fullmatch(TIMESTAMP_PATTERN).fillna(False)

    parsed_values = pd.to_datetime(
        text_values.where(format_mask),
        format=TIMESTAMP_FORMAT,
        errors="coerce",
    )

    invalid_format_mask = ~missing_mask & parsed_values.isna()

    missing_rows = int(missing_mask.sum())

    invalid_format_rows = int(invalid_format_mask.sum())

    disallowed_missing_rows = 0 if allow_missing else missing_rows

    invalid_rows = invalid_format_rows + disallowed_missing_rows

    valid_values = parsed_values.dropna()

    result = {
        "status": ("passed" if invalid_rows == 0 else "failed"),
        "passed": invalid_rows == 0,
        "total_rows": len(series),
        "valid_rows": len(valid_values),
        "missing_rows": missing_rows,
        "disallowed_missing_rows": (disallowed_missing_rows),
        "invalid_format_rows": invalid_format_rows,
        "invalid_rows": invalid_rows,
        "observed_min": (
            valid_values.min().isoformat() if not valid_values.empty else None
        ),
        "observed_max": (
            valid_values.max().isoformat() if not valid_values.empty else None
        ),
    }

    return parsed_values, result


def validate_chronology(
    earlier: pd.Series,
    later: pd.Series,
    date_only: bool = False,
) -> dict:
    """Check whether two events follow chronological order."""

    if not earlier.index.equals(later.index):
        raise ValueError("Timestamp series must have matching indexes.")

    if date_only:
        earlier = earlier.dt.normalize()
        later = later.dt.normalize()

    comparable_mask = earlier.notna() & later.notna()

    violation_mask = comparable_mask & (earlier > later)

    comparable_rows = int(comparable_mask.sum())

    violation_rows = int(violation_mask.sum())

    return {
        "status": (
            "warning"
            if violation_rows > 0
            else "passed"
            if comparable_rows > 0
            else "skipped"
        ),
        "total_rows": len(earlier),
        "comparable_rows": comparable_rows,
        "skipped_rows": (len(earlier) - comparable_rows),
        "violation_rows": violation_rows,
        "date_only": date_only,
    }


def main() -> int:
    """Execute configured timestamp validation rules."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    specification = config["timestamp_validation"]

    dataset_name = specification["dataset"]

    filename = config["datasets"][dataset_name]["filename"]

    df = pd.read_csv(
        RAW_DATA_DIR / filename,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )

    parsed_timestamps = {}

    timestamp_results = []
    chronology_results = []

    print("=" * 65)
    print("SHIPINTEL TIMESTAMP VALIDATION")
    print("=" * 65)

    for rule in specification["columns"]:
        column = rule["column"]

        parsed, result = validate_timestamp(
            df[column],
            allow_missing=rule["allow_missing"],
        )

        parsed_timestamps[column] = parsed

        result["column"] = column

        timestamp_results.append(result)

        print(f"\nColumn: {column}")
        print(f"Status: {result['status'].upper()}")
        print(f"Missing rows: {result['missing_rows']:,}")
        print(f"Invalid format rows: {result['invalid_format_rows']:,}")
        print(f"Minimum: {result['observed_min']}")
        print(f"Maximum: {result['observed_max']}")

    print("\n" + "=" * 65)
    print("CHRONOLOGICAL VALIDATION")
    print("=" * 65)

    for rule in specification["chronology"]:
        result = validate_chronology(
            earlier=parsed_timestamps[rule["earlier"]],
            later=parsed_timestamps[rule["later"]],
            date_only=rule.get("date_only", False),
        )

        result["rule"] = rule["name"]
        result["earlier"] = rule["earlier"]
        result["later"] = rule["later"]

        chronology_results.append(result)

        print(f"\nRule: {rule['name']}")
        print(f"Status: {result['status'].upper()}")
        print(f"Comparable rows: {result['comparable_rows']:,}")
        print(f"Skipped rows: {result['skipped_rows']:,}")
        print(f"Violations: {result['violation_rows']:,}")

    results = timestamp_results + chronology_results

    passed_count = sum(result["status"] == "passed" for result in results)

    warning_count = sum(result["status"] == "warning" for result in results)

    failed_count = sum(result["status"] == "failed" for result in results)

    skipped_count = sum(result["status"] == "skipped" for result in results)

    report = {
        "validation_stage": "timestamps",
        "dataset": dataset_name,
        "rules_checked": len(results),
        "rules_passed": passed_count,
        "rules_with_warnings": warning_count,
        "rules_failed": failed_count,
        "rules_skipped": skipped_count,
        "timestamp_results": timestamp_results,
        "chronology_results": chronology_results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "timestamp_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("TIMESTAMP VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Rules checked: {len(results)}")
    print(f"Rules passed: {passed_count}")
    print(f"Rules with warnings: {warning_count}")
    print(f"Rules failed: {failed_count}")
    print(f"Rules skipped: {skipped_count}")
    print(f"Report saved to: {report_path}")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
