"""Validate numeric values in the original Olist datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "configs" / "data_schema.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"


def validate_numeric(
    series: pd.Series,
    rule: dict,
) -> dict:
    """Validate a numeric column against configured constraints."""

    text_values = series.astype("string").str.strip()

    missing_mask = (text_values.isna() | text_values.eq("").fillna(False)).to_numpy(
        dtype=bool
    )

    numeric_values = pd.to_numeric(
        text_values.mask(missing_mask),
        errors="coerce",
    )

    values = numeric_values.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    # Detect invalid numerical representations.
    non_numeric_mask = ~missing_mask & np.isnan(values)

    non_finite_mask = ~missing_mask & np.isinf(values)

    finite_mask = np.isfinite(values)

    # Initialize Boolean masks.
    below_min_mask = np.zeros(len(values), dtype=bool)
    above_max_mask = np.zeros(len(values), dtype=bool)
    non_integer_mask = np.zeros(len(values), dtype=bool)
    zero_warning_mask = np.zeros(len(values), dtype=bool)

    # Check minimum value.
    if "min" in rule:
        below_min_mask = finite_mask & (values < rule["min"])

    # Check maximum value.
    if "max" in rule:
        above_max_mask = finite_mask & (values > rule["max"])

    # Check integer requirements.
    if rule.get("integer", False):
        non_integer_mask = finite_mask & (values != np.floor(values))

    # Determine whether missing values are invalid.
    if rule.get("allow_missing", False):
        disallowed_missing_mask = np.zeros(
            len(values),
            dtype=bool,
        )
    else:
        disallowed_missing_mask = missing_mask.copy()

    # Combine all invalid conditions.
    invalid_mask = (
        non_numeric_mask
        | non_finite_mask
        | below_min_mask
        | above_max_mask
        | non_integer_mask
        | disallowed_missing_mask
    )

    # Identify suspicious but otherwise valid zero values.
    if rule.get("warn_on_zero", False):
        zero_warning_mask = finite_mask & (values == 0) & ~invalid_mask

    invalid_rows = int(invalid_mask.sum())
    warning_rows = int(zero_warning_mask.sum())

    if invalid_rows > 0:
        status = "failed"
    elif warning_rows > 0:
        status = "warning"
    else:
        status = "passed"

    return {
        "status": status,
        "passed": invalid_rows == 0,
        "total_rows": len(series),
        "missing_rows": int(missing_mask.sum()),
        "disallowed_missing_rows": int(disallowed_missing_mask.sum()),
        "non_numeric_rows": int(non_numeric_mask.sum()),
        "non_finite_rows": int(non_finite_mask.sum()),
        "below_min_rows": int(below_min_mask.sum()),
        "above_max_rows": int(above_max_mask.sum()),
        "non_integer_rows": int(non_integer_mask.sum()),
        "zero_warning_rows": warning_rows,
        "invalid_rows": invalid_rows,
        "observed_min": (
            float(values[finite_mask].min()) if finite_mask.any() else None
        ),
        "observed_max": (
            float(values[finite_mask].max()) if finite_mask.any() else None
        ),
    }


def main() -> int:
    """Execute all configured numeric validation rules."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    datasets = config["datasets"]
    rules = config["numeric_rules"]

    if not rules:
        raise ValueError("No numeric validation rules configured.")

    tables = {}
    results = []

    print("=" * 65)
    print("SHIPINTEL NUMERIC DATA VALIDATION")
    print("=" * 65)

    for rule in rules:
        dataset_name = rule["dataset"]
        column = rule["column"]

        if dataset_name not in tables:
            filename = datasets[dataset_name]["filename"]

            tables[dataset_name] = pd.read_csv(
                RAW_DATA_DIR / filename,
                dtype="string",
                keep_default_na=False,
                na_values=[""],
            )

        df = tables[dataset_name]

        result = validate_numeric(
            df[column],
            rule,
        )

        result["dataset"] = dataset_name
        result["column"] = column
        result["rule"] = rule

        results.append(result)

        print(f"\nDataset: {dataset_name}")
        print(f"Column: {column}")
        print(f"Status: {result['status'].upper()}")
        print(f"Rows checked: {result['total_rows']:,}")
        print(f"Missing rows: {result['missing_rows']:,}")
        print(f"Invalid rows: {result['invalid_rows']:,}")
        print(f"Warning rows: {result['zero_warning_rows']:,}")
        print(f"Observed minimum: {result['observed_min']}")
        print(f"Observed maximum: {result['observed_max']}")

    passed_count = sum(result["status"] == "passed" for result in results)

    warning_count = sum(result["status"] == "warning" for result in results)

    failed_count = sum(result["status"] == "failed" for result in results)

    report = {
        "validation_stage": "numeric_ranges",
        "rules_checked": len(results),
        "rules_passed": passed_count,
        "rules_with_warnings": warning_count,
        "rules_failed": failed_count,
        "results": results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "numeric_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("NUMERIC VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Rules checked: {len(results)}")
    print(f"Rules passed: {passed_count}")
    print(f"Rules with warnings: {warning_count}")
    print(f"Rules failed: {failed_count}")
    print(f"Report saved to: {report_path}")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
