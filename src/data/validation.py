"""Validate raw Olist datasets against configured data contracts."""

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "configs" / "data_schema.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"


def load_schema(schema_path: Path) -> dict:
    """Load dataset validation requirements from YAML."""

    with schema_path.open("r", encoding="utf-8") as file:
        schema = yaml.safe_load(file)

    return schema["datasets"]


def validate_columns(
    df: pd.DataFrame,
    required_columns: list[str],
) -> dict:
    """Check whether all required columns exist."""

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]

    return {
        "passed": len(missing_columns) == 0,
        "missing_columns": missing_columns,
    }


def validate_primary_key(
    df: pd.DataFrame,
    primary_key: list[str],
) -> dict:
    """Check primary-key completeness and uniqueness."""

    if not primary_key:
        return {
            "status": "skipped",
            "reason": "No primary key configured",
        }

    missing_columns = [column for column in primary_key if column not in df.columns]

    if missing_columns:
        return {
            "status": "failed",
            "missing_columns": missing_columns,
        }

    key_data = df[primary_key].astype("string")

    # Initialize an explicit Boolean mask.
    missing_key_mask = pd.Series(
        False,
        index=key_data.index,
        dtype=bool,
    )

    # Check each primary-key column for null and blank values.
    for column in primary_key:
        values = key_data[column]

        null_mask = values.isna()

        blank_mask = values.str.strip().eq("").fillna(False).astype(bool)

        missing_key_mask |= null_mask | blank_mask

    missing_key_rows = int(missing_key_mask.sum())

    valid_keys = key_data.loc[~missing_key_mask]

    duplicate_key_rows = int(valid_keys.duplicated().sum())

    passed = missing_key_rows == 0 and duplicate_key_rows == 0

    return {
        "status": "passed" if passed else "failed",
        "primary_key": primary_key,
        "missing_key_rows": missing_key_rows,
        "duplicate_key_rows": duplicate_key_rows,
    }


def validate_dataset(
    df: pd.DataFrame,
    specification: dict,
) -> dict:
    """Execute structural validation for one dataset."""

    column_result = validate_columns(
        df,
        specification["required_columns"],
    )

    key_result = validate_primary_key(
        df,
        specification["primary_key"],
    )

    passed = (
        len(df) > 0 and column_result["passed"] and key_result["status"] != "failed"
    )

    return {
        "passed": passed,
        "rows": len(df),
        "empty_dataset": df.empty,
        "column_validation": column_result,
        "primary_key_validation": key_result,
    }


def main() -> int:
    """Validate all configured datasets and save a report."""

    schemas = load_schema(SCHEMA_PATH)
    results = []

    print("=" * 65)
    print("SHIPINTEL STRUCTURAL DATA VALIDATION")
    print("=" * 65)

    for dataset_name, specification in schemas.items():
        filename = specification["filename"]
        file_path = RAW_DATA_DIR / filename

        try:
            df = pd.read_csv(
                file_path,
                dtype="string",
                keep_default_na=False,
                na_values=[""],
            )

            result = validate_dataset(
                df,
                specification,
            )

        except (
            OSError,
            UnicodeError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as error:
            result = {
                "passed": False,
                "error": str(error),
            }

        result["dataset"] = dataset_name
        result["filename"] = filename

        results.append(result)

        status = "PASSED" if result["passed"] else "FAILED"

        print(f"{dataset_name:<25} {status}")

    passed_count = sum(result["passed"] for result in results)

    report = {
        "validation_stage": "schema_and_primary_keys",
        "datasets_checked": len(results),
        "datasets_passed": passed_count,
        "datasets_failed": len(results) - passed_count,
        "results": results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "data_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Datasets checked: {len(results)}")
    print(f"Datasets passed: {passed_count}")
    print(f"Datasets failed: {len(results) - passed_count}")
    print(f"Report saved to: {report_path}")

    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
