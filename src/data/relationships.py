"""Validate foreign-key relationships between Olist datasets."""

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "configs" / "data_schema.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"


def validate_foreign_key(
    child: pd.Series,
    parent: pd.Series,
) -> dict:
    """Validate references from a child column to a parent key."""

    child_values = child.astype("string")
    parent_values = parent.astype("string")

    child_missing_mask = child_values.isna() | child_values.str.strip().eq("").fillna(
        False
    )

    parent_missing_mask = parent_values.isna() | parent_values.str.strip().eq(
        ""
    ).fillna(False)

    valid_parent_values = parent_values.loc[~parent_missing_mask]

    orphan_mask = ~child_missing_mask & ~child_values.isin(valid_parent_values)

    missing_key_rows = int(child_missing_mask.sum())
    orphan_rows = int(orphan_mask.sum())

    parent_missing_rows = int(parent_missing_mask.sum())

    parent_duplicate_rows = int(valid_parent_values.duplicated().sum())

    matched_rows = len(child_values) - missing_key_rows - orphan_rows

    passed = (
        missing_key_rows == 0
        and orphan_rows == 0
        and parent_missing_rows == 0
        and parent_duplicate_rows == 0
        and len(valid_parent_values) > 0
    )

    return {
        "passed": passed,
        "child_rows": len(child_values),
        "parent_rows": len(parent_values),
        "matched_rows": matched_rows,
        "missing_key_rows": missing_key_rows,
        "orphan_rows": orphan_rows,
        "parent_missing_rows": parent_missing_rows,
        "parent_duplicate_rows": parent_duplicate_rows,
    }


def main() -> int:
    """Validate configured dataset relationships."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    datasets = config["datasets"]
    relationships = config["foreign_keys"]

    if not relationships:
        raise ValueError("No foreign-key relationships configured.")

    tables = {}
    results = []

    print("=" * 65)
    print("SHIPINTEL FOREIGN-KEY VALIDATION")
    print("=" * 65)

    for relationship in relationships:
        child_table = relationship["child_table"]
        parent_table = relationship["parent_table"]

        child_column = relationship["child_column"]
        parent_column = relationship["parent_column"]

        for table_name in (child_table, parent_table):
            if table_name not in tables:
                filename = datasets[table_name]["filename"]

                tables[table_name] = pd.read_csv(
                    RAW_DATA_DIR / filename,
                    dtype="string",
                    keep_default_na=False,
                    na_values=[""],
                )

        result = validate_foreign_key(
            child=tables[child_table][child_column],
            parent=tables[parent_table][parent_column],
        )

        result["relationship"] = relationship["name"]
        result["child_table"] = child_table
        result["child_column"] = child_column
        result["parent_table"] = parent_table
        result["parent_column"] = parent_column

        results.append(result)

        status = "PASSED" if result["passed"] else "FAILED"

        print(f"\nRelationship: {relationship['name']}")
        print(f"Status: {status}")
        print(f"Child rows: {result['child_rows']:,}")
        print(f"Matched rows: {result['matched_rows']:,}")
        print(f"Missing keys: {result['missing_key_rows']:,}")
        print(f"Orphan rows: {result['orphan_rows']:,}")

    passed_count = sum(result["passed"] for result in results)

    failed_count = len(results) - passed_count

    report = {
        "validation_stage": "foreign_keys",
        "relationships_checked": len(results),
        "relationships_passed": passed_count,
        "relationships_failed": failed_count,
        "results": results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "relationship_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("FOREIGN-KEY VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Relationships checked: {len(results)}")
    print(f"Relationships passed: {passed_count}")
    print(f"Relationships failed: {failed_count}")
    print(f"Report saved to: {report_path}")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
