"""Inspect raw Olist datasets and generate a data audit report."""

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"


EXPECTED_FILES = (
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
)


def inspect_csv(file_path: Path) -> dict:
    """Inspect a CSV file and return data quality statistics."""

    df = pd.read_csv(file_path)

    row_count = len(df)

    missing_values = df.isna().sum()

    missing_percentages = df.isna().mean().mul(100).round(2)

    return {
        "filename": file_path.name,
        "file_size_bytes": file_path.stat().st_size,
        "rows": row_count,
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_names": df.columns.tolist(),
        "data_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": {
            column: int(count) for column, count in missing_values.items()
        },
        "missing_percentages": {
            column: float(percentage)
            for column, percentage in missing_percentages.fillna(0).items()
        },
    }


def main() -> None:
    """Inspect all expected datasets and save the audit report."""

    missing_files = [
        filename
        for filename in EXPECTED_FILES
        if not (RAW_DATA_DIR / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(f"Missing required datasets: {missing_files}")

    results = []

    print("=" * 65)
    print("SHIPINTEL DATA AUDIT")
    print("=" * 65)

    for filename in EXPECTED_FILES:
        file_path = RAW_DATA_DIR / filename

        result = inspect_csv(file_path)

        results.append(result)

        print(f"\nDataset: {filename}")
        print("-" * 65)

        print(f"Rows: {result['rows']:,}")
        print(f"Columns: {result['columns']}")
        print(f"Duplicate rows: {result['duplicate_rows']:,}")

        print("\nMissing values:")

        for column, count in result["missing_values"].items():
            if count > 0:
                percentage = result["missing_percentages"][column]

                print(f"  {column}: {count:,} ({percentage:.2f}%)")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "data_audit.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n" + "=" * 65)
    print("DATA AUDIT COMPLETED")
    print("=" * 65)

    print(f"Datasets inspected: {len(results)}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
