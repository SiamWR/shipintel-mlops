"""Prepare product categories and physical measurements for ETL."""

import json

import numpy as np
import pandas as pd
import yaml

from src.data.ingestion import load_table
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
)

MEASUREMENT_COLUMNS = (
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
)

OUTPUT_COLUMNS = (
    "product_id",
    "product_category",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_volume_cm3",
)


def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize text while preserving missing values."""

    values = series.astype("string").str.strip()

    return values.mask(values.eq("").fillna(False))


def clean_measurement(
    series: pd.Series,
) -> tuple[pd.Series, dict]:
    """Convert physical measurements and handle suspicious zeros."""

    text_values = normalize_text(series)

    missing_mask = text_values.isna()

    numeric_values = pd.to_numeric(
        text_values,
        errors="coerce",
    )

    values = pd.Series(
        numeric_values.to_numpy(
            dtype=float,
            na_value=np.nan,
        ),
        index=series.index,
        name=series.name,
    )

    invalid_mask = ~missing_mask & (~np.isfinite(values) | values.lt(0))

    invalid_rows = int(invalid_mask.sum())

    if invalid_rows > 0:
        raise ValueError(
            f"Invalid physical measurements in '{series.name}': {invalid_rows} rows."
        )

    zero_mask = values.eq(0)

    zero_rows = int(zero_mask.sum())

    cleaned = values.mask(zero_mask)

    report = {
        "original_missing_rows": int(missing_mask.sum()),
        "zero_rows_converted_to_missing": zero_rows,
        "output_missing_rows": int(cleaned.isna().sum()),
        "valid_rows": int(cleaned.notna().sum()),
    }

    return cleaned, report


def prepare_products(
    products: pd.DataFrame,
    translations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Prepare product categories, measurements and volume."""

    if products.empty:
        raise ValueError("Product dataset is empty.")

    selected = products[
        [
            "product_id",
            "product_category_name",
            *MEASUREMENT_COLUMNS,
        ]
    ].copy()

    original_rows = len(selected)

    # Validate product identifiers.
    identifiers = selected["product_id"].astype("string")

    missing_ids = identifiers.isna() | identifiers.str.strip().eq("").fillna(False)

    if missing_ids.any():
        raise ValueError("Missing product identifiers detected.")

    if identifiers.duplicated().any():
        raise ValueError("Duplicate product identifiers detected.")

    selected["product_id"] = identifiers

    # Prepare the category translation lookup.
    translation_lookup = translations[
        [
            "product_category_name",
            "product_category_name_english",
        ]
    ].copy()

    translation_lookup["product_category_name"] = normalize_text(
        translation_lookup["product_category_name"]
    )

    translation_lookup["product_category_name_english"] = normalize_text(
        translation_lookup["product_category_name_english"]
    )

    if translation_lookup.empty:
        raise ValueError("Category translation lookup is empty.")

    if translation_lookup.isna().any().any():
        raise ValueError("Category translation lookup contains missing values.")

    if translation_lookup["product_category_name"].duplicated().any():
        raise ValueError("Duplicate category translation keys detected.")

    category_mapping = translation_lookup.set_index("product_category_name")[
        "product_category_name_english"
    ]

    # Normalize and translate product categories.
    original_categories = normalize_text(selected["product_category_name"])

    translated_categories = original_categories.map(category_mapping).astype("string")

    missing_category_mask = original_categories.isna()

    translated_mask = original_categories.notna() & translated_categories.notna()

    untranslated_mask = original_categories.notna() & translated_categories.isna()

    # Preserve original categories if no translation exists.
    selected["product_category"] = translated_categories.fillna(
        original_categories
    ).fillna("unknown")

    category_report = {
        "missing_category_rows": int(missing_category_mask.sum()),
        "translated_category_rows": int(translated_mask.sum()),
        "untranslated_category_rows": int(untranslated_mask.sum()),
    }

    if sum(category_report.values()) != original_rows:
        raise ValueError("Product category reconciliation failed.")

    # Clean physical measurements.
    measurement_reports = {}

    for column in MEASUREMENT_COLUMNS:
        cleaned, result = clean_measurement(selected[column])

        selected[column] = cleaned

        measurement_reports[column] = result

    # Calculate approximate physical volume.
    with np.errstate(over="ignore", invalid="ignore"):
        selected["product_volume_cm3"] = (
            selected["product_length_cm"]
            * selected["product_height_cm"]
            * selected["product_width_cm"]
        )

    if np.isinf(selected["product_volume_cm3"]).any():
        raise ValueError("Non-finite product volume detected.")

    # Enforce the final output contract.
    prepared = selected[list(OUTPUT_COLUMNS)].copy()

    if len(prepared) != original_rows:
        raise ValueError("Product row-count reconciliation failed.")

    if not prepared["product_id"].is_unique:
        raise ValueError("Duplicate product identifiers after preprocessing.")

    if prepared["product_category"].isna().any():
        raise ValueError("Missing categories remain after preprocessing.")

    prepared = prepared.reset_index(drop=True)

    report = {
        "stage": "product_preprocessing",
        "original_products": original_rows,
        "prepared_products": len(prepared),
        "category_summary": category_report,
        "unique_output_categories": int(prepared["product_category"].nunique()),
        "measurement_summary": measurement_reports,
        "missing_volume_rows": int(prepared["product_volume_cm3"].isna().sum()),
        "valid_volume_rows": int(prepared["product_volume_cm3"].notna().sum()),
        "output_columns": prepared.columns.tolist(),
    }

    return prepared, report


def main() -> int:
    """Execute product preprocessing and save its report."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    schemas = config["datasets"]

    products = load_table(
        "products",
        schemas,
        RAW_DATA_DIR,
    )

    translations = load_table(
        "category_translation",
        schemas,
        RAW_DATA_DIR,
    )

    prepared, report = prepare_products(
        products,
        translations,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "product_preprocessing.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL PRODUCT PREPROCESSING")
    print("=" * 65)

    print(f"Original products: {report['original_products']:,}")

    print(f"Prepared products: {report['prepared_products']:,}")

    print("\nCATEGORY SUMMARY")
    print("-" * 65)

    for key, value in report["category_summary"].items():
        print(f"{key}: {value:,}")

    print(f"Unique output categories: {report['unique_output_categories']:,}")

    print("\nPHYSICAL MEASUREMENTS")
    print("-" * 65)

    for column, result in report["measurement_summary"].items():
        print(f"\nColumn: {column}")

        for key, value in result.items():
            print(f"  {key}: {value:,}")

    print("\nPRODUCT VOLUME")
    print("-" * 65)

    print(f"Valid volume rows: {report['valid_volume_rows']:,}")

    print(f"Missing volume rows: {report['missing_volume_rows']:,}")

    print("\nOUTPUT SAMPLE")
    print("-" * 65)

    print(prepared.head(5).to_string(index=False))

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)

    print(prepared.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
