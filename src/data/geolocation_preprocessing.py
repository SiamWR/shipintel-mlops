"""Clean and aggregate geographic observations into a ZIP lookup."""

import json

import pandas as pd
import yaml

from src.data.business_validation import (
    geographic_screening_mask,
    normalize_zip_prefix,
)
from src.data.ingestion import load_table
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
)


def prepare_geolocation(
    geolocation: pd.DataFrame,
    bounds: dict,
    zip_length: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Construct a unique geographic lookup by ZIP prefix."""

    original_rows = len(geolocation)

    # Normalize ZIP identifiers.
    normalized_zip = normalize_zip_prefix(
        geolocation["geolocation_zip_code_prefix"],
        zip_length,
    )

    valid_zip_mask = normalized_zip.notna()

    # Apply the previously defined geographic screening rules.
    valid_coordinates_mask = geographic_screening_mask(
        geolocation,
        bounds,
    )

    # Identify exact duplicates in the original records.
    duplicate_mask = geolocation.duplicated(keep="first")

    # Identify records that satisfy all transformation rules.
    usable_mask = ~duplicate_mask & valid_zip_mask & valid_coordinates_mask

    # Construct a separate working DataFrame.
    cleaned = pd.DataFrame(
        {
            "zip_prefix": normalized_zip.loc[usable_mask],
            "latitude": pd.to_numeric(
                geolocation.loc[
                    usable_mask,
                    "geolocation_lat",
                ],
                errors="raise",
            ).astype("float64"),
            "longitude": pd.to_numeric(
                geolocation.loc[
                    usable_mask,
                    "geolocation_lng",
                ],
                errors="raise",
            ).astype("float64"),
        }
    )

    if cleaned.empty:
        raise ValueError("No usable geographic observations remain.")

    # Aggregate multiple observations into one row per ZIP.
    lookup = cleaned.groupby(
        "zip_prefix",
        as_index=False,
        sort=True,
    ).agg(
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        geo_observations=("latitude", "size"),
    )

    # Validate the output data contract.
    if lookup["zip_prefix"].duplicated().any():
        raise ValueError("Duplicate ZIP prefixes remain in geographic lookup.")

    if lookup.isna().any().any():
        raise ValueError("Missing values detected in geographic lookup.")

    if int(lookup["geo_observations"].sum()) != len(cleaned):
        raise ValueError("Geographic observation reconciliation failed.")

    duplicate_rows = int(duplicate_mask.sum())

    unique_invalid_rows = int(
        (~duplicate_mask & (~valid_zip_mask | ~valid_coordinates_mask)).sum()
    )

    if original_rows != (duplicate_rows + unique_invalid_rows + len(cleaned)):
        raise ValueError("Geographic preprocessing reconciliation failed.")

    report = {
        "stage": "geolocation_preprocessing",
        "original_rows": original_rows,
        "exact_duplicate_rows": duplicate_rows,
        "raw_invalid_zip_rows": int((~valid_zip_mask).sum()),
        "raw_invalid_coordinate_rows": int((~valid_coordinates_mask).sum()),
        "unique_invalid_rows": unique_invalid_rows,
        "usable_observations": len(cleaned),
        "unique_zip_prefixes": len(lookup),
        "zip_prefixes_with_multiple_observations": int(
            (lookup["geo_observations"] > 1).sum()
        ),
        "aggregation_method": "median",
        "output_columns": lookup.columns.tolist(),
        "geographic_screening_bounds": bounds,
    }

    return lookup, report


def main() -> int:
    """Run geographic preprocessing and generate a report."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    specification = config["business_rules"]

    geolocation = load_table(
        "geolocation",
        config["datasets"],
        RAW_DATA_DIR,
    )

    lookup, report = prepare_geolocation(
        geolocation,
        specification["geographic_screening"],
        specification["zip_prefix_length"],
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "geolocation_preprocessing.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL GEOLOCATION PREPROCESSING")
    print("=" * 65)

    print(f"Original rows: {report['original_rows']:,}")

    print(f"Exact duplicate rows: {report['exact_duplicate_rows']:,}")

    print(f"Raw invalid ZIP rows: {report['raw_invalid_zip_rows']:,}")

    print(f"Raw invalid coordinate rows: {report['raw_invalid_coordinate_rows']:,}")

    print(f"Unique invalid rows: {report['unique_invalid_rows']:,}")

    print(f"Usable observations: {report['usable_observations']:,}")

    print(f"Unique ZIP prefixes: {report['unique_zip_prefixes']:,}")

    print(f"Aggregation method: {report['aggregation_method']}")

    print("\nLOOKUP SAMPLE")
    print("-" * 65)

    print(lookup.head(10).to_string(index=False))

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)

    print(lookup.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
