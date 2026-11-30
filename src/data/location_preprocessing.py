"""Prepare customer and seller locations for the ShipIntel ETL pipeline."""

import json

import numpy as np
import pandas as pd
import yaml

from src.data.business_validation import normalize_zip_prefix
from src.data.geolocation_preprocessing import prepare_geolocation
from src.data.ingestion import load_table
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
)

EARTH_RADIUS_KM = 6371.0088


def prepare_locations(
    df: pd.DataFrame,
    geo_lookup: pd.DataFrame,
    entity: str,
    zip_length: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Attach representative coordinates to customers or sellers."""

    if entity not in {"customer", "seller"}:
        raise ValueError(f"Unsupported entity: {entity}")

    id_column = f"{entity}_id"
    raw_zip_column = f"{entity}_zip_code_prefix"
    zip_column = f"{entity}_zip_prefix"

    latitude_column = f"{entity}_latitude"
    longitude_column = f"{entity}_longitude"
    observations_column = f"{entity}_geo_observations"

    required_columns = [
        id_column,
        raw_zip_column,
        f"{entity}_city",
        f"{entity}_state",
    ]

    selected = df[required_columns].copy()

    if selected.empty:
        raise ValueError(f"{entity} dataset is empty.")

    identifiers = selected[id_column].astype("string")

    missing_ids = identifiers.isna() | identifiers.str.strip().eq("").fillna(False)

    if missing_ids.any():
        raise ValueError(f"Missing {entity} identifiers detected.")

    if identifiers.duplicated().any():
        raise ValueError(f"Duplicate {entity} identifiers detected.")

    selected[id_column] = identifiers

    # Normalize geographic identifiers.
    selected[raw_zip_column] = normalize_zip_prefix(
        selected[raw_zip_column],
        zip_length,
    )

    selected = selected.rename(columns={raw_zip_column: zip_column})

    # Select the required geographic lookup columns.
    lookup = geo_lookup[
        [
            "zip_prefix",
            "latitude",
            "longitude",
            "geo_observations",
        ]
    ].copy()

    if lookup.empty:
        raise ValueError("Geographic lookup is empty.")

    if lookup.isna().any().any():
        raise ValueError("Geographic lookup contains missing values.")

    if lookup["zip_prefix"].duplicated().any():
        raise ValueError("Geographic lookup contains duplicate ZIP prefixes.")

    lookup["geo_observations"] = lookup["geo_observations"].astype("Int64")

    # Rename geographic fields to prevent future conflicts.
    lookup = lookup.rename(
        columns={
            "zip_prefix": zip_column,
            "latitude": latitude_column,
            "longitude": longitude_column,
            "geo_observations": observations_column,
        }
    )

    original_rows = len(selected)

    # Preserve every original customer or seller.
    prepared = selected.merge(
        lookup,
        on=zip_column,
        how="left",
        validate="many_to_one",
        indicator="_geo_match",
    )

    if len(prepared) != original_rows:
        raise ValueError(f"{entity} row-count reconciliation failed.")

    if prepared[id_column].duplicated().any():
        raise ValueError(f"Duplicate {entity} identifiers after geographic join.")

    matched_mask = prepared["_geo_match"].eq("both")

    missing_zip_mask = prepared[zip_column].isna()

    unmatched_zip_mask = ~missing_zip_mask & ~matched_mask

    matched_rows = int(matched_mask.sum())
    missing_zip_rows = int(missing_zip_mask.sum())
    unmatched_zip_rows = int(unmatched_zip_mask.sum())

    if original_rows != (matched_rows + missing_zip_rows + unmatched_zip_rows):
        raise ValueError(f"{entity} geographic coverage reconciliation failed.")

    prepared = prepared.drop(columns="_geo_match")

    report = {
        "entity": entity,
        "original_rows": original_rows,
        "prepared_rows": len(prepared),
        "matched_rows": matched_rows,
        "missing_or_invalid_zip_rows": missing_zip_rows,
        "unmatched_zip_rows": unmatched_zip_rows,
        "missing_coordinate_rows": int(prepared[latitude_column].isna().sum()),
        "coverage_percentage": round(
            matched_rows / original_rows * 100,
            2,
        ),
        "output_columns": prepared.columns.tolist(),
    }

    return prepared, report


def haversine_distance(
    latitude_1: pd.Series,
    longitude_1: pd.Series,
    latitude_2: pd.Series,
    longitude_2: pd.Series,
) -> pd.Series:
    """Calculate approximate straight-line distances in kilometers."""

    coordinates = (
        latitude_1,
        longitude_1,
        latitude_2,
        longitude_2,
    )

    if not all(series.index.equals(latitude_1.index) for series in coordinates):
        raise ValueError("Coordinate series must have matching indexes.")

    lat1, lon1, lat2, lon2 = (
        series.to_numpy(
            dtype=float,
            na_value=np.nan,
        )
        for series in coordinates
    )

    for values, limit in (
        (lat1, 90),
        (lat2, 90),
        (lon1, 180),
        (lon2, 180),
    ):
        if np.isinf(values).any():
            raise ValueError("Infinite coordinates detected.")

        if (np.abs(values) > limit).any():
            raise ValueError("Coordinates outside valid geographic range.")

    valid_mask = (
        np.isfinite(lat1) & np.isfinite(lon1) & np.isfinite(lat2) & np.isfinite(lon2)
    )

    distances = np.full(
        len(latitude_1),
        np.nan,
        dtype=float,
    )

    # Convert degrees to radians.
    phi1 = np.radians(lat1[valid_mask])
    phi2 = np.radians(lat2[valid_mask])

    delta_phi = phi2 - phi1

    delta_lambda = np.radians(lon2[valid_mask] - lon1[valid_mask])

    a = (
        np.sin(delta_phi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2
    )

    # Protect against floating-point rounding errors.
    a = np.clip(a, 0.0, 1.0)

    distances[valid_mask] = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    return pd.Series(
        distances,
        index=latitude_1.index,
        name="shipping_distance_km",
    )


def main() -> int:
    """Execute customer and seller geographic preprocessing."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    schemas = config["datasets"]
    business_rules = config["business_rules"]

    zip_length = business_rules["zip_prefix_length"]

    customers = load_table(
        "customers",
        schemas,
        RAW_DATA_DIR,
    )

    sellers = load_table(
        "sellers",
        schemas,
        RAW_DATA_DIR,
    )

    geolocation = load_table(
        "geolocation",
        schemas,
        RAW_DATA_DIR,
    )

    geo_lookup, geo_report = prepare_geolocation(
        geolocation,
        business_rules["geographic_screening"],
        zip_length,
    )

    prepared_customers, customer_report = prepare_locations(
        customers,
        geo_lookup,
        entity="customer",
        zip_length=zip_length,
    )

    prepared_sellers, seller_report = prepare_locations(
        sellers,
        geo_lookup,
        entity="seller",
        zip_length=zip_length,
    )

    report = {
        "stage": "location_preprocessing",
        "geographic_lookup_rows": len(geo_lookup),
        "geographic_aggregation_method": geo_report["aggregation_method"],
        "customers": customer_report,
        "sellers": seller_report,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "location_preprocessing.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL LOCATION PREPROCESSING")
    print("=" * 65)

    print(f"Geographic lookup rows: {len(geo_lookup):,}")

    for result in (customer_report, seller_report):
        print(f"\nEntity: {result['entity'].upper()}")
        print("-" * 65)

        print(f"Original rows: {result['original_rows']:,}")
        print(f"Prepared rows: {result['prepared_rows']:,}")
        print(f"Geographic matches: {result['matched_rows']:,}")
        print(f"Unmatched ZIP rows: {result['unmatched_zip_rows']:,}")
        print(f"Missing coordinates: {result['missing_coordinate_rows']:,}")
        print(f"Geographic coverage: {result['coverage_percentage']:.2f}%")

    print("\nCUSTOMER SAMPLE")
    print("-" * 65)
    print(prepared_customers.head(5).to_string(index=False))

    print("\nSELLER SAMPLE")
    print("-" * 65)
    print(prepared_sellers.head(5).to_string(index=False))

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
