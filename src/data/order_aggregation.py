"""Aggregate integrated order items into order-level candidate features."""

import json

import numpy as np
import pandas as pd
import yaml

from src.data.data_integration import (
    build_integrated_dataset,
    require_unique_key,
)
from src.data.validation import (
    REPORT_DIR,
    SCHEMA_PATH,
)

REQUIRED_COLUMNS = (
    "order_id",
    "order_item_id",
    "product_id",
    "seller_id",
    "product_category",
    "price",
    "freight_value",
    "product_weight_g",
    "product_volume_cm3",
    "shipping_distance_km",
)


OUTPUT_COLUMNS = (
    "order_id",
    "total_items",
    "unique_products",
    "unique_sellers",
    "unique_product_categories",
    "dominant_product_category",
    "total_order_price",
    "total_freight_value",
    "total_product_weight_g",
    "total_product_volume_cm3",
    "min_shipping_distance_km",
    "mean_shipping_distance_km",
    "max_shipping_distance_km",
    "distance_missing_ratio",
    "weight_missing_ratio",
    "volume_missing_ratio",
)


def validate_aggregation_inputs(
    items: pd.DataFrame,
) -> None:
    """Verify that integrated items satisfy aggregation requirements."""

    if items.empty:
        raise ValueError("No integrated order items available.")

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in items.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing aggregation columns: {missing_columns}")

    require_unique_key(
        items,
        ["order_id", "order_item_id"],
        "aggregation_input",
    )

    # Validate required identifiers and categories.
    for column in (
        "product_id",
        "seller_id",
        "product_category",
    ):
        values = items[column].astype("string")

        missing_mask = values.isna() | values.str.strip().eq("").fillna(False)

        if missing_mask.any():
            raise ValueError(f"Missing required values in '{column}'.")

    # Validate commercial and physical measurements.
    numeric_columns = (
        "price",
        "freight_value",
        "product_weight_g",
        "product_volume_cm3",
        "shipping_distance_km",
    )

    required_numeric = {
        "price",
        "freight_value",
    }

    for column in numeric_columns:
        series = items[column]

        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Expected numeric column: '{column}'.")

        values = series.to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        invalid_mask = np.isinf(values) | (values < 0)

        if column in required_numeric:
            invalid_mask |= np.isnan(values)

        if invalid_mask.any():
            raise ValueError(
                f"Invalid aggregation values in "
                f"'{column}': "
                f"{int(invalid_mask.sum())} rows."
            )


def calculate_dominant_categories(
    items: pd.DataFrame,
) -> pd.Series:
    """Determine the most frequent product category for each order."""

    category_counts = (
        items.groupby(
            ["order_id", "product_category"],
            observed=True,
        )
        .size()
        .reset_index(name="category_count")
    )

    # Resolve category frequency ties deterministically.
    ranked = category_counts.sort_values(
        [
            "order_id",
            "category_count",
            "product_category",
        ],
        ascending=[True, False, True],
    )

    dominant = ranked.drop_duplicates(
        subset="order_id",
        keep="first",
    )

    return dominant.set_index("order_id")["product_category"]


def aggregate_orders(
    integrated_items: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Aggregate eligible order items into one row per order."""

    validate_aggregation_inputs(integrated_items)

    items = integrated_items[list(REQUIRED_COLUMNS)].copy()

    grouped = items.groupby(
        "order_id",
        sort=True,
        observed=True,
    )

    # Calculate commercial and order complexity features.
    aggregated = grouped.agg(
        total_items=("order_item_id", "size"),
        unique_products=("product_id", "nunique"),
        unique_sellers=("seller_id", "nunique"),
        unique_product_categories=(
            "product_category",
            "nunique",
        ),
        total_order_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
        min_shipping_distance_km=(
            "shipping_distance_km",
            "min",
        ),
        mean_shipping_distance_km=(
            "shipping_distance_km",
            "mean",
        ),
        max_shipping_distance_km=(
            "shipping_distance_km",
            "max",
        ),
    )

    total_items = aggregated["total_items"]

    # Determine the number of valid physical measurements.
    valid_weight_count = grouped["product_weight_g"].count()

    valid_volume_count = grouped["product_volume_cm3"].count()

    valid_distance_count = grouped["shipping_distance_km"].count()

    # Calculate complete physical totals only.
    aggregated["total_product_weight_g"] = (
        grouped["product_weight_g"]
        .sum(min_count=1)
        .where(valid_weight_count.eq(total_items))
    )

    aggregated["total_product_volume_cm3"] = (
        grouped["product_volume_cm3"]
        .sum(min_count=1)
        .where(valid_volume_count.eq(total_items))
    )

    # Calculate missing measurement ratios.
    aggregated["weight_missing_ratio"] = (
        total_items - valid_weight_count
    ) / total_items

    aggregated["volume_missing_ratio"] = (
        total_items - valid_volume_count
    ) / total_items

    aggregated["distance_missing_ratio"] = (
        total_items - valid_distance_count
    ) / total_items

    # Identify the dominant product category.
    aggregated["dominant_product_category"] = calculate_dominant_categories(items)

    # Convert order_id from the index into a column.
    aggregated = aggregated.reset_index()

    prepared = aggregated[list(OUTPUT_COLUMNS)].copy()

    # Validate the output primary key.
    require_unique_key(
        prepared,
        ["order_id"],
        "aggregated_orders",
    )

    expected_orders = int(items["order_id"].nunique())

    # Verify that every eligible order is preserved.
    if len(prepared) != expected_orders:
        raise ValueError("Aggregated order-count reconciliation failed.")

    # Verify that every eligible item is accounted for.
    if int(prepared["total_items"].sum()) != len(items):
        raise ValueError("Aggregated item-count reconciliation failed.")

    # Verify commercial totals before and after aggregation.
    commercial_pairs = (
        ("price", "total_order_price"),
        ("freight_value", "total_freight_value"),
    )

    for input_column, output_column in commercial_pairs:
        if not np.isclose(
            items[input_column].sum(),
            prepared[output_column].sum(),
            rtol=1e-12,
            atol=1e-6,
        ):
            raise ValueError(f"Commercial reconciliation failed: {output_column}")

    # Validate missing-value ratios.
    ratio_columns = (
        "weight_missing_ratio",
        "volume_missing_ratio",
        "distance_missing_ratio",
    )

    for column in ratio_columns:
        if not prepared[column].between(0, 1).all():
            raise ValueError(f"Invalid missing-value ratios: '{column}'.")

    # Reject infinite numerical results.
    numeric_output = prepared.select_dtypes(include="number").to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    if np.isinf(numeric_output).any():
        raise ValueError("Infinite values detected after aggregation.")

    if prepared["dominant_product_category"].isna().any():
        raise ValueError("Missing dominant product categories.")

    # Construct the aggregation report.
    report = {
        "stage": "order_aggregation",
        "input_order_items": len(items),
        "input_unique_orders": expected_orders,
        "aggregated_orders": len(prepared),
        "output_column_count": len(prepared.columns),
        "total_items_reconciled": int(prepared["total_items"].sum()),
        "single_item_orders": int(prepared["total_items"].eq(1).sum()),
        "multi_item_orders": int(prepared["total_items"].gt(1).sum()),
        "multi_seller_orders": int(prepared["unique_sellers"].gt(1).sum()),
        "orders_with_missing_distance": int(
            prepared["distance_missing_ratio"].gt(0).sum()
        ),
        "orders_with_all_distances_missing": int(
            prepared["distance_missing_ratio"].eq(1).sum()
        ),
        "orders_with_missing_total_weight": int(
            prepared["total_product_weight_g"].isna().sum()
        ),
        "orders_with_missing_total_volume": int(
            prepared["total_product_volume_cm3"].isna().sum()
        ),
        "total_order_price": float(prepared["total_order_price"].sum()),
        "total_freight_value": float(prepared["total_freight_value"].sum()),
        "output_columns": prepared.columns.tolist(),
        "aggregation_policies": {
            "physical_totals": "complete_measurements_only",
            "distance_statistics": "available_measurements",
            "dominant_category_tie_break": "alphabetical",
        },
    }

    return prepared, report


def main() -> int:
    """Execute order-level aggregation and generate its report."""

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Reuse the complete integration workflow.
    prepared_orders, integrated_items, _ = build_integrated_dataset(config)

    aggregated, report = aggregate_orders(integrated_items)

    # Verify population consistency.
    if len(aggregated) != len(prepared_orders):
        raise ValueError("Aggregated population does not match eligible orders.")

    if set(aggregated["order_id"]) != set(prepared_orders["order_id"]):
        raise ValueError(
            "Aggregated order identifiers do not match the eligible order population."
        )

    # Create the report directory.
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "order_aggregation.json"

    # Save the aggregation report.
    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL ORDER-LEVEL AGGREGATION")
    print("=" * 65)

    for key, value in report.items():
        if isinstance(value, int):
            print(f"{key}: {value:,}")

        elif isinstance(value, float):
            print(f"{key}: {value:,.2f}")

    print("\nAGGREGATED DATA SAMPLE")
    print("-" * 65)

    print(aggregated.head(5).to_string(index=False))

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)

    print(aggregated.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
