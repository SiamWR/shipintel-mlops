"""Integrate prepared Olist datasets at the order-item level."""

import json

import numpy as np
import pandas as pd
import yaml

from src.data.geolocation_preprocessing import prepare_geolocation
from src.data.ingestion import load_table
from src.data.location_preprocessing import (
    haversine_distance,
    prepare_locations,
)
from src.data.order_preprocessing import prepare_orders
from src.data.product_preprocessing import prepare_products
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
    validate_primary_key,
)

ORDER_ITEM_COLUMNS = (
    "order_id",
    "order_item_id",
    "product_id",
    "seller_id",
    "price",
    "freight_value",
)


CUSTOMER_COLUMNS = (
    "customer_id",
    "customer_zip_prefix",
    "customer_city",
    "customer_state",
    "customer_latitude",
    "customer_longitude",
)


SELLER_COLUMNS = (
    "seller_id",
    "seller_zip_prefix",
    "seller_city",
    "seller_state",
    "seller_latitude",
    "seller_longitude",
)


PRODUCT_COLUMNS = (
    "product_id",
    "product_category",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "product_volume_cm3",
)


def require_unique_key(
    df: pd.DataFrame,
    key_columns: list[str],
    table_name: str,
) -> None:
    """Reject incomplete or duplicate primary keys."""

    result = validate_primary_key(
        df,
        key_columns,
    )

    if result["status"] != "passed":
        raise ValueError(f"Invalid primary key in {table_name}: {result}")


def strict_many_to_one_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    key: str,
    relationship: str,
) -> pd.DataFrame:
    """Join tables without permitting orphan records or row growth."""

    require_unique_key(
        right,
        [key],
        relationship,
    )

    left_keys = left[key].astype("string")

    missing_keys = left_keys.isna() | left_keys.str.strip().eq("").fillna(False)

    if missing_keys.any():
        raise ValueError(f"Missing foreign keys in {relationship}.")

    overlapping_columns = (set(left.columns) & set(right.columns)) - {key}

    if overlapping_columns:
        raise ValueError(
            f"Unexpected overlapping columns in "
            f"{relationship}: {sorted(overlapping_columns)}"
        )

    original_rows = len(left)

    joined = left.merge(
        right,
        on=key,
        how="left",
        validate="many_to_one",
        indicator="_join_status",
    )

    unmatched_rows = int(joined["_join_status"].ne("both").sum())

    if unmatched_rows > 0:
        raise ValueError(f"Unmatched records in {relationship}: {unmatched_rows}")

    if len(joined) != original_rows:
        raise ValueError(f"Row-count reconciliation failed in {relationship}.")

    return joined.drop(columns="_join_status")


def convert_commercial_values(
    series: pd.Series,
) -> pd.Series:
    """Convert required nonnegative commercial values."""

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    values = numeric.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    invalid_mask = ~np.isfinite(values) | (values < 0)

    if invalid_mask.any():
        raise ValueError(
            f"Invalid commercial values in "
            f"'{series.name}': "
            f"{int(invalid_mask.sum())} rows."
        )

    return pd.Series(
        values,
        index=series.index,
        name=series.name,
    )


def integrate_order_items(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    sellers: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Build an integrated dataset containing eligible order items."""

    if orders.empty:
        raise ValueError("No eligible orders available for integration.")

    require_unique_key(
        orders,
        ["order_id"],
        "eligible_orders",
    )

    require_unique_key(
        order_items,
        ["order_id", "order_item_id"],
        "order_items",
    )

    # Retain only approved integration columns.
    selected_orders = orders[["order_id", "customer_id"]].copy()

    selected_customers = customers[list(CUSTOMER_COLUMNS)].copy()

    selected_products = products[list(PRODUCT_COLUMNS)].copy()

    selected_sellers = sellers[list(SELLER_COLUMNS)].copy()

    # Select order items belonging to eligible orders.
    eligible_item_mask = order_items["order_id"].isin(selected_orders["order_id"])

    items = order_items.loc[
        eligible_item_mask,
        list(ORDER_ITEM_COLUMNS),
    ].copy()

    original_item_rows = len(order_items)
    eligible_item_rows = len(items)

    missing_orders = ~selected_orders["order_id"].isin(items["order_id"])

    if missing_orders.any():
        raise ValueError(f"Eligible orders without items: {int(missing_orders.sum())}")

    # Convert commercial fields to numerical types.
    for column in ("price", "freight_value"):
        items[column] = convert_commercial_values(items[column])

    # Attach customer information to eligible orders.
    order_context = strict_many_to_one_join(
        selected_orders,
        selected_customers,
        key="customer_id",
        relationship="orders_to_customers",
    )

    # Attach order and customer information to items.
    integrated = strict_many_to_one_join(
        items,
        order_context,
        key="order_id",
        relationship="items_to_orders",
    )

    # Attach physical product characteristics.
    integrated = strict_many_to_one_join(
        integrated,
        selected_products,
        key="product_id",
        relationship="items_to_products",
    )

    # Attach seller information.
    integrated = strict_many_to_one_join(
        integrated,
        selected_sellers,
        key="seller_id",
        relationship="items_to_sellers",
    )

    # Calculate approximate item-level shipping distances.
    integrated["shipping_distance_km"] = haversine_distance(
        integrated["customer_latitude"],
        integrated["customer_longitude"],
        integrated["seller_latitude"],
        integrated["seller_longitude"],
    )

    # Validate the integrated output.
    require_unique_key(
        integrated,
        ["order_id", "order_item_id"],
        "integrated_order_items",
    )

    if len(integrated) != eligible_item_rows:
        raise ValueError("Integrated item-count reconciliation failed.")

    integrated_order_count = int(integrated["order_id"].nunique())

    if integrated_order_count != len(orders):
        raise ValueError("Integrated order-count reconciliation failed.")

    integrated = integrated.reset_index(drop=True)

    missing_distance_mask = integrated["shipping_distance_km"].isna()

    report = {
        "stage": "data_integration",
        "original_order_item_rows": original_item_rows,
        "eligible_order_item_rows": eligible_item_rows,
        "excluded_order_item_rows": (original_item_rows - eligible_item_rows),
        "eligible_orders": len(orders),
        "integrated_orders": integrated_order_count,
        "integrated_order_item_rows": len(integrated),
        "integrated_columns": len(integrated.columns),
        "missing_distance_rows": int(missing_distance_mask.sum()),
        "valid_distance_rows": int((~missing_distance_mask).sum()),
        "orders_with_missing_distance": int(
            integrated.loc[
                missing_distance_mask,
                "order_id",
            ].nunique()
        ),
        "missing_product_weight_rows": int(integrated["product_weight_g"].isna().sum()),
        "missing_product_volume_rows": int(
            integrated["product_volume_cm3"].isna().sum()
        ),
        "output_columns": integrated.columns.tolist(),
    }

    return integrated, report


def build_integrated_dataset(
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Prepare source datasets and build the integrated item dataset."""

    schemas = config["datasets"]
    business_rules = config["business_rules"]

    required_tables = (
        "orders",
        "order_items",
        "customers",
        "sellers",
        "products",
        "geolocation",
        "category_translation",
    )

    tables = {
        name: load_table(
            name,
            schemas,
            RAW_DATA_DIR,
        )
        for name in required_tables
    }

    prepared_orders, _ = prepare_orders(
        tables["orders"],
        tables["order_items"],
        business_rules["delivered_status"],
    )

    geo_lookup, _ = prepare_geolocation(
        tables["geolocation"],
        business_rules["geographic_screening"],
        business_rules["zip_prefix_length"],
    )

    prepared_customers, _ = prepare_locations(
        tables["customers"],
        geo_lookup,
        entity="customer",
        zip_length=business_rules["zip_prefix_length"],
    )

    prepared_sellers, _ = prepare_locations(
        tables["sellers"],
        geo_lookup,
        entity="seller",
        zip_length=business_rules["zip_prefix_length"],
    )

    prepared_products, _ = prepare_products(
        tables["products"],
        tables["category_translation"],
    )

    integrated, report = integrate_order_items(
        orders=prepared_orders,
        order_items=tables["order_items"],
        customers=prepared_customers,
        products=prepared_products,
        sellers=prepared_sellers,
    )

    return prepared_orders, integrated, report


def main() -> int:
    """Execute data preparation and relational integration."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    _, integrated, report = build_integrated_dataset(config)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "data_integration.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL RELATIONAL DATA INTEGRATION")
    print("=" * 65)

    for key, value in report.items():
        if isinstance(value, int):
            print(f"{key}: {value:,}")

    print("\nINTEGRATED DATA SAMPLE")
    print("-" * 65)

    sample_columns = [
        "order_id",
        "order_item_id",
        "product_category",
        "price",
        "freight_value",
        "product_weight_g",
        "shipping_distance_km",
    ]

    print(integrated[sample_columns].head(5).to_string(index=False))

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)
    print(integrated.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
