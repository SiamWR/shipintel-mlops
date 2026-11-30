"""Prepare eligible historical orders for the ShipIntel ETL pipeline."""

import json

import pandas as pd
import yaml

from src.data.business_validation import (
    evaluate_training_eligibility,
)
from src.data.ingestion import load_table
from src.data.timestamp_validation import validate_timestamp
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
)

ORDER_COLUMNS = (
    "order_id",
    "customer_id",
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
)


TIMESTAMP_COLUMNS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
    "order_delivered_customer_date",
)


def prepare_orders(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    delivered_status: str = "delivered",
) -> tuple[pd.DataFrame, dict]:
    """Select eligible historical orders and prepare timestamps."""

    eligible_mask, eligibility_report = evaluate_training_eligibility(
        orders,
        order_items,
        delivered_status,
    )

    selected = orders.loc[
        eligible_mask,
        list(ORDER_COLUMNS),
    ].copy()

    # Convert validated timestamps into analytical types.
    for column in TIMESTAMP_COLUMNS:
        parsed, _ = validate_timestamp(
            selected[column],
            allow_missing=False,
        )

        selected[column] = parsed

    # Exclude orders whose delivery equals approval time.
    equal_timestamp_mask = (
        selected["order_approved_at"] == selected["order_delivered_customer_date"]
    )

    equal_timestamp_orders = int(equal_timestamp_mask.sum())

    selected = selected.loc[~equal_timestamp_mask].copy()

    if selected["order_id"].duplicated().any():
        raise ValueError("Duplicate order IDs detected after filtering.")

    if selected[list(TIMESTAMP_COLUMNS)].isna().any().any():
        raise ValueError("Invalid timestamps remain after order preprocessing.")

    if len(selected) != (
        eligibility_report["eligible_orders"] - equal_timestamp_orders
    ):
        raise ValueError("Order population reconciliation failed.")

    selected = selected.reset_index(drop=True)

    report = {
        "stage": "order_preprocessing",
        "original_orders": len(orders),
        "validation_eligibility": eligibility_report,
        "equal_approval_delivery_exclusions": (equal_timestamp_orders),
        "prepared_orders": len(selected),
        "excluded_orders": len(orders) - len(selected),
        "output_columns": selected.columns.tolist(),
        "target_only_columns": ["order_delivered_customer_date"],
    }

    return selected, report


def main() -> int:
    """Run order preprocessing and generate a transformation report."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    schemas = config["datasets"]

    orders = load_table(
        "orders",
        schemas,
        RAW_DATA_DIR,
    )

    order_items = load_table(
        "order_items",
        schemas,
        RAW_DATA_DIR,
    )

    prepared_orders, report = prepare_orders(
        orders,
        order_items,
        config["business_rules"]["delivered_status"],
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "order_preprocessing.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL ORDER PREPROCESSING")
    print("=" * 65)

    print(f"Original orders: {report['original_orders']:,}")

    print(
        f"Previously eligible orders: "
        f"{report['validation_eligibility']['eligible_orders']:,}"
    )

    print(
        f"Equal approval/delivery exclusions: "
        f"{report['equal_approval_delivery_exclusions']:,}"
    )

    print(f"Prepared orders: {report['prepared_orders']:,}")

    print(f"Excluded orders: {report['excluded_orders']:,}")

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)

    print(prepared_orders.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0 if not prepared_orders.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
