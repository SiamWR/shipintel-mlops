"""Generate delivery-delay labels and construct a historical dataset."""

import json

import pandas as pd
import yaml

from src.data.data_integration import (
    build_integrated_dataset,
    require_unique_key,
)
from src.data.order_aggregation import (
    OUTPUT_COLUMNS as AGGREGATION_COLUMNS,
)
from src.data.order_aggregation import aggregate_orders
from src.data.validation import (
    REPORT_DIR,
    SCHEMA_PATH,
)

TARGET_COLUMN = "is_delayed"


REQUIRED_ORDER_COLUMNS = (
    "order_id",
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


TEMPORAL_METADATA_COLUMNS = (
    "order_purchase_timestamp",
    "order_approved_at",
    "order_estimated_delivery_date",
    "label_available_at",
)


CANDIDATE_FEATURE_COLUMNS = tuple(
    column for column in AGGREGATION_COLUMNS if column != "order_id"
)


OUTPUT_COLUMNS = (
    *AGGREGATION_COLUMNS,
    *TEMPORAL_METADATA_COLUMNS,
    TARGET_COLUMN,
)


def generate_delay_labels(
    prepared_orders: pd.DataFrame,
) -> pd.DataFrame:
    """Generate binary delivery-delay labels from eligible orders."""

    if prepared_orders.empty:
        raise ValueError("No prepared orders available for target generation.")

    missing_columns = [
        column
        for column in REQUIRED_ORDER_COLUMNS
        if column not in prepared_orders.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing target-generation columns: {missing_columns}")

    require_unique_key(
        prepared_orders,
        ["order_id"],
        "target_generation_input",
    )

    selected = prepared_orders[list(REQUIRED_ORDER_COLUMNS)].copy()

    # Verify that timestamps have already been parsed.
    for column in TIMESTAMP_COLUMNS:
        series = selected[column]

        if not pd.api.types.is_datetime64_any_dtype(series.dtype):
            raise ValueError(f"Expected datetime column: '{column}'.")

        if series.dt.tz is not None:
            raise ValueError(f"Unexpected timezone-aware timestamps in '{column}'.")

        if series.isna().any():
            raise ValueError(f"Missing timestamps in '{column}'.")

    purchase = selected["order_purchase_timestamp"]

    approval = selected["order_approved_at"]

    estimated = selected["order_estimated_delivery_date"]

    delivery = selected["order_delivered_customer_date"]

    # Enforce chronological consistency.
    if (purchase > approval).any():
        raise ValueError("Purchase timestamps occur after approval.")

    if (delivery <= approval).any():
        raise ValueError("Delivery must occur strictly after approval.")

    # Exclude prediction points that are already overdue.
    if (approval.dt.normalize() > estimated.dt.normalize()).any():
        raise ValueError("Orders already overdue at approval detected.")

    # Generate the binary target using calendar dates.
    selected[TARGET_COLUMN] = (
        delivery.dt.normalize() > estimated.dt.normalize()
    ).astype("int8")

    # Preserve label availability for chronological splitting.
    selected = selected.rename(
        columns={"order_delivered_customer_date": ("label_available_at")}
    )

    label_columns = [
        "order_id",
        *TEMPORAL_METADATA_COLUMNS,
        TARGET_COLUMN,
    ]

    labels = selected[label_columns].copy()

    # Verify that all generated labels are binary.
    if not labels[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Non-binary target values detected.")

    if len(labels) != len(prepared_orders):
        raise ValueError("Target population reconciliation failed.")

    return labels.reset_index(drop=True)


def build_labeled_dataset(
    prepared_orders: pd.DataFrame,
    aggregated_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Combine aggregated features and historical delivery labels."""

    if aggregated_orders.empty:
        raise ValueError("No aggregated orders available.")

    missing_columns = [
        column
        for column in AGGREGATION_COLUMNS
        if column not in aggregated_orders.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing aggregated feature columns: {missing_columns}")

    require_unique_key(
        aggregated_orders,
        ["order_id"],
        "labeled_dataset_features",
    )

    # Retain only approved aggregation columns.
    features = aggregated_orders[list(AGGREGATION_COLUMNS)].copy()

    # Generate labels independently of model features.
    labels = generate_delay_labels(prepared_orders)

    feature_ids = set(features["order_id"])

    label_ids = set(labels["order_id"])

    # Ensure both datasets represent the same population.
    if feature_ids != label_ids:
        missing_labels = len(feature_ids - label_ids)

        missing_features = len(label_ids - feature_ids)

        raise ValueError(
            "Feature and label populations do not match. "
            f"Orders without labels: {missing_labels}; "
            f"orders without features: {missing_features}."
        )

    # Join features and labels using a strict one-to-one relationship.
    labeled = features.merge(
        labels,
        on="order_id",
        how="left",
        validate="one_to_one",
        indicator="_label_match",
    )

    if not labeled["_label_match"].eq("both").all():
        raise ValueError("Unmatched labels detected.")

    labeled = labeled.drop(columns="_label_match")

    # Enforce the final output column contract.
    labeled = labeled[list(OUTPUT_COLUMNS)].copy()

    require_unique_key(
        labeled,
        ["order_id"],
        "labeled_dataset_output",
    )

    # Verify population consistency.
    if len(labeled) != len(features):
        raise ValueError("Labeled dataset row-count reconciliation failed.")

    if len(labeled) != len(labels):
        raise ValueError("Label-count reconciliation failed.")

    if labeled[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target labels detected.")

    if not labeled[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    # Calculate the actual class distribution.
    on_time_orders = int(labeled[TARGET_COLUMN].eq(0).sum())

    delayed_orders = int(labeled[TARGET_COLUMN].eq(1).sum())

    total_orders = len(labeled)

    if total_orders != (on_time_orders + delayed_orders):
        raise ValueError("Target class reconciliation failed.")

    delay_rate = delayed_orders / total_orders * 100

    on_time_rate = on_time_orders / total_orders * 100

    report = {
        "stage": "target_generation",
        "prepared_orders": len(prepared_orders),
        "aggregated_orders": len(aggregated_orders),
        "labeled_orders": total_orders,
        "output_column_count": len(labeled.columns),
        "candidate_feature_count": len(CANDIDATE_FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "target_dtype": str(labeled[TARGET_COLUMN].dtype),
        "target_definition": (
            "Actual delivery calendar date is later "
            "than estimated delivery calendar date"
        ),
        "class_distribution": {
            "0": {
                "label": "on_time",
                "count": on_time_orders,
                "percentage": round(on_time_rate, 4),
            },
            "1": {
                "label": "delayed",
                "count": delayed_orders,
                "percentage": round(delay_rate, 4),
            },
        },
        "prediction_timestamp": "order_approved_at",
        "label_availability_column": "label_available_at",
        "label_availability_policy": ("conservative_completed_delivery_timestamp"),
        "missing_target_rows": int(labeled[TARGET_COLUMN].isna().sum()),
        "candidate_feature_columns": list(CANDIDATE_FEATURE_COLUMNS),
        "metadata_columns": [
            "order_id",
            *TEMPORAL_METADATA_COLUMNS,
        ],
        "excluded_from_model_inputs": [
            "order_id",
            *TEMPORAL_METADATA_COLUMNS,
            TARGET_COLUMN,
        ],
        "output_columns": labeled.columns.tolist(),
    }

    return labeled.reset_index(drop=True), report


def main() -> int:
    """Execute target generation and save the resulting report."""

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Reuse the complete integration workflow.
    prepared_orders, integrated_items, _ = build_integrated_dataset(config)

    # Generate order-level candidate features.
    aggregated_orders, _ = aggregate_orders(integrated_items)

    # Generate labels and combine them with features.
    labeled, report = build_labeled_dataset(
        prepared_orders,
        aggregated_orders,
    )

    # Create the report directory.
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "target_generation.json"

    # Save the target-generation report.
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
    print("SHIPINTEL DELIVERY DELAY TARGET GENERATION")
    print("=" * 65)

    print(f"Prepared orders: {report['prepared_orders']:,}")

    print(f"Aggregated orders: {report['aggregated_orders']:,}")

    print(f"Labeled orders: {report['labeled_orders']:,}")

    print(f"Output columns: {report['output_column_count']}")

    print(f"Candidate features: {report['candidate_feature_count']}")

    print(f"Target column: {report['target_column']}")

    print(f"Target dtype: {report['target_dtype']}")

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    for target_value, details in report["class_distribution"].items():
        print(
            f"Class {target_value} "
            f"({details['label']}): "
            f"{details['count']:,} orders "
            f"({details['percentage']:.4f}%)"
        )

    print(f"\nMissing target rows: {report['missing_target_rows']}")

    print("\nLABELED DATASET SAMPLE")
    print("-" * 65)

    sample_columns = [
        "order_id",
        "total_items",
        "total_order_price",
        "max_shipping_distance_km",
        "order_approved_at",
        TARGET_COLUMN,
    ]

    print(labeled[sample_columns].head(5).to_string(index=False))

    print("\nOUTPUT DATA TYPES")
    print("-" * 65)

    print(labeled.dtypes.to_string())

    print(f"\nReport saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
