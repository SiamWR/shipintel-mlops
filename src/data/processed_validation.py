"""Validate the labeled ShipIntel dataset before export."""

import json
from collections.abc import Iterable

import numpy as np
import pandas as pd
import yaml

from src.data.data_integration import build_integrated_dataset
from src.data.order_aggregation import aggregate_orders
from src.data.target_generation import (
    CANDIDATE_FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    TARGET_COLUMN,
    TEMPORAL_METADATA_COLUMNS,
    build_labeled_dataset,
)
from src.data.validation import (
    REPORT_DIR,
    SCHEMA_PATH,
)

COUNT_COLUMNS = (
    "total_items",
    "unique_products",
    "unique_sellers",
    "unique_product_categories",
)

COMMERCIAL_COLUMNS = (
    "total_order_price",
    "total_freight_value",
)

PHYSICAL_COLUMNS = (
    "total_product_weight_g",
    "total_product_volume_cm3",
)

DISTANCE_COLUMNS = (
    "min_shipping_distance_km",
    "mean_shipping_distance_km",
    "max_shipping_distance_km",
)

RATIO_COLUMNS = (
    "distance_missing_ratio",
    "weight_missing_ratio",
    "volume_missing_ratio",
)

NUMERIC_COLUMNS = (
    *COUNT_COLUMNS,
    *COMMERCIAL_COLUMNS,
    *PHYSICAL_COLUMNS,
    *DISTANCE_COLUMNS,
    *RATIO_COLUMNS,
)

OPTIONAL_NUMERIC_COLUMNS = {
    *PHYSICAL_COLUMNS,
    *DISTANCE_COLUMNS,
}

CATEGORY_COLUMN = "dominant_product_category"

MAX_DISTANCE_KM = np.pi * 6371.0088

TOLERANCE = 1e-8


def validate_processed_dataset(
    dataset: pd.DataFrame,
    expected_order_ids: Iterable[str],
    expected_item_count: int,
) -> dict:
    """Check schema, features, labels and population consistency."""

    expected_ids = list(expected_order_ids)

    checks = {}

    def record(
        name: str,
        passed: bool,
        invalid_rows: int | None = None,
    ) -> None:
        """Record the result of an individual validation check."""

        result = {"status": "passed" if passed else "failed"}

        if invalid_rows is not None:
            result["invalid_rows"] = invalid_rows

        checks[name] = result

    def check_rows(
        name: str,
        invalid_mask,
    ) -> None:
        """Record the number of rows violating a validation rule."""

        count = int(np.count_nonzero(invalid_mask))

        record(
            name,
            count == 0,
            count,
        )

    def finish() -> dict:
        """Construct the consolidated quality-gate report."""

        failed = [
            name for name, result in checks.items() if result["status"] == "failed"
        ]

        return {
            "stage": "processed_dataset_validation",
            "status": "failed" if failed else "passed",
            "allow_export": not failed,
            "dataset_rows": len(dataset),
            "expected_orders": len(expected_ids),
            "expected_order_items": expected_item_count,
            "output_column_count": len(dataset.columns),
            "checks_executed": len(checks),
            "failed_checks": failed,
            "checks": checks,
        }

    # ---------------------------------------------------------
    # 1. Structural validation
    # ---------------------------------------------------------

    record(
        "schema",
        list(dataset.columns) == list(OUTPUT_COLUMNS),
    )

    record(
        "nonempty",
        not dataset.empty,
    )

    record(
        "reference_population",
        bool(expected_ids)
        and all(isinstance(key, str) and key.strip() for key in expected_ids)
        and len(set(expected_ids)) == len(expected_ids)
        and expected_item_count >= len(expected_ids),
    )

    record(
        "feature_allowlist",
        len(CANDIDATE_FEATURE_COLUMNS) == 15
        and set(CANDIDATE_FEATURE_COLUMNS) == {*NUMERIC_COLUMNS, CATEGORY_COLUMN}
        and not set(CANDIDATE_FEATURE_COLUMNS).intersection(
            {
                "order_id",
                TARGET_COLUMN,
                *TEMPORAL_METADATA_COLUMNS,
            }
        ),
    )

    # Structural failures block further validation.
    if any(result["status"] == "failed" for result in checks.values()):
        return finish()

    # ---------------------------------------------------------
    # 2. Data type validation
    # ---------------------------------------------------------

    record(
        "text_dtypes",
        all(
            pd.api.types.is_string_dtype(dataset[column])
            for column in ("order_id", CATEGORY_COLUMN)
        ),
    )

    record(
        "numeric_dtypes",
        all(
            pd.api.types.is_integer_dtype(dataset[column])
            or pd.api.types.is_float_dtype(dataset[column])
            for column in NUMERIC_COLUMNS
        )
        and all(
            pd.api.types.is_integer_dtype(dataset[column]) for column in COUNT_COLUMNS
        ),
    )

    record(
        "target_dtype",
        str(dataset[TARGET_COLUMN].dtype) == "int8",
    )

    record(
        "timestamp_dtypes",
        all(
            pd.api.types.is_datetime64_any_dtype(dataset[column].dtype)
            and dataset[column].dt.tz is None
            for column in TEMPORAL_METADATA_COLUMNS
        ),
    )

    # Invalid types prevent safe numerical and temporal checks.
    if any(result["status"] == "failed" for result in checks.values()):
        return finish()

    # ---------------------------------------------------------
    # 3. Identifier and population validation
    # ---------------------------------------------------------

    order_ids = dataset["order_id"].astype("string")

    check_rows(
        "order_key",
        order_ids.isna()
        | order_ids.str.strip().eq("").fillna(False)
        | order_ids.duplicated(keep=False),
    )

    categories = dataset[CATEGORY_COLUMN].astype("string")

    check_rows(
        "category_complete",
        categories.isna() | categories.str.strip().eq("").fillna(False),
    )

    record(
        "order_population",
        len(dataset) == len(expected_ids)
        and set(order_ids.dropna()) == set(expected_ids),
    )

    # ---------------------------------------------------------
    # 4. Numeric completeness and finiteness
    # ---------------------------------------------------------

    values = {
        column: dataset[column].to_numpy(
            dtype=float,
            na_value=np.nan,
        )
        for column in NUMERIC_COLUMNS
    }

    invalid_numeric = np.zeros(
        len(dataset),
        dtype=bool,
    )

    for column, array in values.items():
        # Infinite values are never permitted.
        invalid_numeric |= np.isinf(array)

        # Only designated optional measurements may be missing.
        if column not in OPTIONAL_NUMERIC_COLUMNS:
            invalid_numeric |= np.isnan(array)

    check_rows(
        "numeric_values",
        invalid_numeric,
    )

    check_rows(
        "timestamp_completeness",
        dataset[list(TEMPORAL_METADATA_COLUMNS)].isna().any(axis=1),
    )

    if (
        checks["numeric_values"]["status"] == "failed"
        or checks["timestamp_completeness"]["status"] == "failed"
    ):
        return finish()

    # ---------------------------------------------------------
    # 5. Order complexity validation
    # ---------------------------------------------------------

    total_items = values["total_items"]

    counts = np.column_stack([values[column] for column in COUNT_COLUMNS])

    check_rows(
        "positive_counts",
        (counts < 1).any(axis=1),
    )

    check_rows(
        "distinct_counts",
        (counts[:, 1:] > total_items[:, None]).any(axis=1),
    )

    record(
        "item_reconciliation",
        sum(int(value) for value in dataset["total_items"]) == expected_item_count,
    )

    # ---------------------------------------------------------
    # 6. Commercial validation
    # ---------------------------------------------------------

    commercial = np.column_stack([values[column] for column in COMMERCIAL_COLUMNS])

    check_rows(
        "commercial_nonnegative",
        (commercial < 0).any(axis=1),
    )

    # ---------------------------------------------------------
    # 7. Missing-ratio validation
    # ---------------------------------------------------------

    ratios = np.column_stack([values[column] for column in RATIO_COLUMNS])

    check_rows(
        "ratio_range",
        ((ratios < 0) | (ratios > 1)).any(axis=1),
    )

    if (
        checks["ratio_range"]["status"] == "failed"
        or checks["positive_counts"]["status"] == "failed"
    ):
        return finish()

    missing_counts = ratios * total_items[:, None]

    check_rows(
        "ratio_item_consistency",
        (
            ~np.isclose(
                missing_counts,
                np.rint(missing_counts),
                rtol=0,
                atol=TOLERANCE,
            )
        ).any(axis=1),
    )

    # ---------------------------------------------------------
    # 8. Physical measurement validation
    # ---------------------------------------------------------

    weight = values["total_product_weight_g"]

    volume = values["total_product_volume_cm3"]

    check_rows(
        "physical_positive",
        (weight <= 0) | (volume <= 0),
    )

    check_rows(
        "physical_completeness",
        (np.isnan(weight) != (values["weight_missing_ratio"] > 0))
        | (np.isnan(volume) != (values["volume_missing_ratio"] > 0)),
    )

    # ---------------------------------------------------------
    # 9. Geographic validation
    # ---------------------------------------------------------

    distances = np.column_stack([values[column] for column in DISTANCE_COLUMNS])

    distance_missing = np.isnan(distances)

    all_expected_missing = values["distance_missing_ratio"] == 1

    valid_presence = np.where(
        all_expected_missing,
        distance_missing.all(axis=1),
        ~distance_missing.any(axis=1),
    )

    check_rows(
        "distance_completeness",
        ~valid_presence,
    )

    check_rows(
        "distance_range",
        ((distances < 0) | (distances > MAX_DISTANCE_KM + TOLERANCE)).any(axis=1),
    )

    minimum, mean, maximum = distances.T

    check_rows(
        "distance_order",
        (minimum > mean + TOLERANCE) | (mean > maximum + TOLERANCE),
    )

    # ---------------------------------------------------------
    # 10. Temporal validation
    # ---------------------------------------------------------

    purchase = dataset["order_purchase_timestamp"]

    approval = dataset["order_approved_at"]

    estimated = dataset["order_estimated_delivery_date"]

    delivery = dataset["label_available_at"]

    target = dataset[TARGET_COLUMN]

    check_rows(
        "purchase_before_approval",
        purchase > approval,
    )

    check_rows(
        "delivery_after_approval",
        delivery <= approval,
    )

    check_rows(
        "approval_not_overdue",
        approval.dt.normalize() > estimated.dt.normalize(),
    )

    # ---------------------------------------------------------
    # 11. Target validation
    # ---------------------------------------------------------

    check_rows(
        "binary_target",
        ~target.isin([0, 1]),
    )

    record(
        "both_target_classes",
        set(target.unique()) == {0, 1},
    )

    # Independently recalculate the expected historical labels.
    expected_target = (delivery.dt.normalize() > estimated.dt.normalize()).astype(
        "int8"
    )

    check_rows(
        "target_matches_dates",
        target.ne(expected_target),
    )

    return finish()


def main() -> int:
    """Build the historical dataset and validate it without exporting."""

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Execute the existing integration workflow.
    prepared_orders, integrated_items, _ = build_integrated_dataset(config)

    # Construct order-level candidate features.
    aggregated_orders, _ = aggregate_orders(integrated_items)

    # Generate the labeled historical dataset.
    labeled, _ = build_labeled_dataset(
        prepared_orders,
        aggregated_orders,
    )

    # Execute the processed dataset quality gate.
    report = validate_processed_dataset(
        labeled,
        prepared_orders["order_id"],
        len(integrated_items),
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "processed_dataset_validation.json"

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

    print("SHIPINTEL PROCESSED DATASET VALIDATION")

    print(f"Dataset rows: {report['dataset_rows']:,}")

    print(f"Output columns: {report['output_column_count']}")

    for name, result in report["checks"].items():
        print(f"{name}: {result['status'].upper()}")

    print(f"Checks executed: {report['checks_executed']}")

    print(f"Failed checks: {len(report['failed_checks'])}")

    print(f"QUALITY GATE: {report['status'].upper()}")

    print(f"Export allowed: {report['allow_export']}")

    print(f"Report saved to: {report_path}")

    return 0 if report["allow_export"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
