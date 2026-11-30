"""Test the processed dataset quality gate."""

import pandas as pd
import pytest

from src.data import processed_validation as validation
from src.data.target_generation import OUTPUT_COLUMNS

EXPECTED_IDS = (
    "O001",
    "O002",
    "O003",
)

EXPECTED_ITEM_COUNT = 5


@pytest.fixture
def dataset():
    """Provide a valid labeled dataset with missing measurements."""

    nan = float("nan")

    return pd.DataFrame(
        {
            "order_id": list(EXPECTED_IDS),
            "total_items": [2, 2, 1],
            "unique_products": [2, 1, 1],
            "unique_sellers": [1, 2, 1],
            "unique_product_categories": [1, 1, 1],
            "dominant_product_category": [
                "electronics",
                "furniture",
                "unknown",
            ],
            "total_order_price": [
                300.0,
                200.0,
                100.0,
            ],
            "total_freight_value": [
                30.0,
                20.0,
                10.0,
            ],
            "total_product_weight_g": [
                1500.0,
                nan,
                nan,
            ],
            "total_product_volume_cm3": [
                5000.0,
                nan,
                nan,
            ],
            "min_shipping_distance_km": [
                100.0,
                250.0,
                nan,
            ],
            "mean_shipping_distance_km": [
                150.0,
                250.0,
                nan,
            ],
            "max_shipping_distance_km": [
                200.0,
                250.0,
                nan,
            ],
            "distance_missing_ratio": [
                0.0,
                0.5,
                1.0,
            ],
            "weight_missing_ratio": [
                0.0,
                0.5,
                1.0,
            ],
            "volume_missing_ratio": [
                0.0,
                0.5,
                1.0,
            ],
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01 10:00:00"] * 3),
            "order_approved_at": pd.to_datetime(["2018-01-01 12:00:00"] * 3),
            "order_estimated_delivery_date": pd.to_datetime(
                ["2018-01-05 00:00:00"] * 3
            ),
            "label_available_at": pd.to_datetime(
                [
                    "2018-01-05 23:59:59",
                    "2018-01-06 00:00:00",
                    "2018-01-04 15:00:00",
                ]
            ),
            "is_delayed": pd.Series(
                [0, 1, 0],
                dtype="int8",
            ),
        }
    )[list(OUTPUT_COLUMNS)]


def validate(dataset):
    """Execute validation using the expected test population."""

    return validation.validate_processed_dataset(
        dataset,
        EXPECTED_IDS,
        EXPECTED_ITEM_COUNT,
    )


def assert_failed(report, check):
    """Verify that a specific validation failure blocks export."""

    assert report["status"] == "failed"

    assert report["allow_export"] is False

    assert check in report["failed_checks"]


def test_valid_dataset(dataset):
    """Verify that a valid historical dataset passes the quality gate."""

    report = validate(dataset)

    assert report["status"] == "passed"

    assert report["allow_export"] is True

    assert report["failed_checks"] == []

    assert report["checks_executed"] == 30


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "reordered",
    ],
)
def test_schema_rejected(dataset, change):
    """Reject datasets violating the expected output schema."""

    if change == "missing":
        dataset = dataset.drop(columns="total_items")

    elif change == "extra":
        dataset["order_delivered_customer_date"] = dataset["label_available_at"]

    else:
        dataset = dataset[dataset.columns[::-1]]

    assert_failed(
        validate(dataset),
        "schema",
    )


@pytest.mark.parametrize(
    ("column", "row", "value", "check"),
    [
        (
            "order_id",
            1,
            "O001",
            "order_key",
        ),
        (
            "order_id",
            1,
            " ",
            "order_key",
        ),
        (
            "order_id",
            1,
            "UNKNOWN",
            "order_population",
        ),
        (
            "total_items",
            0,
            3,
            "item_reconciliation",
        ),
        (
            "unique_sellers",
            0,
            3,
            "distinct_counts",
        ),
        (
            "weight_missing_ratio",
            1,
            1.1,
            "ratio_range",
        ),
        (
            "weight_missing_ratio",
            1,
            0.3,
            "ratio_item_consistency",
        ),
        (
            "total_product_weight_g",
            1,
            500.0,
            "physical_completeness",
        ),
        (
            "total_product_volume_cm3",
            0,
            0.0,
            "physical_positive",
        ),
        (
            "max_shipping_distance_km",
            2,
            10.0,
            "distance_completeness",
        ),
        (
            "mean_shipping_distance_km",
            0,
            300.0,
            "distance_order",
        ),
        (
            "total_order_price",
            0,
            -1.0,
            "commercial_nonnegative",
        ),
        (
            "total_freight_value",
            0,
            float("inf"),
            "numeric_values",
        ),
        (
            "total_order_price",
            0,
            float("nan"),
            "numeric_values",
        ),
        (
            "is_delayed",
            0,
            2,
            "binary_target",
        ),
        (
            "is_delayed",
            1,
            0,
            "both_target_classes",
        ),
        (
            "is_delayed",
            0,
            1,
            "target_matches_dates",
        ),
        (
            "order_approved_at",
            0,
            pd.NaT,
            "timestamp_completeness",
        ),
        (
            "order_purchase_timestamp",
            0,
            pd.Timestamp("2018-01-02"),
            "purchase_before_approval",
        ),
        (
            "label_available_at",
            0,
            pd.Timestamp("2018-01-01 12:00"),
            "delivery_after_approval",
        ),
        (
            "order_estimated_delivery_date",
            0,
            pd.Timestamp("2017-12-31"),
            "approval_not_overdue",
        ),
    ],
)
def test_invalid_values(
    dataset,
    column,
    row,
    value,
    check,
):
    """Verify that individual data violations block dataset export."""

    dataset.loc[
        row,
        column,
    ] = value

    report = validate(dataset)

    assert_failed(
        report,
        check,
    )


def test_timezone_rejected(dataset):
    """Reject unexpected timezone-aware historical timestamps."""

    dataset["order_approved_at"] = dataset["order_approved_at"].dt.tz_localize("UTC")

    assert_failed(
        validate(dataset),
        "timestamp_dtypes",
    )


def test_invalid_numeric_dtype(dataset):
    """Reject numerical features stored as strings."""

    dataset["total_order_price"] = dataset["total_order_price"].astype("string")

    assert_failed(
        validate(dataset),
        "numeric_dtypes",
    )


def test_empty_dataset_rejected(dataset):
    """Prevent exporting an empty historical dataset."""

    empty = dataset.iloc[0:0]

    assert_failed(
        validate(empty),
        "nonempty",
    )


def test_input_not_modified(dataset):
    """Verify that validation does not mutate the original dataset."""

    original = dataset.copy(deep=True)

    validate(dataset)

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )


def test_leakage_allowlist_rejected(
    dataset,
    monkeypatch,
):
    """Ensure historical outcome metadata cannot become model input."""

    invalid_features = (
        *validation.CANDIDATE_FEATURE_COLUMNS[:-1],
        "label_available_at",
    )

    monkeypatch.setattr(
        validation,
        "CANDIDATE_FEATURE_COLUMNS",
        invalid_features,
    )

    assert_failed(
        validate(dataset),
        "feature_allowlist",
    )
