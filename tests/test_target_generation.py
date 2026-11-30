"""Unit tests for delivery-delay target generation."""

import pandas as pd
import pytest

from src.data.target_generation import (
    OUTPUT_COLUMNS,
    build_labeled_dataset,
    generate_delay_labels,
)


@pytest.fixture
def prepared_orders():
    """Provide historical orders with controlled delivery outcomes."""

    return pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O002",
                "O003",
            ],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-01-01 10:00:00",
                    "2018-01-01 10:00:00",
                    "2018-01-01 10:00:00",
                ]
            ),
            "order_approved_at": pd.to_datetime(
                [
                    "2018-01-01 12:00:00",
                    "2018-01-01 12:00:00",
                    "2018-01-01 12:00:00",
                ]
            ),
            "order_estimated_delivery_date": pd.to_datetime(
                [
                    "2018-01-05 00:00:00",
                    "2018-01-05 00:00:00",
                    "2018-01-05 00:00:00",
                ]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                [
                    "2018-01-04 15:00:00",
                    "2018-01-05 23:59:59",
                    "2018-01-06 00:00:00",
                ]
            ),
        }
    )


@pytest.fixture
def aggregated_orders():
    """Provide controlled order-level candidate features."""

    return pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O002",
                "O003",
            ],
            "total_items": [2, 1, 3],
            "unique_products": [2, 1, 2],
            "unique_sellers": [1, 1, 2],
            "unique_product_categories": [1, 1, 2],
            "dominant_product_category": [
                "electronics",
                "furniture",
                "electronics",
            ],
            "total_order_price": [
                300.0,
                200.0,
                500.0,
            ],
            "total_freight_value": [
                30.0,
                20.0,
                50.0,
            ],
            "total_product_weight_g": [
                1500.0,
                1000.0,
                3000.0,
            ],
            "total_product_volume_cm3": [
                5000.0,
                3000.0,
                9000.0,
            ],
            "min_shipping_distance_km": [
                100.0,
                200.0,
                300.0,
            ],
            "mean_shipping_distance_km": [
                100.0,
                200.0,
                400.0,
            ],
            "max_shipping_distance_km": [
                100.0,
                200.0,
                500.0,
            ],
            "distance_missing_ratio": [
                0.0,
                0.0,
                0.0,
            ],
            "weight_missing_ratio": [
                0.0,
                0.0,
                0.0,
            ],
            "volume_missing_ratio": [
                0.0,
                0.0,
                0.0,
            ],
        }
    )


def test_delivery_target_boundaries(
    prepared_orders,
):
    """Verify early, promised-day and late deliveries."""

    labels = generate_delay_labels(prepared_orders)

    assert labels["is_delayed"].tolist() == [
        0,
        0,
        1,
    ]

    assert str(labels["is_delayed"].dtype) == "int8"

    assert labels.loc[
        2,
        "label_available_at",
    ] == pd.Timestamp("2018-01-06 00:00:00")

    assert "order_delivered_customer_date" not in labels.columns


def test_approval_on_promised_day_allowed(
    prepared_orders,
):
    """Allow approval and delivery during the promised day."""

    prepared_orders.loc[
        0,
        "order_estimated_delivery_date",
    ] = pd.Timestamp("2018-01-01 00:00:00")

    prepared_orders.loc[
        0,
        "order_delivered_customer_date",
    ] = pd.Timestamp("2018-01-01 18:00:00")

    labels = generate_delay_labels(prepared_orders)

    assert (
        labels.loc[
            0,
            "is_delayed",
        ]
        == 0
    )


def test_successful_labeled_dataset(
    prepared_orders,
    aggregated_orders,
):
    """Verify feature-label alignment and output contracts."""

    # Reorder features to verify matching by identifier.
    reordered = aggregated_orders.iloc[::-1].reset_index(drop=True)

    # Introduce columns that must not be retained.
    reordered["order_status"] = "delivered"

    reordered["order_delivered_customer_date"] = "2018-01-10"

    labeled, report = build_labeled_dataset(
        prepared_orders,
        reordered,
    )

    assert len(labeled) == 3

    assert labeled["order_id"].is_unique

    assert labeled.columns.tolist() == list(OUTPUT_COLUMNS)

    assert len(labeled.columns) == 21

    indexed = labeled.set_index("order_id")

    assert (
        indexed.loc[
            "O001",
            "is_delayed",
        ]
        == 0
    )

    assert (
        indexed.loc[
            "O002",
            "is_delayed",
        ]
        == 0
    )

    assert (
        indexed.loc[
            "O003",
            "is_delayed",
        ]
        == 1
    )

    assert report["labeled_orders"] == 3

    assert report["candidate_feature_count"] == 15

    assert report["class_distribution"]["0"]["count"] == 2

    assert report["class_distribution"]["1"]["count"] == 1

    assert report["class_distribution"]["1"]["percentage"] == pytest.approx(33.3333)

    assert "order_status" not in labeled.columns

    assert "order_delivered_customer_date" not in labeled.columns

    assert "label_available_at" not in report["candidate_feature_columns"]

    assert "is_delayed" not in report["candidate_feature_columns"]


@pytest.mark.parametrize(
    "column",
    [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_estimated_delivery_date",
        "order_delivered_customer_date",
    ],
)
def test_missing_timestamps_rejected(
    prepared_orders,
    column,
):
    """Reject missing timestamps required for labeling."""

    prepared_orders.loc[
        0,
        column,
    ] = pd.NaT

    with pytest.raises(
        ValueError,
        match="Missing timestamps",
    ):
        generate_delay_labels(prepared_orders)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (
            "order_purchase_timestamp",
            "2018-01-01 13:00:00",
            "Purchase timestamps occur after approval",
        ),
        (
            "order_delivered_customer_date",
            "2018-01-01 11:00:00",
            "Delivery must occur strictly after approval",
        ),
        (
            "order_delivered_customer_date",
            "2018-01-01 12:00:00",
            "Delivery must occur strictly after approval",
        ),
        (
            "order_estimated_delivery_date",
            "2017-12-31 00:00:00",
            "Orders already overdue at approval",
        ),
    ],
)
def test_invalid_chronology_rejected(
    prepared_orders,
    column,
    value,
    message,
):
    """Reject invalid prospective prediction scenarios."""

    prepared_orders.loc[
        0,
        column,
    ] = pd.Timestamp(value)

    with pytest.raises(
        ValueError,
        match=message,
    ):
        generate_delay_labels(prepared_orders)


def test_non_datetime_values_rejected(
    prepared_orders,
):
    """Reject timestamps that have not been parsed."""

    prepared_orders["order_approved_at"] = prepared_orders["order_approved_at"].astype(
        "string"
    )

    with pytest.raises(
        ValueError,
        match="Expected datetime column",
    ):
        generate_delay_labels(prepared_orders)


def test_mismatched_order_populations_rejected(
    prepared_orders,
    aggregated_orders,
):
    """Reject equally sized datasets containing different orders."""

    aggregated_orders.loc[
        0,
        "order_id",
    ] = "UNKNOWN"

    with pytest.raises(
        ValueError,
        match="Feature and label populations do not match",
    ):
        build_labeled_dataset(
            prepared_orders,
            aggregated_orders,
        )


@pytest.mark.parametrize(
    "dataset_name",
    [
        "prepared_orders",
        "aggregated_orders",
    ],
)
def test_duplicate_order_identifiers_rejected(
    prepared_orders,
    aggregated_orders,
    dataset_name,
):
    """Prevent duplicate historical orders or feature records."""

    if dataset_name == "prepared_orders":
        prepared_orders = pd.concat(
            [
                prepared_orders,
                prepared_orders.iloc[[0]],
            ],
            ignore_index=True,
        )

    else:
        aggregated_orders = pd.concat(
            [
                aggregated_orders,
                aggregated_orders.iloc[[0]],
            ],
            ignore_index=True,
        )

    with pytest.raises(
        ValueError,
        match="Invalid primary key",
    ):
        build_labeled_dataset(
            prepared_orders,
            aggregated_orders,
        )


def test_original_datasets_not_modified(
    prepared_orders,
    aggregated_orders,
):
    """Ensure target generation preserves its input datasets."""

    original_orders = prepared_orders.copy(deep=True)

    original_features = aggregated_orders.copy(deep=True)

    build_labeled_dataset(
        prepared_orders,
        aggregated_orders,
    )

    pd.testing.assert_frame_equal(
        prepared_orders,
        original_orders,
    )

    pd.testing.assert_frame_equal(
        aggregated_orders,
        original_features,
    )


def test_timezone_aware_timestamps_rejected(
    prepared_orders,
):
    """Reject unexpected timezone-aware source timestamps."""

    prepared_orders["order_approved_at"] = prepared_orders[
        "order_approved_at"
    ].dt.tz_localize("UTC")

    with pytest.raises(
        ValueError,
        match="Unexpected timezone-aware timestamps",
    ):
        generate_delay_labels(prepared_orders)


def test_missing_feature_columns_rejected(
    prepared_orders,
    aggregated_orders,
):
    """Reject incomplete aggregated feature contracts."""

    incomplete = aggregated_orders.drop(columns="total_items")

    with pytest.raises(
        ValueError,
        match="Missing aggregated feature columns",
    ):
        build_labeled_dataset(
            prepared_orders,
            incomplete,
        )
