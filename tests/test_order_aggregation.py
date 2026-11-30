"""Unit tests for order-level feature aggregation."""

import pandas as pd
import pytest

from src.data.order_aggregation import aggregate_orders


@pytest.fixture
def integrated_items():
    """Provide controlled integrated order-item records."""

    return pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O001",
                "O002",
            ],
            "order_item_id": [
                "1",
                "2",
                "1",
            ],
            "product_id": [
                "P001",
                "P002",
                "P003",
            ],
            "seller_id": [
                "S001",
                "S002",
                "S001",
            ],
            "product_category": [
                "furniture",
                "electronics",
                "electronics",
            ],
            "price": [
                100.0,
                200.0,
                300.0,
            ],
            "freight_value": [
                10.0,
                20.0,
                30.0,
            ],
            "product_weight_g": [
                500.0,
                1000.0,
                1500.0,
            ],
            "product_volume_cm3": [
                2000.0,
                3000.0,
                5000.0,
            ],
            "shipping_distance_km": [
                100.0,
                300.0,
                200.0,
            ],
        }
    )


def test_successful_order_aggregation(
    integrated_items,
):
    """Verify order counts and aggregated numerical features."""

    result, report = aggregate_orders(integrated_items)

    order = result.set_index("order_id").loc["O001"]

    assert len(result) == 2

    assert result["order_id"].is_unique

    assert order["total_items"] == 2

    assert order["unique_products"] == 2

    assert order["unique_sellers"] == 2

    assert order["unique_product_categories"] == 2

    assert order["total_order_price"] == pytest.approx(300.0)

    assert order["total_freight_value"] == pytest.approx(30.0)

    assert order["total_product_weight_g"] == pytest.approx(1500.0)

    assert order["total_product_volume_cm3"] == pytest.approx(5000.0)

    assert order["min_shipping_distance_km"] == pytest.approx(100.0)

    assert order["mean_shipping_distance_km"] == pytest.approx(200.0)

    assert order["max_shipping_distance_km"] == pytest.approx(300.0)

    assert report["total_items_reconciled"] == 3

    assert report["aggregated_orders"] == 2


def test_partial_missing_measurements(
    integrated_items,
):
    """Preserve uncertainty in partially observed orders."""

    integrated_items.loc[
        1,
        [
            "product_weight_g",
            "product_volume_cm3",
            "shipping_distance_km",
        ],
    ] = float("nan")

    result, report = aggregate_orders(integrated_items)

    order = result.set_index("order_id").loc["O001"]

    assert pd.isna(order["total_product_weight_g"])

    assert pd.isna(order["total_product_volume_cm3"])

    assert order["weight_missing_ratio"] == 0.5

    assert order["volume_missing_ratio"] == 0.5

    assert order["distance_missing_ratio"] == 0.5

    assert order["mean_shipping_distance_km"] == pytest.approx(100.0)

    assert report["orders_with_missing_distance"] == 1


def test_all_measurements_missing(
    integrated_items,
):
    """Ensure completely missing measurements do not become zero."""

    integrated_items.loc[
        2,
        [
            "product_weight_g",
            "product_volume_cm3",
            "shipping_distance_km",
        ],
    ] = float("nan")

    result, report = aggregate_orders(integrated_items)

    order = result.set_index("order_id").loc["O002"]

    assert pd.isna(order["total_product_weight_g"])

    assert pd.isna(order["total_product_volume_cm3"])

    assert pd.isna(order["min_shipping_distance_km"])

    assert pd.isna(order["mean_shipping_distance_km"])

    assert pd.isna(order["max_shipping_distance_km"])

    assert order["weight_missing_ratio"] == 1.0

    assert order["volume_missing_ratio"] == 1.0

    assert order["distance_missing_ratio"] == 1.0

    assert report["orders_with_all_distances_missing"] == 1


def test_dominant_category_tie_break(
    integrated_items,
):
    """Verify deterministic category selection."""

    original, _ = aggregate_orders(integrated_items)

    reversed_items = integrated_items.iloc[::-1].reset_index(drop=True)

    reordered, _ = aggregate_orders(reversed_items)

    original_category = original.set_index("order_id").loc[
        "O001",
        "dominant_product_category",
    ]

    reordered_category = reordered.set_index("order_id").loc[
        "O001",
        "dominant_product_category",
    ]

    assert original_category == "electronics"

    assert reordered_category == original_category


def test_most_frequent_category_selected(
    integrated_items,
):
    """Verify that category frequency takes precedence over sorting."""

    extra_item = integrated_items.iloc[[0]].copy()

    extra_item["order_item_id"] = "3"

    items = pd.concat(
        [
            integrated_items,
            extra_item,
        ],
        ignore_index=True,
    )

    result, _ = aggregate_orders(items)

    order = result.set_index("order_id").loc["O001"]

    assert order["total_items"] == 3

    assert order["unique_products"] == 2

    assert order["dominant_product_category"] == "furniture"


def test_duplicate_item_keys_rejected(
    integrated_items,
):
    """Prevent duplicated items from corrupting order totals."""

    duplicated = pd.concat(
        [
            integrated_items,
            integrated_items.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Invalid primary key",
    ):
        aggregate_orders(duplicated)


@pytest.mark.parametrize(
    ("column", "invalid_value"),
    [
        ("price", float("nan")),
        ("shipping_distance_km", -100.0),
        ("product_weight_g", float("inf")),
    ],
)
def test_invalid_numeric_values_rejected(
    integrated_items,
    column,
    invalid_value,
):
    """Reject invalid values before aggregation."""

    integrated_items.loc[
        0,
        column,
    ] = invalid_value

    with pytest.raises(
        ValueError,
        match="Invalid aggregation values",
    ):
        aggregate_orders(integrated_items)


def test_missing_product_category_rejected(
    integrated_items,
):
    """Reject incomplete categorical information."""

    integrated_items.loc[
        0,
        "product_category",
    ] = None

    with pytest.raises(
        ValueError,
        match="Missing required values",
    ):
        aggregate_orders(integrated_items)


def test_empty_input_rejected(
    integrated_items,
):
    """Reject aggregation without any order items."""

    empty = integrated_items.iloc[0:0]

    with pytest.raises(
        ValueError,
        match="No integrated order items",
    ):
        aggregate_orders(empty)


def test_original_data_not_modified(
    integrated_items,
):
    """Ensure aggregation does not mutate its input."""

    original = integrated_items.copy(deep=True)

    aggregate_orders(integrated_items)

    pd.testing.assert_frame_equal(
        integrated_items,
        original,
    )
