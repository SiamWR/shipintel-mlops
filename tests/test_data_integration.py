"""Unit tests for relational data integration."""

import pandas as pd
import pytest

from src.data.data_integration import integrate_order_items


@pytest.fixture
def tables():
    """Provide controlled relational datasets for integration."""

    return {
        "orders": pd.DataFrame(
            {
                "order_id": ["O001"],
                "customer_id": ["C001"],
                "order_delivered_customer_date": ["2018-01-05 12:00:00"],
            }
        ),
        "order_items": pd.DataFrame(
            {
                "order_id": ["O001", "O001", "O002"],
                "order_item_id": ["1", "2", "1"],
                "product_id": ["P001", "P001", "P001"],
                "seller_id": ["S001", "S001", "S001"],
                "price": ["100", "200", "300"],
                "freight_value": ["10", "20", "30"],
            }
        ),
        "customers": pd.DataFrame(
            {
                "customer_id": ["C001"],
                "customer_zip_prefix": ["01234"],
                "customer_city": ["A"],
                "customer_state": ["SP"],
                "customer_latitude": [0.0],
                "customer_longitude": [0.0],
            }
        ),
        "products": pd.DataFrame(
            {
                "product_id": ["P001"],
                "product_category": ["electronics"],
                "product_weight_g": [500.0],
                "product_length_cm": [30.0],
                "product_height_cm": [10.0],
                "product_width_cm": [20.0],
                "product_volume_cm3": [6000.0],
            }
        ),
        "sellers": pd.DataFrame(
            {
                "seller_id": ["S001"],
                "seller_zip_prefix": ["56789"],
                "seller_city": ["B"],
                "seller_state": ["RJ"],
                "seller_latitude": [0.0],
                "seller_longitude": [1.0],
            }
        ),
    }


def test_successful_integration(tables):
    """Verify joins, numeric conversion and distance calculation."""

    result, report = integrate_order_items(**tables)

    assert len(result) == 2
    assert report["integrated_orders"] == 1
    assert report["integrated_order_item_rows"] == 2

    assert result["product_category"].tolist() == [
        "electronics",
        "electronics",
    ]

    assert result["price"].tolist() == [100.0, 200.0]

    assert result.loc[0, "shipping_distance_km"] == pytest.approx(111.195, abs=0.01)

    assert "order_delivered_customer_date" not in result.columns


def test_ineligible_items_excluded(tables):
    """Verify deliberate exclusion of ineligible order items."""

    result, report = integrate_order_items(**tables)

    assert result["order_id"].unique().tolist() == ["O001"]

    assert report["original_order_item_rows"] == 3
    assert report["eligible_order_item_rows"] == 2
    assert report["excluded_order_item_rows"] == 1


@pytest.mark.parametrize(
    ("table_name", "key"),
    [
        ("customers", "customer_id"),
        ("products", "product_id"),
        ("sellers", "seller_id"),
    ],
)
def test_unmatched_references_rejected(
    tables,
    table_name,
    key,
):
    """Reject unmatched customer, product or seller references."""

    tables[table_name].loc[0, key] = "UNKNOWN"

    with pytest.raises(
        ValueError,
        match="Unmatched records",
    ):
        integrate_order_items(**tables)


def test_duplicate_product_keys_rejected(tables):
    """Prevent multiplication caused by duplicate products."""

    tables["products"] = pd.concat(
        [
            tables["products"],
            tables["products"],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Invalid primary key",
    ):
        integrate_order_items(**tables)


def test_order_without_items_rejected(tables):
    """Reject eligible orders that have no associated items."""

    tables["orders"].loc[0, "order_id"] = "OTHER"

    with pytest.raises(
        ValueError,
        match="Eligible orders without items",
    ):
        integrate_order_items(**tables)


def test_duplicate_order_item_keys_rejected(tables):
    """Reject duplicate composite order-item identifiers."""

    tables["order_items"] = pd.concat(
        [
            tables["order_items"],
            tables["order_items"].iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Invalid primary key",
    ):
        integrate_order_items(**tables)


def test_missing_geographic_information_preserved(tables):
    """Verify that missing coordinates do not remove items."""

    tables["customers"].loc[0, "customer_latitude"] = float("nan")

    result, report = integrate_order_items(**tables)

    assert len(result) == 2
    assert result["shipping_distance_km"].isna().all()
    assert report["missing_distance_rows"] == 2
    assert report["orders_with_missing_distance"] == 1


@pytest.mark.parametrize(
    "invalid_value",
    ["-100", "invalid"],
)
def test_invalid_commercial_values_rejected(
    tables,
    invalid_value,
):
    """Reject negative or malformed financial information."""

    tables["order_items"].loc[0, "price"] = invalid_value

    with pytest.raises(
        ValueError,
        match="Invalid commercial values",
    ):
        integrate_order_items(**tables)


def test_original_datasets_not_modified(tables):
    """Verify that integration does not mutate its inputs."""

    originals = {name: df.copy(deep=True) for name, df in tables.items()}

    integrate_order_items(**tables)

    for name, original in originals.items():
        pd.testing.assert_frame_equal(
            tables[name],
            original,
        )
