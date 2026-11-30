"""Unit tests for historical order preprocessing."""

import pandas as pd
import pytest

from src.data.order_preprocessing import prepare_orders


@pytest.fixture
def orders():
    """Provide a valid historical order."""

    return pd.DataFrame(
        {
            "order_id": ["O001"],
            "customer_id": ["C001"],
            "order_status": ["delivered"],
            "order_purchase_timestamp": ["2018-01-01 10:00:00"],
            "order_approved_at": ["2018-01-01 12:00:00"],
            "order_delivered_carrier_date": ["2018-01-02 10:00:00"],
            "order_delivered_customer_date": ["2018-01-05 14:00:00"],
            "order_estimated_delivery_date": ["2018-01-06 00:00:00"],
        }
    )


@pytest.fixture
def order_items():
    """Provide associated order items."""

    return pd.DataFrame(
        {
            "order_id": ["O001"],
        }
    )


def test_prepare_valid_order(orders, order_items):
    """Verify preparation of an eligible historical order."""

    result, report = prepare_orders(
        orders,
        order_items,
    )

    assert len(result) == 1
    assert report["prepared_orders"] == 1
    assert report["excluded_orders"] == 0

    assert result.loc[0, "order_approved_at"] == pd.Timestamp("2018-01-01 12:00:00")


def test_exclude_non_delivered_orders(
    orders,
    order_items,
):
    """Verify exclusion of orders without completed outcomes."""

    orders.loc[0, "order_status"] = "canceled"

    result, report = prepare_orders(
        orders,
        order_items,
    )

    assert result.empty
    assert report["prepared_orders"] == 0
    assert report["excluded_orders"] == 1


def test_equal_approval_and_delivery_excluded(
    orders,
    order_items,
):
    """Verify strictly prospective prediction eligibility."""

    orders.loc[0, "order_delivered_customer_date"] = orders.loc[0, "order_approved_at"]

    result, report = prepare_orders(
        orders,
        order_items,
    )

    assert result.empty

    assert report["equal_approval_delivery_exclusions"] == 1


def test_post_prediction_columns_restricted(
    orders,
    order_items,
):
    """Verify explicit selection of permitted columns."""

    result, report = prepare_orders(
        orders,
        order_items,
    )

    assert "order_status" not in result.columns

    assert "order_delivered_carrier_date" not in result.columns

    assert report["target_only_columns"] == ["order_delivered_customer_date"]
