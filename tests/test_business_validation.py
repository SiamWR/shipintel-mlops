"""Unit tests for logistics business-rule validation."""

import pandas as pd

from src.data.business_validation import (
    calculate_lookup_coverage,
    create_rule_result,
    evaluate_training_eligibility,
    geographic_screening_mask,
    normalize_zip_prefix,
)


def sample_orders():
    """Create a valid synthetic order for testing."""

    return pd.DataFrame(
        {
            "order_id": ["O001"],
            "order_status": ["delivered"],
            "order_purchase_timestamp": ["2018-01-01 10:00:00"],
            "order_approved_at": ["2018-01-01 12:00:00"],
            "order_delivered_customer_date": ["2018-01-05 14:00:00"],
            "order_estimated_delivery_date": ["2018-01-06 00:00:00"],
        }
    )


def test_zip_prefix_normalization():
    """Verify preservation of leading zeros."""

    series = pd.Series(["12345", "9876", "123"])

    result = normalize_zip_prefix(series)

    assert result.tolist() == [
        "12345",
        "09876",
        "00123",
    ]


def test_invalid_zip_prefixes():
    """Verify rejection of malformed ZIP prefixes."""

    series = pd.Series(["ABC", "123456", None, "12.5"])

    result = normalize_zip_prefix(series)

    assert result.isna().all()


def test_geographic_screening():
    """Verify detection of implausible coordinates."""

    df = pd.DataFrame(
        {
            "geolocation_lat": [-23.55, 45.06],
            "geolocation_lng": [-46.63, 121.10],
        }
    )

    bounds = {
        "latitude_min": -35,
        "latitude_max": 6,
        "longitude_min": -75,
        "longitude_max": -28,
    }

    result = geographic_screening_mask(
        df,
        bounds,
    )

    assert result.tolist() == [True, False]


def test_lookup_coverage():
    """Verify matched and unmatched record counts."""

    source = pd.Series(["A", "B", "X", None])

    lookup = pd.Series(["A", "B"])

    result = calculate_lookup_coverage(
        source,
        lookup,
    )

    assert result["matched_rows"] == 2
    assert result["unmatched_rows"] == 1
    assert result["missing_rows"] == 1
    assert result["coverage_percentage"] == 50.0


def test_business_rule_severity():
    """Verify warning and error classification."""

    warning = create_rule_result(
        "sample_warning",
        100,
        2,
    )

    failure = create_rule_result(
        "sample_error",
        100,
        2,
        severity="error",
    )

    assert warning["status"] == "warning"
    assert failure["status"] == "failed"


def test_valid_training_order():
    """Verify eligibility of a valid completed order."""

    orders = sample_orders()

    items = pd.DataFrame({"order_id": ["O001"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [True]
    assert report["eligible_orders"] == 1
    assert report["excluded_orders"] == 0


def test_canceled_order_excluded():
    """Verify that canceled orders are excluded."""

    orders = sample_orders()

    orders.loc[0, "order_status"] = "canceled"

    items = pd.DataFrame({"order_id": ["O001"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [False]
    assert report["eligible_orders"] == 0

    assert report["exclusion_reasons"]["not_delivered"] == 1


def test_missing_approval_excluded():
    """Verify exclusion of missing prediction points."""

    orders = sample_orders()

    orders.loc[0, "order_approved_at"] = None

    items = pd.DataFrame({"order_id": ["O001"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [False]

    assert report["exclusion_reasons"]["invalid_approval"] == 1


def test_delivery_before_approval_excluded():
    """Verify exclusion of invalid delivery chronology."""

    orders = sample_orders()

    orders.loc[0, "order_delivered_customer_date"] = "2018-01-01 11:00:00"

    items = pd.DataFrame({"order_id": ["O001"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [False]

    assert report["exclusion_reasons"]["delivery_before_approval"] == 1


def test_order_without_items_excluded():
    """Verify exclusion of orders without items."""

    orders = sample_orders()

    items = pd.DataFrame({"order_id": ["OTHER"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [False]

    assert report["exclusion_reasons"]["delivered_without_items"] == 1


def test_already_overdue_order_excluded():
    """Verify exclusion of orders overdue at approval."""

    orders = sample_orders()

    orders.loc[0, "order_estimated_delivery_date"] = "2017-12-31 00:00:00"

    items = pd.DataFrame({"order_id": ["O001"]})

    eligible, report = evaluate_training_eligibility(
        orders,
        items,
    )

    assert eligible.tolist() == [False]

    assert report["exclusion_reasons"]["already_overdue_at_approval"] == 1
