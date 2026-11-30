"""Unit tests for location preprocessing and distance calculations."""

import pandas as pd
import pytest

from src.data.location_preprocessing import (
    haversine_distance,
    prepare_locations,
)


@pytest.fixture
def geo_lookup():
    """Provide a controlled geographic lookup."""

    return pd.DataFrame(
        {
            "zip_prefix": ["01234", "56789"],
            "latitude": [-23.55, -22.90],
            "longitude": [-46.63, -43.17],
            "geo_observations": [10, 20],
        }
    )


@pytest.fixture
def customers():
    """Provide customer records with matched and unmatched ZIPs."""

    return pd.DataFrame(
        {
            "customer_id": ["C001", "C002", "C003"],
            "customer_zip_code_prefix": [
                "1234",
                "56789",
                "99999",
            ],
            "customer_city": ["A", "B", "C"],
            "customer_state": ["SP", "RJ", "SP"],
        }
    )


@pytest.fixture
def sellers():
    """Provide a valid seller record."""

    return pd.DataFrame(
        {
            "seller_id": ["S001"],
            "seller_zip_code_prefix": ["01234"],
            "seller_city": ["A"],
            "seller_state": ["SP"],
        }
    )


def test_customer_geographic_join(
    customers,
    geo_lookup,
):
    """Verify customer location integration and row preservation."""

    result, report = prepare_locations(
        customers,
        geo_lookup,
        entity="customer",
    )

    assert len(result) == 3
    assert result["customer_id"].is_unique

    assert result.loc[0, "customer_zip_prefix"] == "01234"

    assert result.loc[0, "customer_latitude"] == pytest.approx(-23.55)

    assert report["matched_rows"] == 2
    assert report["unmatched_zip_rows"] == 1
    assert report["missing_coordinate_rows"] == 1

    assert pd.isna(result.loc[2, "customer_latitude"])


def test_seller_geographic_join(
    sellers,
    geo_lookup,
):
    """Verify seller-specific geographic columns."""

    result, report = prepare_locations(
        sellers,
        geo_lookup,
        entity="seller",
    )

    assert len(result) == 1
    assert "seller_latitude" in result.columns
    assert "seller_longitude" in result.columns
    assert report["coverage_percentage"] == 100.0


def test_missing_zip_preserved(
    sellers,
    geo_lookup,
):
    """Verify that invalid ZIPs do not remove seller records."""

    sellers.loc[0, "seller_zip_code_prefix"] = "INVALID"

    result, report = prepare_locations(
        sellers,
        geo_lookup,
        entity="seller",
    )

    assert len(result) == 1
    assert report["missing_or_invalid_zip_rows"] == 1
    assert report["matched_rows"] == 0
    assert pd.isna(result.loc[0, "seller_latitude"])


def test_duplicate_lookup_rejected(
    customers,
    geo_lookup,
):
    """Reject lookup tables that could multiply rows."""

    duplicated_lookup = pd.concat(
        [geo_lookup, geo_lookup],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicate ZIP prefixes",
    ):
        prepare_locations(
            customers,
            duplicated_lookup,
            entity="customer",
        )


def test_duplicate_entity_identifiers_rejected(
    customers,
    geo_lookup,
):
    """Reject duplicate customer identifiers."""

    customers.loc[1, "customer_id"] = "C001"

    with pytest.raises(
        ValueError,
        match="Duplicate customer identifiers",
    ):
        prepare_locations(
            customers,
            geo_lookup,
            entity="customer",
        )


def test_missing_entity_identifier_rejected(
    customers,
    geo_lookup,
):
    """Reject missing customer identifiers."""

    customers.loc[0, "customer_id"] = None

    with pytest.raises(
        ValueError,
        match="Missing customer identifiers",
    ):
        prepare_locations(
            customers,
            geo_lookup,
            entity="customer",
        )


def test_input_data_not_modified(
    customers,
    geo_lookup,
):
    """Verify preservation of both input DataFrames."""

    original_customers = customers.copy(deep=True)
    original_lookup = geo_lookup.copy(deep=True)

    prepare_locations(
        customers,
        geo_lookup,
        entity="customer",
    )

    pd.testing.assert_frame_equal(
        customers,
        original_customers,
    )

    pd.testing.assert_frame_equal(
        geo_lookup,
        original_lookup,
    )


def test_identical_location_distance():
    """Verify zero distance between identical coordinates."""

    latitude = pd.Series([-23.55])
    longitude = pd.Series([-46.63])

    result = haversine_distance(
        latitude,
        longitude,
        latitude,
        longitude,
    )

    assert result.iloc[0] == pytest.approx(0.0)


def test_known_distance_and_symmetry():
    """Verify distance accuracy and symmetry."""

    lat1 = pd.Series([0.0])
    lon1 = pd.Series([0.0])

    lat2 = pd.Series([0.0])
    lon2 = pd.Series([1.0])

    forward = haversine_distance(
        lat1,
        lon1,
        lat2,
        lon2,
    )

    reverse = haversine_distance(
        lat2,
        lon2,
        lat1,
        lon1,
    )

    assert forward.iloc[0] == pytest.approx(
        111.195,
        abs=0.01,
    )

    assert forward.iloc[0] == pytest.approx(reverse.iloc[0])


def test_missing_distance_preserved():
    """Verify that missing coordinates produce missing distances."""

    result = haversine_distance(
        pd.Series([None], dtype="Float64"),
        pd.Series([-46.63]),
        pd.Series([-22.90]),
        pd.Series([-43.17]),
    )

    assert result.isna().all()


def test_invalid_coordinates_rejected():
    """Reject coordinates outside geographic limits."""

    with pytest.raises(
        ValueError,
        match="outside valid geographic range",
    ):
        haversine_distance(
            pd.Series([100.0]),
            pd.Series([0.0]),
            pd.Series([0.0]),
            pd.Series([0.0]),
        )


def test_mismatched_coordinate_indexes_rejected():
    """Prevent calculations using misaligned records."""

    with pytest.raises(
        ValueError,
        match="matching indexes",
    ):
        haversine_distance(
            pd.Series([0.0], index=[0]),
            pd.Series([0.0], index=[1]),
            pd.Series([0.0], index=[0]),
            pd.Series([1.0], index=[0]),
        )
