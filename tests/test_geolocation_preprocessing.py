"""Unit tests for geographic preprocessing and aggregation."""

import pandas as pd
import pytest

from src.data.geolocation_preprocessing import (
    prepare_geolocation,
)


@pytest.fixture
def bounds():
    """Provide geographic screening boundaries."""

    return {
        "latitude_min": -35,
        "latitude_max": 6,
        "longitude_min": -75,
        "longitude_max": -28,
    }


def make_geolocation(zips, latitudes, longitudes):
    """Create controlled geographic observations."""

    return pd.DataFrame(
        {
            "geolocation_zip_code_prefix": zips,
            "geolocation_lat": latitudes,
            "geolocation_lng": longitudes,
        }
    )


def test_geographic_aggregation(bounds):
    """Verify median aggregation by ZIP prefix."""

    df = make_geolocation(
        ["12345", "12345", "12345"],
        [-23.51, -23.52, -23.53],
        [-46.61, -46.62, -46.63],
    )

    lookup, report = prepare_geolocation(
        df,
        bounds,
    )

    assert len(lookup) == 1

    assert lookup.loc[0, "latitude"] == pytest.approx(-23.52)

    assert lookup.loc[0, "longitude"] == pytest.approx(-46.62)

    assert lookup.loc[0, "geo_observations"] == 3

    assert report["usable_observations"] == 3


def test_exact_duplicate_removal(bounds):
    """Verify removal of identical observations."""

    df = make_geolocation(
        ["12345", "12345", "12345"],
        [-23.51, -23.51, -23.53],
        [-46.61, -46.61, -46.63],
    )

    lookup, report = prepare_geolocation(
        df,
        bounds,
    )

    assert report["exact_duplicate_rows"] == 1
    assert report["usable_observations"] == 2
    assert lookup.loc[0, "geo_observations"] == 2


def test_zip_normalization_before_aggregation(bounds):
    """Verify that equivalent ZIP prefixes are grouped."""

    df = make_geolocation(
        ["1234", "01234"],
        [-23.51, -23.53],
        [-46.61, -46.63],
    )

    lookup, report = prepare_geolocation(
        df,
        bounds,
    )

    assert len(lookup) == 1
    assert lookup.loc[0, "zip_prefix"] == "01234"
    assert report["usable_observations"] == 2


def test_invalid_geographic_records_removed(bounds):
    """Verify exclusion and reconciliation of invalid rows."""

    df = make_geolocation(
        ["12345", "INVALID", "56789", "INVALID"],
        [-23.51, 45.0, -50.0, 45.0],
        [-46.61, 121.0, -46.0, 121.0],
    )

    lookup, report = prepare_geolocation(
        df,
        bounds,
    )

    assert len(lookup) == 1

    assert report["original_rows"] == 4
    assert report["exact_duplicate_rows"] == 1
    assert report["raw_invalid_zip_rows"] == 2
    assert report["raw_invalid_coordinate_rows"] == 3
    assert report["unique_invalid_rows"] == 2
    assert report["usable_observations"] == 1


def test_all_invalid_observations_rejected(bounds):
    """Reject a dataset without usable coordinates."""

    df = make_geolocation(
        ["INVALID"],
        [45.0],
        [121.0],
    )

    with pytest.raises(
        ValueError,
        match="No usable geographic observations",
    ):
        prepare_geolocation(
            df,
            bounds,
        )


def test_original_dataframe_not_modified(bounds):
    """Ensure preprocessing preserves the input DataFrame."""

    df = make_geolocation(
        ["1234", "56789"],
        [-23.51, -23.53],
        [-46.61, -46.63],
    )

    original = df.copy(deep=True)

    lookup, _ = prepare_geolocation(
        df,
        bounds,
    )

    pd.testing.assert_frame_equal(
        df,
        original,
    )

    assert lookup["zip_prefix"].is_unique
