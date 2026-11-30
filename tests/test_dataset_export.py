"""Test validated dataset export and artifact integrity."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.dataset_export import (
    calculate_sha256,
    export_dataset,
    verify_dataset_file,
)
from src.data.target_generation import OUTPUT_COLUMNS

EXPECTED_IDS = (
    "O001",
    "O002",
)

EXPECTED_ITEM_COUNT = 3


@pytest.fixture
def dataset():
    """Provide a valid historical dataset with both target classes."""

    nan = float("nan")

    return pd.DataFrame(
        {
            "order_id": pd.Series(
                list(EXPECTED_IDS),
                dtype="string",
            ),
            "total_items": [2, 1],
            "unique_products": [2, 1],
            "unique_sellers": [1, 1],
            "unique_product_categories": [1, 1],
            "dominant_product_category": pd.Series(
                [
                    "electronics",
                    "furniture",
                ],
                dtype="string",
            ),
            "total_order_price": [
                300.0,
                200.0,
            ],
            "total_freight_value": [
                30.0,
                20.0,
            ],
            "total_product_weight_g": [
                1500.0,
                nan,
            ],
            "total_product_volume_cm3": [
                5000.0,
                nan,
            ],
            "min_shipping_distance_km": [
                100.0,
                nan,
            ],
            "mean_shipping_distance_km": [
                150.0,
                nan,
            ],
            "max_shipping_distance_km": [
                200.0,
                nan,
            ],
            "distance_missing_ratio": [
                0.0,
                1.0,
            ],
            "weight_missing_ratio": [
                0.0,
                1.0,
            ],
            "volume_missing_ratio": [
                0.0,
                1.0,
            ],
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01 10:00:00"] * 2),
            "order_approved_at": pd.to_datetime(["2018-01-01 12:00:00"] * 2),
            "order_estimated_delivery_date": pd.to_datetime(
                ["2018-01-05 00:00:00"] * 2
            ),
            "label_available_at": pd.to_datetime(
                [
                    "2018-01-05 23:59:59",
                    "2018-01-06 00:00:00",
                ]
            ),
            "is_delayed": pd.Series(
                [0, 1],
                dtype="int8",
            ),
        }
    )[list(OUTPUT_COLUMNS)]


@pytest.fixture
def destinations(tmp_path):
    """Provide isolated dataset and manifest destinations."""

    return (
        tmp_path / "processed" / "shipintel_orders.parquet",
        tmp_path / "reports" / "dataset_manifest.json",
    )


def run_export(
    dataset,
    destinations,
    expected_ids=EXPECTED_IDS,
    expected_item_count=EXPECTED_ITEM_COUNT,
):
    """Execute dataset export using controlled test destinations."""

    dataset_path, manifest_path = destinations

    return export_dataset(
        dataset=dataset,
        expected_order_ids=expected_ids,
        expected_item_count=expected_item_count,
        dataset_path=dataset_path,
        manifest_path=manifest_path,
    )


def test_successful_export(
    dataset,
    destinations,
):
    """Verify successful serialization and manifest generation."""

    dataset_path, manifest_path = destinations

    manifest = run_export(
        dataset,
        destinations,
    )

    assert dataset_path.is_file()
    assert manifest_path.is_file()

    assert manifest["row_count"] == 2
    assert manifest["column_count"] == 21

    assert manifest["candidate_feature_count"] == 15

    assert manifest["validation_status"] == "passed"

    assert manifest["validation_checks_executed"] == 30

    assert manifest["roundtrip_verified"] is True

    assert manifest["class_distribution"] == {
        "0": 1,
        "1": 1,
    }

    assert manifest["file_size_bytes"] == (dataset_path.stat().st_size)

    assert len(manifest["sha256"]) == 64

    assert manifest["sha256"] == calculate_sha256(dataset_path)

    restored = pd.read_parquet(
        dataset_path,
        engine="pyarrow",
    )

    pd.testing.assert_frame_equal(
        dataset,
        restored,
        check_exact=True,
    )

    published_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert published_manifest == manifest

    verify_dataset_file(
        dataset_path,
        published_manifest,
    )


def test_invalid_dataset_blocks_export(
    dataset,
    destinations,
):
    """Prevent publication when processed validation fails."""

    dataset_path, manifest_path = destinations

    dataset.loc[0, "is_delayed"] = 2

    with pytest.raises(
        ValueError,
        match="Export blocked",
    ):
        run_export(
            dataset,
            destinations,
        )

    assert not dataset_path.exists()
    assert not manifest_path.exists()


def test_incorrect_population_blocks_export(
    dataset,
    destinations,
):
    """Reject a dataset with unexpected order identifiers."""

    dataset_path, manifest_path = destinations

    with pytest.raises(
        ValueError,
        match="order_population",
    ):
        run_export(
            dataset,
            destinations,
            expected_ids=["O001", "UNKNOWN"],
        )

    assert not dataset_path.exists()
    assert not manifest_path.exists()


def test_incorrect_item_count_blocks_export(
    dataset,
    destinations,
):
    """Reject inconsistent order-item reconciliation."""

    dataset_path, manifest_path = destinations

    with pytest.raises(
        ValueError,
        match="item_reconciliation",
    ):
        run_export(
            dataset,
            destinations,
            expected_item_count=4,
        )

    assert not dataset_path.exists()
    assert not manifest_path.exists()


def test_successful_replacement(
    dataset,
    destinations,
):
    """Verify that a new valid export replaces previous artifacts."""

    dataset_path, manifest_path = destinations

    first_manifest = run_export(
        dataset,
        destinations,
    )

    dataset.loc[
        0,
        "total_order_price",
    ] = 450.0

    second_manifest = run_export(
        dataset,
        destinations,
    )

    assert first_manifest["sha256"] != second_manifest["sha256"]

    restored = pd.read_parquet(
        dataset_path,
        engine="pyarrow",
    )

    assert (
        restored.loc[
            0,
            "total_order_price",
        ]
        == 450.0
    )

    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert saved_manifest == second_manifest

    verify_dataset_file(
        dataset_path,
        saved_manifest,
    )


def test_failed_validation_preserves_existing_artifacts(
    dataset,
    destinations,
):
    """Keep previous valid artifacts when new data fails validation."""

    dataset_path, manifest_path = destinations

    run_export(
        dataset,
        destinations,
    )

    original_dataset = dataset_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    dataset.loc[
        0,
        "total_order_price",
    ] = -100.0

    with pytest.raises(
        ValueError,
        match="Export blocked",
    ):
        run_export(
            dataset,
            destinations,
        )

    assert dataset_path.read_bytes() == (original_dataset)

    assert manifest_path.read_bytes() == (original_manifest)


def test_serialization_failure_preserves_existing_artifacts(
    dataset,
    destinations,
    monkeypatch,
):
    """Preserve published artifacts when serialization fails."""

    dataset_path, manifest_path = destinations

    run_export(
        dataset,
        destinations,
    )

    original_dataset = dataset_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    def fail_write(self, *args, **kwargs):
        raise OSError("Simulated serialization failure")

    monkeypatch.setattr(
        pd.DataFrame,
        "to_parquet",
        fail_write,
    )

    with pytest.raises(
        OSError,
        match="Simulated serialization failure",
    ):
        run_export(
            dataset,
            destinations,
        )

    assert dataset_path.read_bytes() == (original_dataset)

    assert manifest_path.read_bytes() == (original_manifest)

    assert not list(dataset_path.parent.glob(".shipintel-export-*"))


def test_roundtrip_mismatch_blocks_publication(
    dataset,
    destinations,
    monkeypatch,
):
    """Reject serialized data that does not match its source."""

    dataset_path, manifest_path = destinations

    original_read_parquet = pd.read_parquet

    def corrupted_read(*args, **kwargs):

        restored = original_read_parquet(
            *args,
            **kwargs,
        )

        restored.loc[
            0,
            "total_order_price",
        ] = 999.0

        return restored

    monkeypatch.setattr(
        pd,
        "read_parquet",
        corrupted_read,
    )

    with pytest.raises(
        ValueError,
        match="Parquet round-trip verification failed",
    ):
        run_export(
            dataset,
            destinations,
        )

    assert not dataset_path.exists()
    assert not manifest_path.exists()


def test_manifest_failure_preserves_existing_artifacts(
    dataset,
    destinations,
    monkeypatch,
):
    """Keep existing artifacts if manifest staging fails."""

    dataset_path, manifest_path = destinations

    run_export(
        dataset,
        destinations,
    )

    original_dataset = dataset_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    def fail_manifest_write(self, *args, **kwargs):
        raise OSError("Simulated manifest failure")

    monkeypatch.setattr(
        Path,
        "write_text",
        fail_manifest_write,
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest failure",
    ):
        run_export(
            dataset,
            destinations,
        )

    assert dataset_path.read_bytes() == (original_dataset)

    assert manifest_path.read_bytes() == (original_manifest)


def test_checksum_detects_file_modification(
    dataset,
    destinations,
):
    """Detect modified bytes even when file size is unchanged."""

    dataset_path, _ = destinations

    manifest = run_export(
        dataset,
        destinations,
    )

    modified = bytearray(dataset_path.read_bytes())

    modified[-1] ^= 1

    dataset_path.write_bytes(modified)

    assert dataset_path.stat().st_size == (manifest["file_size_bytes"])

    with pytest.raises(
        ValueError,
        match="SHA-256 checksum",
    ):
        verify_dataset_file(
            dataset_path,
            manifest,
        )


def test_identical_destination_paths_rejected(
    dataset,
    tmp_path,
):
    """Prevent dataset and manifest destination collisions."""

    same_path = tmp_path / "artifact.parquet"

    with pytest.raises(
        ValueError,
        match="paths must be different",
    ):
        export_dataset(
            dataset=dataset,
            expected_order_ids=EXPECTED_IDS,
            expected_item_count=EXPECTED_ITEM_COUNT,
            dataset_path=same_path,
            manifest_path=same_path,
        )

    assert not same_path.exists()


def test_input_preserved_and_index_excluded(
    dataset,
    destinations,
):
    """Verify source preservation and intentional index exclusion."""

    dataset_path, _ = destinations

    dataset.index = [10, 20]

    original = dataset.copy(deep=True)

    run_export(
        dataset,
        destinations,
    )

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )

    restored = pd.read_parquet(
        dataset_path,
        engine="pyarrow",
    )

    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        restored,
        check_exact=True,
    )
