"""Export validated ShipIntel datasets with integrity metadata."""

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow
import yaml

from src.data.data_integration import build_integrated_dataset
from src.data.order_aggregation import aggregate_orders
from src.data.processed_validation import validate_processed_dataset
from src.data.target_generation import (
    CANDIDATE_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEMPORAL_METADATA_COLUMNS,
    build_labeled_dataset,
)
from src.data.validation import (
    RAW_DATA_DIR,
    REPORT_DIR,
    SCHEMA_PATH,
)

PROCESSED_DATA_DIR = RAW_DATA_DIR.parent / "processed"

DATASET_NAME = "shipintel_orders"

DATASET_PATH = PROCESSED_DATA_DIR / "shipintel_orders.parquet"

MANIFEST_PATH = REPORT_DIR / "dataset_manifest.json"

COMPRESSION = "snappy"

MANIFEST_VERSION = 1


def calculate_sha256(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    with path.open("rb") as file:
        checksum = hashlib.file_digest(
            file,
            "sha256",
        )

    return checksum.hexdigest()


def verify_dataset_file(
    dataset_path: Path,
    manifest: dict,
) -> None:
    """Verify an exported dataset against its integrity metadata."""

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    if dataset_path.name != manifest["file_name"]:
        raise ValueError("Dataset filename does not match the manifest.")

    actual_size = dataset_path.stat().st_size

    if actual_size != manifest["file_size_bytes"]:
        raise ValueError("Dataset file size does not match the manifest.")

    actual_checksum = calculate_sha256(dataset_path)

    if actual_checksum != manifest["sha256"]:
        raise ValueError("Dataset SHA-256 checksum does not match the manifest.")


def verify_parquet_roundtrip(
    original: pd.DataFrame,
    parquet_path: Path,
) -> None:
    """Verify values, schema and data types after serialization."""

    restored = pd.read_parquet(
        parquet_path,
        engine="pyarrow",
    )

    # The Pandas index is intentionally excluded from export.
    expected = original.reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            expected,
            restored,
            check_dtype=True,
            check_exact=True,
            check_like=False,
        )

    except AssertionError as error:
        raise ValueError("Parquet round-trip verification failed.") from error


def export_dataset(
    dataset: pd.DataFrame,
    expected_order_ids: Iterable[str],
    expected_item_count: int,
    dataset_path: Path = DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> dict:
    """Validate, serialize, verify and publish a historical dataset."""

    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)

    # Prevent accidentally overwriting the dataset with its manifest.
    if dataset_path.resolve() == manifest_path.resolve():
        raise ValueError("Dataset and manifest paths must be different.")

    if dataset_path.suffix.lower() != ".parquet":
        raise ValueError("Dataset destination must be a Parquet file.")

    if manifest_path.suffix.lower() != ".json":
        raise ValueError("Manifest destination must be a JSON file.")

    # Validate the current DataFrame rather than trusting an old report.
    validation_report = validate_processed_dataset(
        dataset,
        expected_order_ids,
        expected_item_count,
    )

    if (
        validation_report["status"] != "passed"
        or validation_report["allow_export"] is not True
    ):
        raise ValueError(
            "Processed dataset validation failed. "
            "Export blocked. Failed checks: "
            f"{validation_report['failed_checks']}"
        )

    # Create destination directories only after validation.
    dataset_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stage each artifact on its destination filesystem.
    with (
        TemporaryDirectory(
            prefix=".shipintel-export-",
            dir=dataset_path.parent,
        ) as dataset_temp_dir,
        TemporaryDirectory(
            prefix=".shipintel-export-",
            dir=manifest_path.parent,
        ) as manifest_temp_dir,
    ):
        temporary_dataset = Path(dataset_temp_dir) / dataset_path.name

        temporary_manifest = Path(manifest_temp_dir) / manifest_path.name

        # Serialize the validated historical dataset.
        dataset.to_parquet(
            temporary_dataset,
            engine="pyarrow",
            compression=COMPRESSION,
            index=False,
        )

        # Verify the complete serialized dataset.
        verify_parquet_roundtrip(
            dataset,
            temporary_dataset,
        )

        # Calculate artifact integrity information.
        checksum = calculate_sha256(temporary_dataset)

        file_size = temporary_dataset.stat().st_size

        # Record the actual historical target distribution.
        on_time_orders = int(dataset[TARGET_COLUMN].eq(0).sum())

        delayed_orders = int(dataset[TARGET_COLUMN].eq(1).sum())

        # Construct the dataset manifest.
        manifest = {
            "dataset_name": DATASET_NAME,
            "manifest_version": MANIFEST_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
            "file_name": dataset_path.name,
            "file_format": "parquet",
            "serialization_engine": "pyarrow",
            "compression": COMPRESSION,
            "row_count": len(dataset),
            "column_count": len(dataset.columns),
            "file_size_bytes": file_size,
            "sha256": checksum,
            "columns": dataset.columns.tolist(),
            "data_types": {
                column: str(dtype) for column, dtype in dataset.dtypes.items()
            },
            "primary_key": ["order_id"],
            "candidate_feature_count": len(CANDIDATE_FEATURE_COLUMNS),
            "candidate_feature_columns": list(CANDIDATE_FEATURE_COLUMNS),
            "metadata_columns": [
                "order_id",
                *TEMPORAL_METADATA_COLUMNS,
            ],
            "target_column": TARGET_COLUMN,
            "class_distribution": {
                "0": on_time_orders,
                "1": delayed_orders,
            },
            "prediction_timestamp": ("order_approved_at"),
            "label_availability_column": ("label_available_at"),
            "validation_status": validation_report["status"],
            "validation_checks_executed": (validation_report["checks_executed"]),
            "failed_validation_checks": (validation_report["failed_checks"]),
            "expected_order_items": (expected_item_count),
            "roundtrip_verified": True,
            "library_versions": {
                "pandas": pd.__version__,
                "pyarrow": pyarrow.__version__,
            },
        }

        # Prepare the manifest before publishing either artifact.
        temporary_manifest.write_text(
            json.dumps(
                manifest,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        # Publish the verified dataset.
        temporary_dataset.replace(dataset_path)

        # Publish the corresponding manifest.
        temporary_manifest.replace(manifest_path)

    return manifest


def main() -> int:
    """Build, validate and export the ShipIntel historical dataset."""

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Reuse the established ETL components.
    prepared_orders, integrated_items, _ = build_integrated_dataset(config)

    aggregated_orders, _ = aggregate_orders(integrated_items)

    labeled, _ = build_labeled_dataset(
        prepared_orders,
        aggregated_orders,
    )

    # Export only after validating the actual dataset.
    manifest = export_dataset(
        dataset=labeled,
        expected_order_ids=prepared_orders["order_id"],
        expected_item_count=len(integrated_items),
        dataset_path=DATASET_PATH,
        manifest_path=MANIFEST_PATH,
    )

    # Read the published manifest from disk.
    published_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Verify that the published artifact matches its manifest.
    verify_dataset_file(
        DATASET_PATH,
        published_manifest,
    )

    print("=" * 65)
    print("SHIPINTEL PROCESSED DATASET EXPORT")
    print("=" * 65)

    print(f"Dataset: {manifest['dataset_name']}")

    print(f"Rows: {manifest['row_count']:,}")

    print(f"Columns: {manifest['column_count']}")

    print(f"Candidate features: {manifest['candidate_feature_count']}")

    print(f"File format: {manifest['file_format']}")

    print(f"Compression: {manifest['compression']}")

    print(f"File size: {manifest['file_size_bytes']:,} bytes")

    print(f"File size (MiB): {manifest['file_size_bytes'] / 1024**2:.2f}")

    print("\nCLASS DISTRIBUTION")
    print("-" * 65)

    print(f"On-time orders: {manifest['class_distribution']['0']:,}")

    print(f"Delayed orders: {manifest['class_distribution']['1']:,}")

    print("\nINTEGRITY VERIFICATION")
    print("-" * 65)

    print(f"Validation status: {manifest['validation_status'].upper()}")

    print(f"Validation checks: {manifest['validation_checks_executed']}")

    print(f"Round-trip verified: {manifest['roundtrip_verified']}")

    print(f"SHA-256: {manifest['sha256']}")

    print("Published artifact integrity: PASSED")

    print(f"\nDataset saved to: {DATASET_PATH}")

    print(f"Manifest saved to: {MANIFEST_PATH}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
