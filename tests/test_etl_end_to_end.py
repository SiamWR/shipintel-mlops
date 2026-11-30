"""Verify the complete ShipIntel ETL pipeline using real source data."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.data.etl_pipeline import PIPELINE_STAGES
from src.data.target_generation import (
    CANDIDATE_FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    TARGET_COLUMN,
    TEMPORAL_METADATA_COLUMNS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_ROWS = 96_394

EXPECTED_COLUMNS = 21

EXPECTED_ITEMS = 110_104

EXPECTED_FEATURES = 15

EXPECTED_ON_TIME = 89_862

EXPECTED_DELAYED = 6_532

EXPECTED_RAW_CHECKS = 52

EXPECTED_PROCESSED_CHECKS = 30

EXPECTED_PIPELINE_STAGES = 8

PIPELINE_TIMEOUT_SECONDS = 600


# Full-data testing must be explicitly enabled.
pytestmark = pytest.mark.skipif(
    os.getenv("SHIPINTEL_RUN_E2E") != "1",
    reason="Set SHIPINTEL_RUN_E2E=1 to enable real-data ETL tests.",
)


REQUIRED_RAW_FILES = (
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
)


def read_json(path: Path) -> dict:
    """Read a JSON artifact."""

    return json.loads(path.read_text(encoding="utf-8"))


def calculate_file_hash(path: Path) -> str:
    """Independently calculate an artifact's SHA-256 digest."""

    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def execute_pipeline(
    workspace: Path,
) -> subprocess.CompletedProcess:
    """Execute the real ETL entry point inside an isolated project."""

    environment = os.environ.copy()

    # Prevent an external PYTHONPATH from redirecting imports.
    environment.pop("PYTHONPATH", None)

    environment["PYTHONIOENCODING"] = "utf-8"

    return subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.etl_pipeline",
        ],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=PIPELINE_TIMEOUT_SECONDS,
        check=False,
    )


def assert_successful_execution(
    result: subprocess.CompletedProcess,
) -> None:
    """Provide useful diagnostics when a real execution fails."""

    assert result.returncode == 0, (
        "Expected successful ETL execution.\n"
        f"Exit code: {result.returncode}\n"
        f"STDOUT:\n{result.stdout[-6000:]}\n"
        f"STDERR:\n{result.stderr[-6000:]}"
    )


def capture_successful_run(
    workspace: Path,
) -> dict:
    """Capture the persisted artifacts of a successful pipeline run."""

    report_path = workspace / "reports" / "etl_pipeline_report.json"

    manifest_path = workspace / "reports" / "dataset_manifest.json"

    dataset_path = workspace / "data" / "processed" / "shipintel_orders.parquet"

    assert report_path.is_file()
    assert manifest_path.is_file()
    assert dataset_path.is_file()

    report = read_json(report_path)

    manifest = read_json(manifest_path)

    dataset = pd.read_parquet(
        dataset_path,
        engine="pyarrow",
    )

    return {
        "report": report,
        "manifest": manifest,
        "dataset": dataset,
        "actual_sha256": calculate_file_hash(dataset_path),
        "actual_file_size": dataset_path.stat().st_size,
        "manifest_bytes": manifest_path.read_bytes(),
    }


@pytest.fixture(scope="module")
def isolated_project(tmp_path_factory):
    """Construct a temporary copy of the actual ShipIntel project."""

    missing_files = [
        filename
        for filename in REQUIRED_RAW_FILES
        if not (RAW_DATA_DIR / filename).is_file()
    ]

    assert not missing_files, f"Required raw datasets are missing: {missing_files}"

    workspace = tmp_path_factory.mktemp("shipintel-e2e")

    # Copy source modules without generated Python caches.
    shutil.copytree(
        PROJECT_ROOT / "src",
        workspace / "src",
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
        ),
    )

    # Copy the actual project configuration.
    shutil.copytree(
        PROJECT_ROOT / "configs",
        workspace / "configs",
    )

    temporary_raw_dir = workspace / "data" / "raw"

    temporary_raw_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Copy only the required source datasets.
    for filename in REQUIRED_RAW_FILES:
        shutil.copy2(
            RAW_DATA_DIR / filename,
            temporary_raw_dir / filename,
        )

    (workspace / "data" / "processed").mkdir(
        parents=True,
        exist_ok=True,
    )

    (workspace / "reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    return workspace


@pytest.fixture(scope="module")
def execution_scenario(isolated_project):
    """Execute success, failure and recovery scenarios exactly once."""

    workspace = isolated_project

    # ---------------------------------------------------------
    # Run 1: Successful initial ETL execution.
    # ---------------------------------------------------------

    first_result = execute_pipeline(workspace)

    assert_successful_execution(first_result)

    first_run = capture_successful_run(workspace)

    # ---------------------------------------------------------
    # Run 2: Deliberately remove a required source dataset.
    # ---------------------------------------------------------

    orders_path = workspace / "data" / "raw" / "olist_orders_dataset.csv"

    temporary_backup = workspace / "olist_orders_dataset.csv.backup"

    dataset_path = workspace / "data" / "processed" / "shipintel_orders.parquet"

    manifest_path = workspace / "reports" / "dataset_manifest.json"

    pipeline_report_path = workspace / "reports" / "etl_pipeline_report.json"

    # Remove the source file only inside the temporary workspace.
    orders_path.rename(temporary_backup)

    try:
        failed_result = execute_pipeline(workspace)

        failed_report = read_json(pipeline_report_path)

        # Inspect whether previous successful artifacts survived.
        dataset_preserved = (
            dataset_path.is_file()
            and calculate_file_hash(dataset_path) == first_run["actual_sha256"]
        )

        manifest_preserved = (
            manifest_path.is_file()
            and manifest_path.read_bytes() == first_run["manifest_bytes"]
        )

    finally:
        # Always restore the source dataset.
        temporary_backup.rename(orders_path)

    # ---------------------------------------------------------
    # Run 3: Recovery after restoring the required dataset.
    # ---------------------------------------------------------

    recovery_result = execute_pipeline(workspace)

    assert_successful_execution(recovery_result)

    recovery_run = capture_successful_run(workspace)

    return {
        "first_run": first_run,
        "failed_run": {
            "returncode": failed_result.returncode,
            "report": failed_report,
            "dataset_preserved": dataset_preserved,
            "manifest_preserved": manifest_preserved,
            "stdout": failed_result.stdout,
            "stderr": failed_result.stderr,
        },
        "recovery_run": recovery_run,
    }


def test_real_pipeline_success(
    execution_scenario,
):
    """Verify successful execution of every real ETL stage."""

    report = execution_scenario["first_run"]["report"]

    assert report["status"] == "passed"

    assert report["failed_stage"] is None

    assert report["error"] is None

    assert report["stages_passed"] == (EXPECTED_PIPELINE_STAGES)

    assert report["stages_failed"] == 0

    assert report["stages_skipped"] == 0

    assert tuple(report["stages"]) == (PIPELINE_STAGES)

    assert all(stage["status"] == "passed" for stage in report["stages"].values())

    # Verify the actual raw-data quality gate.
    raw_validation = report["raw_validation_summary"]

    assert raw_validation["quality_gate"] == "passed"

    assert raw_validation["allow_etl"] is True

    assert raw_validation["total_checks"] == (EXPECTED_RAW_CHECKS)

    assert raw_validation["checks_failed"] == 0

    assert raw_validation["checks_skipped"] == 0

    # Verify the actual processed-data quality gate.
    processed_validation = report["processed_validation_summary"]

    assert processed_validation["status"] == "passed"

    assert processed_validation["allow_export"] is True

    assert processed_validation["checks_executed"] == (EXPECTED_PROCESSED_CHECKS)

    assert processed_validation["failed_checks"] == []


def test_real_dataset_regression(
    execution_scenario,
):
    """Verify established historical dataset statistics."""

    dataset = execution_scenario["first_run"]["dataset"]

    assert dataset.shape == (
        EXPECTED_ROWS,
        EXPECTED_COLUMNS,
    )

    assert dataset.columns.tolist() == list(OUTPUT_COLUMNS)

    assert dataset["order_id"].is_unique

    assert dataset["order_id"].notna().all()

    assert dataset["order_id"].nunique() == (EXPECTED_ROWS)

    assert int(dataset["total_items"].sum()) == (EXPECTED_ITEMS)

    assert dataset[TARGET_COLUMN].notna().all()

    assert str(dataset[TARGET_COLUMN].dtype) == "int8"

    class_distribution = dataset[TARGET_COLUMN].value_counts().to_dict()

    assert class_distribution == {
        0: EXPECTED_ON_TIME,
        1: EXPECTED_DELAYED,
    }

    # Verify preservation of missing physical measurements.
    assert int(dataset["total_product_weight_g"].isna().sum()) == 22

    assert int(dataset["total_product_volume_cm3"].isna().sum()) == 16

    for column in (
        "min_shipping_distance_km",
        "mean_shipping_distance_km",
        "max_shipping_distance_km",
    ):
        assert int(dataset[column].isna().sum()) == 477

    # Independently verify the target definition.
    expected_target = (
        dataset["label_available_at"].dt.normalize()
        > dataset["order_estimated_delivery_date"].dt.normalize()
    ).astype("int8")

    pd.testing.assert_series_equal(
        dataset[TARGET_COLUMN],
        expected_target,
        check_names=False,
        check_dtype=True,
        check_exact=True,
    )


def test_real_artifact_integrity(
    execution_scenario,
):
    """Verify dataset integrity, schema and manifest consistency."""

    for run_name in (
        "first_run",
        "recovery_run",
    ):
        captured = execution_scenario[run_name]

        manifest = captured["manifest"]

        report = captured["report"]

        dataset = captured["dataset"]

        assert manifest == report["dataset_manifest"]

        assert manifest["file_name"] == ("shipintel_orders.parquet")

        assert manifest["file_format"] == "parquet"

        assert manifest["compression"] == "snappy"

        assert manifest["serialization_engine"] == "pyarrow"

        assert manifest["sha256"] == (captured["actual_sha256"])

        assert len(manifest["sha256"]) == 64

        assert manifest["file_size_bytes"] == (captured["actual_file_size"])

        assert manifest["row_count"] == len(dataset)

        assert manifest["column_count"] == len(dataset.columns)

        assert manifest["columns"] == (dataset.columns.tolist())

        assert manifest["data_types"] == {
            column: str(dtype) for column, dtype in dataset.dtypes.items()
        }

        assert manifest["primary_key"] == ["order_id"]

        assert manifest["candidate_feature_count"] == (EXPECTED_FEATURES)

        assert manifest["candidate_feature_columns"] == list(CANDIDATE_FEATURE_COLUMNS)

        assert manifest["metadata_columns"] == [
            "order_id",
            *TEMPORAL_METADATA_COLUMNS,
        ]

        prohibited_features = {
            "order_id",
            TARGET_COLUMN,
            *TEMPORAL_METADATA_COLUMNS,
        }

        assert not set(manifest["candidate_feature_columns"]).intersection(
            prohibited_features
        )

        assert manifest["class_distribution"] == {
            "0": EXPECTED_ON_TIME,
            "1": EXPECTED_DELAYED,
        }

        assert manifest["expected_order_items"] == (EXPECTED_ITEMS)

        assert manifest["validation_status"] == "passed"

        assert manifest["failed_validation_checks"] == []

        assert manifest["roundtrip_verified"] is True


def test_raw_failure_blocks_export(
    execution_scenario,
):
    """Verify that missing raw data blocks downstream processing."""

    first_report = execution_scenario["first_run"]["report"]

    failed_run = execution_scenario["failed_run"]

    report = failed_run["report"]

    assert failed_run["returncode"] != 0, (
        "Pipeline unexpectedly succeeded with a missing raw file.\n"
        f"{failed_run['stdout'][-3000:]}\n"
        f"{failed_run['stderr'][-3000:]}"
    )

    assert report["status"] == "failed"

    assert report["run_id"] != (first_report["run_id"])

    assert report["failed_stage"] == ("raw_validation")

    assert report["error"] is not None

    assert report["stages_passed"] == 1

    assert report["stages_failed"] == 1

    assert report["stages_skipped"] == 6

    assert report["stages"]["configuration"]["status"] == "passed"

    assert report["stages"]["raw_validation"]["status"] == "failed"

    # Every downstream stage must remain skipped.
    for stage_name in PIPELINE_STAGES[2:]:
        assert report["stages"][stage_name]["status"] == "skipped"

    assert report["dataset_manifest"] is None

    # A rejected pipeline run must preserve prior valid artifacts.
    assert failed_run["dataset_preserved"] is True

    assert failed_run["manifest_preserved"] is True


def test_pipeline_repeatability_and_recovery(
    execution_scenario,
):
    """Verify deterministic data results after successful recovery."""

    first_run = execution_scenario["first_run"]

    failed_run = execution_scenario["failed_run"]

    recovery_run = execution_scenario["recovery_run"]

    first_report = first_run["report"]

    recovery_report = recovery_run["report"]

    assert recovery_report["status"] == "passed"

    assert recovery_report["stages_passed"] == (EXPECTED_PIPELINE_STAGES)

    assert recovery_report["stages_failed"] == 0

    assert recovery_report["stages_skipped"] == 0

    # Every execution must receive a distinct run identifier.
    run_ids = {
        first_report["run_id"],
        failed_run["report"]["run_id"],
        recovery_report["run_id"],
    }

    assert len(run_ids) == 3

    # Normalize row ordering before logical comparison.
    original_dataset = (
        first_run["dataset"].sort_values("order_id").reset_index(drop=True)
    )

    recovered_dataset = (
        recovery_run["dataset"].sort_values("order_id").reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        original_dataset,
        recovered_dataset,
        check_dtype=True,
        check_exact=True,
        check_like=False,
    )

    # Verify stable dataset metadata.
    stable_manifest_fields = (
        "dataset_name",
        "manifest_version",
        "file_name",
        "file_format",
        "compression",
        "row_count",
        "column_count",
        "columns",
        "data_types",
        "primary_key",
        "candidate_feature_columns",
        "metadata_columns",
        "target_column",
        "class_distribution",
        "expected_order_items",
    )

    for field in stable_manifest_fields:
        assert first_run["manifest"][field] == (recovery_run["manifest"][field])


def test_pipeline_performance_baseline(
    execution_scenario,
):
    """Record real execution timings without hardware-specific limits."""

    print("\n")
    print("=" * 65)
    print("SHIPINTEL ETL PERFORMANCE BENCHMARK")
    print("=" * 65)

    successful_runs = (
        (
            "Initial execution",
            execution_scenario["first_run"]["report"],
        ),
        (
            "Recovery execution",
            execution_scenario["recovery_run"]["report"],
        ),
    )

    durations = []

    for run_name, report in successful_runs:
        duration = report["duration_seconds"]

        assert duration > 0

        durations.append(duration)

        print(f"\n{run_name}")
        print("-" * 65)

        for stage_name, stage in report["stages"].items():
            stage_duration = stage["duration_seconds"]

            assert stage["status"] == "passed"

            assert stage_duration is not None

            assert stage_duration >= 0

            print(f"{stage_name:<26} {stage_duration:>10.3f}s")

        slowest_stage = max(
            report["stages"],
            key=lambda name: report["stages"][name]["duration_seconds"],
        )

        print("-" * 65)

        print(f"Total execution time: {duration:.3f}s")

        print(f"Slowest stage: {slowest_stage}")

    average_duration = sum(durations) / len(durations)

    print("\nPERFORMANCE SUMMARY")
    print("-" * 65)

    print(f"Successful benchmark runs: {len(durations)}")

    print(f"Average execution time: {average_duration:.3f}s")

    print(f"Minimum execution time: {min(durations):.3f}s")

    print(f"Maximum execution time: {max(durations):.3f}s")

    first_hash = execution_scenario["first_run"]["actual_sha256"]

    recovery_hash = execution_scenario["recovery_run"]["actual_sha256"]

    print(f"Identical Parquet checksums: {first_hash == recovery_hash}")

    print("=" * 65)
