"""Test ShipIntel ETL orchestration and failure handling."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data import etl_pipeline as pipeline
from src.data.dataset_export import calculate_sha256


@pytest.fixture
def isolated_paths(
    tmp_path,
    monkeypatch,
):
    """Provide isolated pipeline configuration and artifact paths."""

    report_dir = tmp_path / "reports"

    dataset_path = tmp_path / "processed" / "shipintel_orders.parquet"

    manifest_path = report_dir / "dataset_manifest.json"

    schema_path = tmp_path / "data_schema.yaml"

    schema_path.write_text(
        "datasets: {}\nbusiness_rules: {}\n",
        encoding="utf-8",
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    monkeypatch.setattr(
        pipeline,
        "REPORT_DIR",
        report_dir,
    )

    monkeypatch.setattr(
        pipeline,
        "DATASET_PATH",
        dataset_path,
    )

    monkeypatch.setattr(
        pipeline,
        "MANIFEST_PATH",
        manifest_path,
    )

    monkeypatch.setattr(
        pipeline,
        "SCHEMA_PATH",
        schema_path,
    )

    return {
        "report_dir": report_dir,
        "dataset_path": dataset_path,
        "manifest_path": manifest_path,
        "schema_path": schema_path,
    }


@pytest.fixture
def mocked_pipeline(
    isolated_paths,
    monkeypatch,
):
    """Replace ETL transformations with controlled stage responses."""

    calls = []

    prepared_orders = pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O002",
            ],
        }
    )

    integrated_items = pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O001",
                "O002",
            ],
        }
    )

    aggregated_orders = pd.DataFrame(
        {
            "order_id": [
                "O001",
                "O002",
            ],
            "total_items": [
                2,
                1,
            ],
        }
    )

    labeled_dataset = aggregated_orders.assign(is_delayed=[0, 1])

    original_load_configuration = pipeline.load_configuration

    original_verify_artifacts = pipeline.verify_published_artifacts

    def fake_configuration():

        calls.append("configuration")

        return original_load_configuration()

    def fake_raw_validation():

        calls.append("raw_validation")

        return {
            "stages": [
                {
                    "status": "passed",
                }
            ]
        }

    def fake_integration(config):

        calls.append("data_integration")

        assert "datasets" in config

        return (
            prepared_orders,
            integrated_items,
            {
                "integrated_orders": 2,
                "integrated_order_item_rows": 3,
            },
        )

    def fake_aggregation(items):

        calls.append("order_aggregation")

        assert items is integrated_items

        return (
            aggregated_orders,
            {
                "aggregated_orders": 2,
            },
        )

    def fake_target_generation(
        orders,
        features,
    ):

        calls.append("target_generation")

        assert orders is prepared_orders

        assert features is aggregated_orders

        return (
            labeled_dataset,
            {
                "labeled_orders": 2,
            },
        )

    def fake_processed_validation(
        dataset,
        expected_order_ids,
        expected_item_count,
    ):

        calls.append("processed_validation")

        assert dataset is labeled_dataset

        assert list(expected_order_ids) == [
            "O001",
            "O002",
        ]

        assert expected_item_count == 3

        return {
            "status": "passed",
            "allow_export": True,
            "checks_executed": 30,
            "failed_checks": [],
        }

    def fake_export(
        dataset,
        expected_order_ids,
        expected_item_count,
        dataset_path,
        manifest_path,
    ):

        calls.append("dataset_export")

        assert dataset is labeled_dataset

        assert list(expected_order_ids) == [
            "O001",
            "O002",
        ]

        assert expected_item_count == 3

        dataset_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Controlled bytes for orchestration-level integrity tests.
        dataset_path.write_bytes(b"shipintel-test-artifact")

        manifest = {
            "file_name": dataset_path.name,
            "row_count": len(dataset),
            "column_count": len(dataset.columns),
            "file_size_bytes": (dataset_path.stat().st_size),
            "sha256": calculate_sha256(dataset_path),
        }

        pipeline.write_json_report(
            manifest_path,
            manifest,
        )

        return manifest

    def fake_verification(manifest):

        calls.append("artifact_verification")

        original_verify_artifacts(manifest)

    replacements = {
        "load_configuration": fake_configuration,
        "run_raw_quality_gate": fake_raw_validation,
        "build_integrated_dataset": fake_integration,
        "aggregate_orders": fake_aggregation,
        "build_labeled_dataset": fake_target_generation,
        "validate_processed_dataset": fake_processed_validation,
        "export_dataset": fake_export,
        "verify_published_artifacts": fake_verification,
    }

    for name, replacement in replacements.items():
        monkeypatch.setattr(
            pipeline,
            name,
            replacement,
        )

    return calls


def test_successful_pipeline(
    isolated_paths,
    mocked_pipeline,
):
    """Verify successful execution of every pipeline stage."""

    report = pipeline.run_pipeline()

    assert report["status"] == "passed"

    assert report["stages_passed"] == 8

    assert report["stages_failed"] == 0

    assert report["stages_skipped"] == 0

    assert report["failed_stage"] is None

    assert report["error"] is None

    assert mocked_pipeline == list(pipeline.PIPELINE_STAGES)

    assert all(stage["status"] == "passed" for stage in report["stages"].values())

    assert all(stage["duration_seconds"] >= 0 for stage in report["stages"].values())

    assert len(report["run_id"]) == 32

    report_path = isolated_paths["report_dir"] / "etl_pipeline_report.json"

    published_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert published_report == report

    assert isolated_paths["dataset_path"].is_file()

    assert isolated_paths["manifest_path"].is_file()


@pytest.mark.parametrize(
    ("stage_name", "function_name"),
    [
        (
            "configuration",
            "load_configuration",
        ),
        (
            "raw_validation",
            "run_raw_quality_gate",
        ),
        (
            "data_integration",
            "build_integrated_dataset",
        ),
        (
            "order_aggregation",
            "aggregate_orders",
        ),
        (
            "target_generation",
            "build_labeled_dataset",
        ),
        (
            "processed_validation",
            "validate_processed_dataset",
        ),
        (
            "dataset_export",
            "export_dataset",
        ),
        (
            "artifact_verification",
            "verify_published_artifacts",
        ),
    ],
)
def test_stage_failure_stops_pipeline(
    isolated_paths,
    mocked_pipeline,
    monkeypatch,
    stage_name,
    function_name,
):
    """Verify that a failure prevents downstream execution."""

    def fail_stage(*args, **kwargs):

        mocked_pipeline.append(stage_name)

        raise RuntimeError("Simulated stage failure")

    monkeypatch.setattr(
        pipeline,
        function_name,
        fail_stage,
    )

    report = pipeline.run_pipeline()

    failed_index = pipeline.PIPELINE_STAGES.index(stage_name)

    assert report["status"] == "failed"

    assert report["failed_stage"] == stage_name

    assert report["stages_failed"] == 1

    assert report["stages_passed"] == (failed_index)

    assert report["stages_skipped"] == (
        len(pipeline.PIPELINE_STAGES) - failed_index - 1
    )

    assert report["error"]["type"] == ("RuntimeError")

    assert report["error"]["message"] == ("Simulated stage failure")

    assert mocked_pipeline == list(pipeline.PIPELINE_STAGES[: failed_index + 1])

    for later_stage in pipeline.PIPELINE_STAGES[failed_index + 1 :]:
        assert report["stages"][later_stage]["status"] == "skipped"

    if failed_index <= pipeline.PIPELINE_STAGES.index("dataset_export"):
        assert not isolated_paths["dataset_path"].exists()


def test_processed_quality_gate_blocks_export(
    isolated_paths,
    mocked_pipeline,
    monkeypatch,
):
    """Block export when processed data fails validation."""

    def rejected_validation(*args, **kwargs):

        mocked_pipeline.append("processed_validation")

        return {
            "status": "failed",
            "allow_export": False,
            "failed_checks": [
                "target_matches_dates",
            ],
        }

    monkeypatch.setattr(
        pipeline,
        "validate_processed_dataset",
        rejected_validation,
    )

    report = pipeline.run_pipeline()

    assert report["status"] == "failed"

    assert report["failed_stage"] == ("processed_validation")

    assert report["stages"]["dataset_export"]["status"] == "skipped"

    assert "dataset_export" not in (mocked_pipeline)

    assert not isolated_paths["dataset_path"].exists()

    validation_path = isolated_paths["report_dir"] / "processed_dataset_validation.json"

    saved_validation = json.loads(validation_path.read_text(encoding="utf-8"))

    assert saved_validation["allow_export"] is False


def test_raw_quality_gate_success(
    isolated_paths,
    monkeypatch,
):
    """Accept a successful process with a newly generated report."""

    summary_path = isolated_paths["report_dir"] / "validation_summary.json"

    summary = {
        "stages": [
            {
                "status": "passed",
            }
        ]
    }

    def successful_process(*args, **kwargs):

        pipeline.write_json_report(
            summary_path,
            summary,
        )

        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        successful_process,
    )

    result = pipeline.run_raw_quality_gate()

    assert result == summary


def test_raw_quality_gate_nonzero_exit(
    isolated_paths,
    monkeypatch,
):
    """Reject a nonzero raw validation process exit code."""

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1),
    )

    with pytest.raises(
        RuntimeError,
        match="Raw data quality gate blocked ETL",
    ):
        pipeline.run_raw_quality_gate()


def test_missing_raw_summary_rejected(
    isolated_paths,
    monkeypatch,
):
    """Reject a successful process without a generated report."""

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    with pytest.raises(
        RuntimeError,
        match="summary was not generated",
    ):
        pipeline.run_raw_quality_gate()


def test_stale_raw_summary_rejected(
    isolated_paths,
    monkeypatch,
):
    """Reject an existing raw report that was not refreshed."""

    summary_path = isolated_paths["report_dir"] / "validation_summary.json"

    pipeline.write_json_report(
        summary_path,
        {
            "stages": [
                {
                    "status": "passed",
                }
            ]
        },
    )

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    with pytest.raises(
        RuntimeError,
        match="summary was not refreshed",
    ):
        pipeline.run_raw_quality_gate()


def test_invalid_raw_summary_rejected(
    isolated_paths,
    monkeypatch,
):
    """Reject a newly written report without validation stages."""

    summary_path = isolated_paths["report_dir"] / "validation_summary.json"

    def invalid_process(*args, **kwargs):

        pipeline.write_json_report(
            summary_path,
            {
                "stages": [],
            },
        )

        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        invalid_process,
    )

    with pytest.raises(
        ValueError,
        match="Invalid raw validation summary",
    ):
        pipeline.run_raw_quality_gate()


def test_manifest_mismatch_rejected(
    isolated_paths,
    mocked_pipeline,
):
    """Reject a published manifest that differs from the current run."""

    report = pipeline.run_pipeline()

    expected_manifest = report["dataset_manifest"]

    modified_manifest = dict(expected_manifest)

    modified_manifest["row_count"] = 999

    pipeline.write_json_report(
        isolated_paths["manifest_path"],
        modified_manifest,
    )

    with pytest.raises(
        ValueError,
        match="Published manifest does not match",
    ):
        pipeline.verify_published_artifacts(expected_manifest)
