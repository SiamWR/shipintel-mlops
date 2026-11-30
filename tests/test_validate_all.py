"""Unit tests for the consolidated data validation pipeline."""

import json
from types import SimpleNamespace

import pytest

from src.data.validate_all import (
    VALIDATION_STAGES,
    extract_counts,
    run_stage,
    summarize_results,
)


def make_stage_result(
    status="passed",
    passed=9,
    warnings=0,
    failed=0,
    skipped=0,
):
    """Create a controlled validation-stage result."""

    return {
        "stage": "sample_stage",
        "status": status,
        "expected_checks": 9,
        "counts": {
            "checked": 9,
            "passed": passed,
            "warnings": warnings,
            "failed": failed,
            "skipped": skipped,
        },
    }


def test_extract_structural_counts():
    """Verify standardization of structural report counts."""

    report = {
        "validation_stage": "schema_and_primary_keys",
        "datasets_checked": 9,
        "datasets_passed": 9,
        "datasets_failed": 0,
    }

    counts = extract_counts(
        report,
        VALIDATION_STAGES[0],
    )

    assert counts["checked"] == 9
    assert counts["passed"] == 9
    assert counts["warnings"] == 0
    assert counts["failed"] == 0


def test_inconsistent_report_rejected():
    """Reject reports containing inconsistent counts."""

    report = {
        "validation_stage": "schema_and_primary_keys",
        "datasets_checked": 9,
        "datasets_passed": 8,
        "datasets_failed": 0,
    }

    with pytest.raises(ValueError):
        extract_counts(
            report,
            VALIDATION_STAGES[0],
        )


def test_all_passed_quality_gate():
    """Allow ETL when validation succeeds."""

    result = summarize_results([make_stage_result()])

    assert result["quality_gate"] == "passed"
    assert result["allow_etl"] is True


def test_warnings_allowed():
    """Allow ETL when only noncritical warnings exist."""

    result = summarize_results(
        [
            make_stage_result(
                status="warning",
                passed=7,
                warnings=2,
            )
        ]
    )

    assert result["quality_gate"] == "passed"
    assert result["allow_etl"] is True
    assert result["checks_with_warnings"] == 2


def test_critical_failure_blocks_etl():
    """Block ETL when a mandatory validation fails."""

    result = summarize_results(
        [
            make_stage_result(
                status="failed",
                passed=8,
                failed=1,
            )
        ]
    )

    assert result["quality_gate"] == "failed"
    assert result["allow_etl"] is False


def test_missing_report_counts_block_etl():
    """Block ETL when validation evidence is unavailable."""

    stage = make_stage_result(status="failed")
    stage["counts"] = None

    result = summarize_results([stage])

    assert result["allow_etl"] is False
    assert result["total_checks"] == 0


def test_skipped_checks_block_etl():
    """Reject unexpected skipped checks."""

    result = summarize_results(
        [
            make_stage_result(
                passed=8,
                skipped=1,
            )
        ]
    )

    assert result["allow_etl"] is False


def test_empty_pipeline_blocks_etl():
    """Reject an empty validation pipeline."""

    result = summarize_results([])

    assert result["allow_etl"] is False


def test_successful_stage_execution(
    tmp_path,
    monkeypatch,
):
    """Verify execution with a newly generated report."""

    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    stage = VALIDATION_STAGES[0]

    report_path = report_dir / stage["report"]

    def fake_run(*args, **kwargs):

        report_path.write_text(
            json.dumps(
                {
                    "validation_stage": stage["name"],
                    "datasets_checked": 9,
                    "datasets_passed": 9,
                    "datasets_failed": 0,
                }
            ),
            encoding="utf-8",
        )

        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "src.data.validate_all.subprocess.run",
        fake_run,
    )

    result = run_stage(stage, tmp_path)

    assert result["status"] == "passed"
    assert result["exit_code"] == 0


def test_stale_report_rejected(
    tmp_path,
    monkeypatch,
):
    """Reject a report not refreshed by the current execution."""

    report_dir = tmp_path / "reports"
    report_dir.mkdir()

    stage = VALIDATION_STAGES[0]

    report_path = report_dir / stage["report"]

    report_path.write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.data.validate_all.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    result = run_stage(stage, tmp_path)

    assert result["status"] == "failed"
    assert "not refreshed" in result["error"]


def test_subprocess_failure(
    tmp_path,
    monkeypatch,
):
    """Detect a validation process that cannot execute."""

    def fake_run(*args, **kwargs):
        raise OSError("Execution failed")

    monkeypatch.setattr(
        "src.data.validate_all.subprocess.run",
        fake_run,
    )

    result = run_stage(
        VALIDATION_STAGES[0],
        tmp_path,
    )

    assert result["status"] == "failed"
    assert result["error"] is not None
