"""Orchestrate the complete ShipIntel ETL workflow."""

import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import yaml

from src.data.data_integration import build_integrated_dataset
from src.data.dataset_export import (
    DATASET_PATH,
    MANIFEST_PATH,
    export_dataset,
    verify_dataset_file,
)
from src.data.order_aggregation import aggregate_orders
from src.data.processed_validation import validate_processed_dataset
from src.data.target_generation import build_labeled_dataset
from src.data.validation import (
    REPORT_DIR,
    SCHEMA_PATH,
)

PROJECT_ROOT = SCHEMA_PATH.parent.parent

PIPELINE_NAME = "shipintel_etl"

REPORT_VERSION = 1

LOGGER = logging.getLogger(__name__)


PIPELINE_STAGES = (
    "configuration",
    "raw_validation",
    "data_integration",
    "order_aggregation",
    "target_generation",
    "processed_validation",
    "dataset_export",
    "artifact_verification",
)


def utc_now() -> str:
    """Return the current timestamp in UTC."""

    return datetime.now(UTC).isoformat()


def write_json_report(
    path: Path,
    report: dict,
) -> None:
    """Write a JSON report using staged file replacement."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        prefix=".shipintel-report-",
        dir=path.parent,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name

        temporary_path.write_text(
            json.dumps(
                report,
                indent=4,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary_path.replace(path)


def load_configuration() -> dict:
    """Load and verify the pipeline configuration."""

    with SCHEMA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    # Reject an incorrect configuration type.
    if not isinstance(config, dict):
        raise TypeError("Pipeline configuration must be a mapping.")

    required_sections = (
        "datasets",
        "business_rules",
    )

    missing_sections = [
        section for section in required_sections if section not in config
    ]

    # Reject a valid mapping with missing required sections.
    if missing_sections:
        raise ValueError(f"Missing configuration sections: {missing_sections}")

    # Validate the type of each required section.
    for section in required_sections:
        if not isinstance(config[section], dict):
            raise TypeError(f"Invalid configuration section: '{section}'.")

    return config


def file_signature(
    path: Path,
) -> tuple[int, int] | None:
    """Return file modification metadata for freshness checks."""

    try:
        metadata = path.stat()

    except FileNotFoundError:
        return None

    return (
        metadata.st_mtime_ns,
        metadata.st_size,
    )


def run_raw_quality_gate() -> dict:
    """Execute the existing raw validation pipeline."""

    summary_path = REPORT_DIR / "validation_summary.json"

    previous_signature = file_signature(summary_path)

    command = [
        sys.executable,
        "-m",
        "src.data.validate_all",
    ]

    LOGGER.info("Executing raw dataset validation.")

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
    )

    # The raw validation process must authorize ETL.
    if result.returncode != 0:
        raise RuntimeError(
            f"Raw data quality gate blocked ETL. Exit code: {result.returncode}."
        )

    current_signature = file_signature(summary_path)

    # Reject missing validation evidence.
    if current_signature is None:
        raise RuntimeError("Raw validation summary was not generated.")

    # Reject stale validation evidence.
    if current_signature == previous_signature:
        raise RuntimeError("Raw validation summary was not refreshed.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # Verify the consolidated validation report.
    if not isinstance(summary, dict) or not summary.get("stages"):
        raise ValueError("Invalid raw validation summary.")

    LOGGER.info("Raw data quality gate passed.")

    return summary


def execute_and_save_report(
    operation,
    report_name: str,
):
    """Execute a transformation and persist its returned report."""

    result = operation()

    report = result[-1]

    # A transformation report must be a dictionary.
    if not isinstance(report, dict):
        raise TypeError(f"Invalid report returned by '{report_name}'.")

    write_json_report(
        REPORT_DIR / report_name,
        report,
    )

    return result


def run_processed_quality_gate(
    dataset,
    expected_order_ids,
    expected_item_count: int,
) -> dict:
    """Validate the current historical dataset."""

    report = validate_processed_dataset(
        dataset,
        expected_order_ids,
        expected_item_count,
    )

    write_json_report(
        REPORT_DIR / "processed_dataset_validation.json",
        report,
    )

    # Prevent export when processed validation fails.
    if report["status"] != "passed" or report["allow_export"] is not True:
        raise RuntimeError(
            "Processed dataset quality gate blocked export. "
            f"Failed checks: {report['failed_checks']}"
        )

    return report


def verify_published_artifacts(
    expected_manifest: dict,
) -> None:
    """Verify the published dataset and its corresponding manifest."""

    published_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if published_manifest != expected_manifest:
        raise ValueError("Published manifest does not match the current export result.")

    verify_dataset_file(
        DATASET_PATH,
        published_manifest,
    )


def run_pipeline() -> dict:
    """Execute all ETL stages and return the execution report."""

    pipeline_start = perf_counter()

    report_path = REPORT_DIR / "etl_pipeline_report.json"

    report = {
        "pipeline_name": PIPELINE_NAME,
        "report_version": REPORT_VERSION,
        "run_id": uuid4().hex,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "duration_seconds": None,
        "failed_stage": None,
        "error": None,
        "stages": {
            name: {
                "status": "skipped",
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
            }
            for name in PIPELINE_STAGES
        },
        "raw_validation_summary": None,
        "processed_validation_summary": None,
        "dataset_manifest": None,
    }

    # Mark the current run as active before execution.
    write_json_report(
        report_path,
        report,
    )

    def run_stage(
        name: str,
        operation,
    ):
        """Execute and track an individual pipeline stage."""

        stage = report["stages"][name]

        stage_start = perf_counter()

        stage["status"] = "running"

        stage["started_at"] = utc_now()

        LOGGER.info(
            "stage=%s status=running",
            name,
        )

        try:
            result = operation()

        except Exception as error:
            stage["status"] = "failed"

            report["failed_stage"] = name

            report["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }

            LOGGER.error(
                "stage=%s status=failed error=%s",
                name,
                error,
            )

            raise

        else:
            stage["status"] = "passed"

            return result

        finally:
            stage["finished_at"] = utc_now()

            stage["duration_seconds"] = round(
                perf_counter() - stage_start,
                6,
            )

            LOGGER.info(
                "stage=%s status=%s duration_seconds=%.6f",
                name,
                stage["status"],
                stage["duration_seconds"],
            )

    try:
        # -----------------------------------------------------
        # Stage 1: Configuration
        # -----------------------------------------------------

        config = run_stage(
            "configuration",
            load_configuration,
        )

        # -----------------------------------------------------
        # Stage 2: Raw data quality gate
        # -----------------------------------------------------

        raw_summary = run_stage(
            "raw_validation",
            run_raw_quality_gate,
        )

        report["raw_validation_summary"] = raw_summary

        # -----------------------------------------------------
        # Stage 3: Ingestion, preprocessing and integration
        # -----------------------------------------------------

        prepared_orders, integrated_items, _ = run_stage(
            "data_integration",
            lambda: execute_and_save_report(
                lambda: build_integrated_dataset(config),
                "data_integration.json",
            ),
        )

        # -----------------------------------------------------
        # Stage 4: Order-level aggregation
        # -----------------------------------------------------

        aggregated_orders, _ = run_stage(
            "order_aggregation",
            lambda: execute_and_save_report(
                lambda: aggregate_orders(integrated_items),
                "order_aggregation.json",
            ),
        )

        # -----------------------------------------------------
        # Stage 5: Historical target generation
        # -----------------------------------------------------

        labeled_dataset, _ = run_stage(
            "target_generation",
            lambda: execute_and_save_report(
                lambda: build_labeled_dataset(
                    prepared_orders,
                    aggregated_orders,
                ),
                "target_generation.json",
            ),
        )

        expected_order_ids = prepared_orders["order_id"]

        expected_item_count = len(integrated_items)

        # -----------------------------------------------------
        # Stage 6: Processed dataset quality gate
        # -----------------------------------------------------

        processed_summary = run_stage(
            "processed_validation",
            lambda: run_processed_quality_gate(
                labeled_dataset,
                expected_order_ids,
                expected_item_count,
            ),
        )

        report["processed_validation_summary"] = processed_summary

        # -----------------------------------------------------
        # Stage 7: Validated Parquet export
        # -----------------------------------------------------

        manifest = run_stage(
            "dataset_export",
            lambda: export_dataset(
                dataset=labeled_dataset,
                expected_order_ids=expected_order_ids,
                expected_item_count=expected_item_count,
                dataset_path=DATASET_PATH,
                manifest_path=MANIFEST_PATH,
            ),
        )

        # -----------------------------------------------------
        # Stage 8: Published artifact verification
        # -----------------------------------------------------

        run_stage(
            "artifact_verification",
            lambda: verify_published_artifacts(manifest),
        )

        report["dataset_manifest"] = manifest

        report["status"] = "passed"

    except Exception as error:
        report["status"] = "failed"

        if report["error"] is None:
            report["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }

        LOGGER.exception("ShipIntel ETL pipeline failed.")

    finally:
        report["finished_at"] = utc_now()

        report["duration_seconds"] = round(
            perf_counter() - pipeline_start,
            6,
        )

        report["stages_passed"] = sum(
            stage["status"] == "passed" for stage in report["stages"].values()
        )

        report["stages_failed"] = sum(
            stage["status"] == "failed" for stage in report["stages"].values()
        )

        report["stages_skipped"] = sum(
            stage["status"] == "skipped" for stage in report["stages"].values()
        )

        # Publish the consolidated execution report.
        write_json_report(
            report_path,
            report,
        )

    return report


def main() -> int:
    """Execute the ETL pipeline from the command line."""

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    print("=" * 65)

    print("SHIPINTEL AUTOMATED ETL PIPELINE")

    print("=" * 65, flush=True)

    report = run_pipeline()

    print("\nPIPELINE EXECUTION SUMMARY")

    print("-" * 65)

    print(f"Run ID: {report['run_id']}")

    for name, stage in report["stages"].items():
        duration = stage["duration_seconds"]

        duration_text = f"{duration:.3f}s" if duration is not None else "-"

        print(f"{name:<26} {stage['status'].upper():<10} {duration_text}")

    print("-" * 65)

    print(f"Stages passed: {report['stages_passed']}")

    print(f"Stages failed: {report['stages_failed']}")

    print(f"Stages skipped: {report['stages_skipped']}")

    print(f"Total execution time: {report['duration_seconds']:.3f}s")

    print(f"PIPELINE STATUS: {report['status'].upper()}")

    if report["status"] == "passed":
        manifest = report["dataset_manifest"]

        print("\nEXPORTED DATASET")

        print("-" * 65)

        print(f"Rows: {manifest['row_count']:,}")

        print(f"Columns: {manifest['column_count']}")

        print(f"SHA-256: {manifest['sha256']}")

    else:
        print(f"Failed stage: {report['failed_stage']}")

        print(f"Error: {report['error']}")

    print(f"\nExecution report: {REPORT_DIR / 'etl_pipeline_report.json'}")

    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
