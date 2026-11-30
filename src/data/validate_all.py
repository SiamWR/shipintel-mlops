"""Execute all data validation stages and enforce a quality gate."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports"


VALIDATION_STAGES = (
    {
        "name": "schema_and_primary_keys",
        "module": "src.data.validation",
        "report": "data_validation.json",
        "prefix": "datasets",
        "expected_checks": 9,
    },
    {
        "name": "foreign_keys",
        "module": "src.data.relationships",
        "report": "relationship_validation.json",
        "prefix": "relationships",
        "expected_checks": 6,
    },
    {
        "name": "numeric_ranges",
        "module": "src.data.numeric_validation",
        "report": "numeric_validation.json",
        "prefix": "rules",
        "expected_checks": 13,
    },
    {
        "name": "timestamps",
        "module": "src.data.timestamp_validation",
        "report": "timestamp_validation.json",
        "prefix": "rules",
        "expected_checks": 12,
    },
    {
        "name": "business_rules",
        "module": "src.data.business_validation",
        "report": "business_validation.json",
        "prefix": "rules",
        "expected_checks": 12,
    },
)


def extract_counts(report: dict, stage: dict) -> dict:
    """Extract and verify standardized validation counts."""

    if report["validation_stage"] != stage["name"]:
        raise ValueError("Unexpected validation stage in report.")

    prefix = stage["prefix"]

    counts = {
        "checked": report[f"{prefix}_checked"],
        "passed": report[f"{prefix}_passed"],
        "warnings": (report["rules_with_warnings"] if prefix == "rules" else 0),
        "failed": report[f"{prefix}_failed"],
        "skipped": (report["rules_skipped"] if stage["name"] == "timestamps" else 0),
    }

    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("Invalid validation counts.")

    if counts["checked"] != stage["expected_checks"]:
        raise ValueError("Unexpected number of validation checks.")

    total_outcomes = (
        counts["passed"] + counts["warnings"] + counts["failed"] + counts["skipped"]
    )

    if total_outcomes != counts["checked"]:
        raise ValueError("Inconsistent validation counts.")

    return counts


def run_stage(
    stage: dict,
    project_root: Path,
) -> dict:
    """Execute one validation module and verify its report."""

    report_path = project_root / "reports" / stage["report"]

    result = {
        "stage": stage["name"],
        "module": stage["module"],
        "report": f"reports/{stage['report']}",
        "expected_checks": stage["expected_checks"],
        "exit_code": None,
        "status": "failed",
        "counts": None,
        "error": None,
    }

    try:
        previous_mtime = (
            report_path.stat().st_mtime_ns if report_path.exists() else None
        )

        completed = subprocess.run(
            [sys.executable, "-m", stage["module"]],
            cwd=project_root,
            check=False,
        )

        result["exit_code"] = completed.returncode

        if not report_path.is_file():
            raise FileNotFoundError(f"Report was not generated: {stage['report']}")

        current_mtime = report_path.stat().st_mtime_ns

        if previous_mtime == current_mtime:
            raise ValueError(f"Report was not refreshed: {stage['report']}")

        with report_path.open("r", encoding="utf-8") as file:
            report = json.load(file)

        counts = extract_counts(report, stage)

        result["counts"] = counts

        if completed.returncode != 0:
            result["error"] = f"Module exited with code {completed.returncode}"

        elif counts["failed"] > 0:
            result["error"] = "Critical checks failed."

        elif counts["skipped"] > 0:
            result["error"] = "Unexpected skipped checks."

        elif counts["warnings"] > 0:
            result["status"] = "warning"

        else:
            result["status"] = "passed"

    except (OSError, ValueError, KeyError, TypeError) as error:
        result["error"] = str(error)

    return result


def summarize_results(results: list[dict]) -> dict:
    """Consolidate validation results and determine the quality gate."""

    totals = {
        "checked": 0,
        "passed": 0,
        "warnings": 0,
        "failed": 0,
        "skipped": 0,
    }

    for result in results:
        counts = result["counts"]

        if counts is not None:
            for key in totals:
                totals[key] += counts[key]

    expected_checks = sum(result["expected_checks"] for result in results)

    failed_stages = sum(result["status"] == "failed" for result in results)

    warning_stages = sum(result["status"] == "warning" for result in results)

    gate_passed = (
        bool(results)
        and failed_stages == 0
        and totals["failed"] == 0
        and totals["skipped"] == 0
        and totals["checked"] == expected_checks
    )

    return {
        "quality_gate": ("passed" if gate_passed else "failed"),
        "allow_etl": gate_passed,
        "stages_checked": len(results),
        "stages_passed": (len(results) - failed_stages - warning_stages),
        "stages_with_warnings": warning_stages,
        "stages_failed": failed_stages,
        "expected_checks": expected_checks,
        "total_checks": totals["checked"],
        "checks_passed": totals["passed"],
        "checks_with_warnings": totals["warnings"],
        "checks_failed": totals["failed"],
        "checks_skipped": totals["skipped"],
    }


def main() -> int:
    """Execute the complete data validation pipeline."""

    results = []

    print("=" * 70, flush=True)
    print("SHIPINTEL CONSOLIDATED VALIDATION", flush=True)
    print("=" * 70, flush=True)

    for stage in VALIDATION_STAGES:
        print(
            f"\nExecuting stage: {stage['name']}",
            flush=True,
        )

        result = run_stage(stage, PROJECT_ROOT)

        results.append(result)

        print(f"Stage result: {result['status'].upper()}")

        if result["error"]:
            print(f"Error: {result['error']}")

    summary = summarize_results(results)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        **summary,
        "stages": results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "validation_summary.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 70)
    print("CONSOLIDATED VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Stages checked: {summary['stages_checked']}")
    print(f"Stages passed: {summary['stages_passed']}")
    print(f"Stages with warnings: {summary['stages_with_warnings']}")
    print(f"Stages failed: {summary['stages_failed']}")

    print(f"\nTotal checks: {summary['total_checks']}")
    print(f"Checks passed: {summary['checks_passed']}")
    print(f"Checks with warnings: {summary['checks_with_warnings']}")
    print(f"Checks failed: {summary['checks_failed']}")
    print(f"Checks skipped: {summary['checks_skipped']}")

    print(f"\nQUALITY GATE: {summary['quality_gate'].upper()}")

    print(f"ETL allowed: {summary['allow_etl']}")
    print(f"Report saved to: {report_path}")

    return 0 if summary["allow_etl"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
