"""Validate logistics business rules and training eligibility."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.data.timestamp_validation import validate_timestamp

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "configs" / "data_schema.yaml"
REPORT_DIR = PROJECT_ROOT / "reports"


def create_rule_result(
    name: str,
    checked_rows: int,
    violation_rows: int,
    severity: str = "warning",
) -> dict:
    """Create a standardized business-rule result."""

    if violation_rows == 0:
        status = "passed"
    elif severity == "error":
        status = "failed"
    else:
        status = "warning"

    return {
        "rule": name,
        "status": status,
        "severity": severity,
        "checked_rows": checked_rows,
        "violation_rows": violation_rows,
    }


def normalize_zip_prefix(
    series: pd.Series,
    length: int = 5,
) -> pd.Series:
    """Normalize numeric ZIP prefixes while preserving missing values."""

    values = series.astype("string").str.strip()

    valid_mask = values.str.fullmatch(rf"[0-9]{{1,{length}}}").fillna(False)

    return values.where(valid_mask).str.zfill(length)


def geographic_screening_mask(
    df: pd.DataFrame,
    bounds: dict,
) -> pd.Series:
    """Identify coordinates within the configured screening range."""

    latitude = pd.to_numeric(
        df["geolocation_lat"],
        errors="coerce",
    )

    longitude = pd.to_numeric(
        df["geolocation_lng"],
        errors="coerce",
    )

    latitude_valid = latitude.between(
        bounds["latitude_min"],
        bounds["latitude_max"],
    )

    longitude_valid = longitude.between(
        bounds["longitude_min"],
        bounds["longitude_max"],
    )

    return (latitude_valid & longitude_valid).fillna(False)


def calculate_lookup_coverage(
    source: pd.Series,
    lookup: pd.Series,
) -> dict:
    """Measure how many source records match a lookup table."""

    missing_mask = source.isna()

    matched_mask = ~missing_mask & source.isin(lookup.dropna())

    unmatched_mask = ~missing_mask & ~matched_mask

    total_rows = len(source)
    matched_rows = int(matched_mask.sum())

    return {
        "total_rows": total_rows,
        "matched_rows": matched_rows,
        "missing_rows": int(missing_mask.sum()),
        "unmatched_rows": int(unmatched_mask.sum()),
        "coverage_percentage": (
            round(matched_rows / total_rows * 100, 2) if total_rows > 0 else 0.0
        ),
    }


def evaluate_training_eligibility(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    delivered_status: str = "delivered",
) -> tuple[pd.Series, dict]:
    """Identify orders eligible for initial supervised learning."""

    purchase, _ = validate_timestamp(orders["order_purchase_timestamp"])

    approval, _ = validate_timestamp(
        orders["order_approved_at"],
        allow_missing=True,
    )

    delivery, _ = validate_timestamp(
        orders["order_delivered_customer_date"],
        allow_missing=True,
    )

    estimated, _ = validate_timestamp(orders["order_estimated_delivery_date"])

    delivered = orders["order_status"].eq(delivered_status).fillna(False)

    valid_purchase = purchase.notna()
    valid_approval = approval.notna()
    valid_delivery = delivery.notna()
    valid_estimated = estimated.notna()

    purchase_before_approval = purchase <= approval

    approval_before_delivery = approval <= delivery

    approval_before_deadline = approval.dt.normalize() <= estimated.dt.normalize()

    has_items = orders["order_id"].isin(order_items["order_id"])

    eligible = (
        delivered
        & valid_purchase
        & valid_approval
        & valid_delivery
        & valid_estimated
        & purchase_before_approval
        & approval_before_delivery
        & approval_before_deadline
        & has_items
    ).fillna(False)

    reasons = {
        "not_delivered": int((~delivered).sum()),
        "invalid_purchase": int((delivered & ~valid_purchase).sum()),
        "invalid_approval": int((delivered & ~valid_approval).sum()),
        "invalid_delivery": int((delivered & ~valid_delivery).sum()),
        "invalid_estimated_delivery": int((delivered & ~valid_estimated).sum()),
        "purchase_after_approval": int(
            (delivered & valid_purchase & valid_approval & (purchase > approval)).sum()
        ),
        "delivery_before_approval": int(
            (delivered & valid_approval & valid_delivery & (delivery < approval)).sum()
        ),
        "already_overdue_at_approval": int(
            (
                delivered & valid_approval & valid_estimated & ~approval_before_deadline
            ).sum()
        ),
        "delivered_without_items": int((delivered & ~has_items).sum()),
    }

    total_rows = len(orders)
    eligible_rows = int(eligible.sum())

    report = {
        "total_orders": total_rows,
        "delivered_orders": int(delivered.sum()),
        "eligible_orders": eligible_rows,
        "excluded_orders": total_rows - eligible_rows,
        "eligibility_percentage": (
            round(eligible_rows / total_rows * 100, 2) if total_rows > 0 else 0.0
        ),
        "exclusion_reasons": reasons,
        "reason_counts_may_overlap": True,
    }

    return eligible, report


def main() -> int:
    """Execute business-rule validation."""

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    specification = config["business_rules"]

    required_tables = (
        "orders",
        "customers",
        "sellers",
        "geolocation",
        "products",
        "order_items",
        "category_translation",
    )

    tables = {}

    for name in required_tables:
        filename = config["datasets"][name]["filename"]

        tables[name] = pd.read_csv(
            RAW_DATA_DIR / filename,
            dtype="string",
            keep_default_na=False,
            na_values=[""],
        )

    orders = tables["orders"]
    customers = tables["customers"]
    sellers = tables["sellers"]
    geolocation = tables["geolocation"]
    products = tables["products"]
    order_items = tables["order_items"]
    translations = tables["category_translation"]

    results = []

    delivered = (
        orders["order_status"].eq(specification["delivered_status"]).fillna(False)
    )

    delivered_count = int(delivered.sum())

    unknown_status = ~orders["order_status"].isin(
        specification["allowed_order_statuses"]
    )

    results.append(
        create_rule_result(
            "recognized_order_status",
            len(orders),
            int(unknown_status.sum()),
            severity="error",
        )
    )

    _, eligibility = evaluate_training_eligibility(
        orders,
        order_items,
        specification["delivered_status"],
    )

    reasons = eligibility["exclusion_reasons"]

    results.append(
        create_rule_result(
            "delivered_orders_have_delivery_timestamp",
            delivered_count,
            reasons["invalid_delivery"],
        )
    )

    results.append(
        create_rule_result(
            "delivered_orders_have_approval_timestamp",
            delivered_count,
            reasons["invalid_approval"],
        )
    )

    results.append(
        create_rule_result(
            "delivered_orders_have_items",
            delivered_count,
            reasons["delivered_without_items"],
        )
    )

    zip_length = specification["zip_prefix_length"]

    customer_zip = normalize_zip_prefix(
        customers["customer_zip_code_prefix"],
        zip_length,
    )

    seller_zip = normalize_zip_prefix(
        sellers["seller_zip_code_prefix"],
        zip_length,
    )

    geo_zip = normalize_zip_prefix(
        geolocation["geolocation_zip_code_prefix"],
        zip_length,
    )

    for name, series in (
        ("customer_zip_format", customer_zip),
        ("seller_zip_format", seller_zip),
        ("geolocation_zip_format", geo_zip),
    ):
        results.append(
            create_rule_result(
                name,
                len(series),
                int(series.isna().sum()),
            )
        )

    valid_coordinates = geographic_screening_mask(
        geolocation,
        specification["geographic_screening"],
    )

    results.append(
        create_rule_result(
            "plausible_geographic_coordinates",
            len(geolocation),
            int((~valid_coordinates).sum()),
        )
    )

    usable_geo_zip = geo_zip.loc[valid_coordinates]

    customer_coverage = calculate_lookup_coverage(
        customer_zip,
        usable_geo_zip,
    )

    seller_coverage = calculate_lookup_coverage(
        seller_zip,
        usable_geo_zip,
    )

    for name, coverage in (
        ("customer_geographic_coverage", customer_coverage),
        ("seller_geographic_coverage", seller_coverage),
    ):
        results.append(
            create_rule_result(
                name,
                coverage["total_rows"],
                coverage["missing_rows"] + coverage["unmatched_rows"],
            )
        )

    product_categories = (
        products["product_category_name"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
    )

    category_coverage = calculate_lookup_coverage(
        product_categories,
        translations["product_category_name"],
    )

    results.append(
        create_rule_result(
            "product_category_translation_coverage",
            int(product_categories.notna().sum()),
            category_coverage["unmatched_rows"],
        )
    )

    results.append(
        create_rule_result(
            "eligible_training_population_exists",
            len(orders),
            int(eligibility["eligible_orders"] == 0),
            severity="error",
        )
    )

    passed_count = sum(result["status"] == "passed" for result in results)

    warning_count = sum(result["status"] == "warning" for result in results)

    failed_count = sum(result["status"] == "failed" for result in results)

    report = {
        "validation_stage": "business_rules",
        "rules_checked": len(results),
        "rules_passed": passed_count,
        "rules_with_warnings": warning_count,
        "rules_failed": failed_count,
        "results": results,
        "customer_geographic_coverage": customer_coverage,
        "seller_geographic_coverage": seller_coverage,
        "category_translation_coverage": category_coverage,
        "training_eligibility": eligibility,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "business_validation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("=" * 65)
    print("SHIPINTEL BUSINESS-RULE VALIDATION")
    print("=" * 65)

    for result in results:
        print(
            f"{result['rule']}: "
            f"{result['status'].upper()} "
            f"({result['violation_rows']:,} violations)"
        )

    print("\nTRAINING ELIGIBILITY")
    print("-" * 65)

    print(f"Total orders: {eligibility['total_orders']:,}")

    print(f"Delivered orders: {eligibility['delivered_orders']:,}")

    print(f"Eligible orders: {eligibility['eligible_orders']:,}")

    print(f"Excluded orders: {eligibility['excluded_orders']:,}")

    print(f"Eligibility: {eligibility['eligibility_percentage']:.2f}%")

    print("\nVALIDATION SUMMARY")
    print("-" * 65)

    print(f"Rules checked: {len(results)}")
    print(f"Rules passed: {passed_count}")
    print(f"Rules with warnings: {warning_count}")
    print(f"Rules failed: {failed_count}")
    print(f"Report saved to: {report_path}")

    return 0 if failed_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
