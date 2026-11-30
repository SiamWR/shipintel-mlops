# ShipIntel — Data Validation Report

## 1. Objective

This phase establishes structural, relational,
numerical, temporal, and business-level data quality
requirements before ETL and machine learning.

## 2. Validation Architecture

The validation system consists of five independent
validation modules and a consolidated orchestration
module.

| Module | Responsibility |
|---|---|
| validation.py | Schema and primary keys |
| relationships.py | Foreign-key validation |
| numeric_validation.py | Numeric constraints |
| timestamp_validation.py | Temporal validation |
| business_validation.py | Business consistency |
| validate_all.py | Orchestration and quality gate |

Validation contracts are maintained in:

    configs/data_schema.yaml

## 3. Validation Results

| Stage | Checks | Passed | Warnings | Failed |
|---|---:|---:|---:|---:|
| Structural | 9 | 9 | 0 | 0 |
| Foreign Keys | 6 | 6 | 0 | 0 |
| Numeric | 13 | 11 | 2 | 0 |
| Timestamp | 12 | 8 | 4 | 0 |
| Business | 12 | 6 | 6 | 0 |
| Total | 52 | 40 | 12 | 0 |

All mandatory validation constraints passed.

Noncritical warnings require documented handling
during ETL and preprocessing.

## 4. Numeric Findings

- Two zero payment installment values.
- Four zero product weights.
- Missing product weight and dimension information.
- Geographic coordinates requiring regional screening.

## 5. Temporal Findings

- 166 purchase-to-carrier chronology violations.
- 1359 approval-to-carrier chronology violations.
- 61 approval-to-delivery chronology violations.
- 23 carrier-to-delivery chronology violations.

Individual violation counts may overlap.

## 6. Business Findings

- Eight delivered orders without delivery timestamps.
- Fourteen delivered orders without approval timestamps.
- Twenty-nine geographically suspicious records.
- 279 unmatched customer geographic records.
- Seven unmatched seller geographic records.
- Thirteen products with unmapped categories.

## 7. Training Eligibility

| Metric | Result |
|---|---:|
| Original orders | 99441 |
| Delivered orders | 96478 |
| Eligible orders | 96394 |
| Excluded orders | 3047 |
| Eligibility percentage | 96.94% |

The eligible population is not yet the final
machine learning dataset.

## 8. Proposed ETL Policies

- Preserve all raw source datasets.
- Deduplicate geographic observations.
- Exclude geographically implausible coordinates
  from lookup construction.
- Normalize ZIP prefixes.
- Construct representative geographic coordinates.
- Preserve missing geographic information.
- Investigate zero product weights.
- Aggregate order items to one record per order.
- Exclude orders without reliable prediction points
  or completed delivery outcomes.
- Prevent post-prediction information from entering
  model features.

## 9. Quality Gate

Execute the complete validation pipeline:

    python -m src.data.validate_all

The pipeline blocks ETL when a mandatory validation
fails, a required report is missing or outdated,
or expected validation evidence is incomplete.

Consolidated report:

    reports/validation_summary.json

## 10. Automated Testing

Execute:

    python -m pytest -W error -v

Code quality:

    python -m ruff check src tests

## 11. Limitations

Geographic screening uses approximate regional
bounds rather than an official geographic boundary.

The initial prediction population is restricted
to eligible completed deliveries. This introduces
selection bias and does not model cancellation
or non-delivery risk.

Validation rules are project-specific engineering
contracts, not confirmed official Olist requirements.

The timestamp and eligibility policies require
further assessment during ETL and model development.

## 12. Conclusion

The original datasets satisfy the implemented
mandatory validation requirements.

The ETL pipeline may proceed subject to appropriate
handling of the documented warnings.