# ShipIntel — Data Audit Report

## 1. Objective

The objective of this audit is to investigate the
structure and quality of the original Olist datasets
before implementing data validation, ETL pipelines,
and machine learning models.

## 2. Dataset Source

Brazilian E-Commerce Public Dataset by Olist.

Source:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## 3. Audit Methodology

The automated inspection module examines:

- File availability and size
- Dataset dimensions
- Column names
- Inferred data types
- Missing-value counts
- Missing-value percentages
- Exact duplicate rows

## 4. Dataset Overview

| Dataset | Rows | Columns | Duplicate Rows |
|---|---:|---:|---:|
| Customers | 99441 | 5 | 0 |
| Geolocation | 1000163 | 5 | 261831 |
| Orders | 99441 | 8 | 0 |
| Order Items | 112650 | 7 | 0 |
| Order Payments | 103886 | 5 | 0 |
| Order Reviews | 99224 | 7 | 0 |
| Products | 32951 | 9 | 0 |
| Sellers | 3095 | 4 | 0 |
| Category Translation | 71 | 2 | 0 |

## 5. Key Findings

### Geolocation

The dataset contains 261831 exact duplicate rows,
representing approximately 26.18% of all records.

Geographic records require further validation and
aggregation before relational joins.

### Orders

- 160 missing order approval timestamps.
- 1783 missing carrier delivery timestamps.
- 2965 missing customer delivery timestamps.
- No missing estimated delivery timestamps.

Timestamp columns require datetime conversion.

### Products

- 610 missing product categories.
- 610 missing product name length values.
- 610 missing product description length values.
- 610 missing product photo quantities.
- 2 missing values in each physical dimension
  and weight column.

### Reviews

Review comment titles and messages have substantial
missing information.

Review information will be excluded from the initial
prediction features to prevent temporal data leakage.

## 6. Proposed Data Engineering Decisions

- Preserve all original raw datasets.
- Investigate duplicate geolocation records.
- Construct a validated geographic lookup.
- Validate primary and foreign keys.
- Convert relevant timestamps to datetime.
- Investigate records without valid target labels.
- Represent missing product categories as unknown.
- Fit numerical imputation using training data only.
- Aggregate order items to the order level.
- Exclude post-prediction information from features.
- Use chronological dataset splitting.

## 7. Reproduction

Execute the audit from the project root:

    python -m src.data.inspection

Generated report:

    reports/data_audit.json

## 8. Testing

Execute automated tests:

    python -m pytest -v

Execute code quality checks:

    python -m ruff check src tests

### Audit Results

- [Data Audit Documentation](docs/data_audit.md)
- [Machine-Readable Audit Report](reports/data_audit.json)


## 9. Limitations

This audit identifies structural characteristics,
missing values, inferred data types, and exact
duplicate rows.

It does not establish primary-key uniqueness,
referential integrity, valid numeric ranges,
timestamp consistency, or business-rule compliance.

These checks will be implemented in the next
development phase.


## 10. Conclusion

All nine original datasets were successfully audited.

The datasets are suitable for further validation and
processing, subject to resolving the identified
data quality issues.

No raw data has been modified during this phase.