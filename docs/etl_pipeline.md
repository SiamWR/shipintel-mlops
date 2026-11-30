# ShipIntel — ETL Pipeline Documentation

## 1. Overview

ShipIntel is an end-to-end machine learning engineering project
designed to predict the probability of late delivery for
e-commerce orders.

The ETL pipeline transforms raw relational e-commerce datasets
into a validated, reproducible and machine-learning-ready
historical dataset.

The pipeline emphasizes:

- Data quality
- Modular architecture
- Reproducibility
- Automated validation
- Defensive programming
- Artifact integrity
- Automated testing
- Pipeline observability
- Failure recovery

## 2. Business Objective

The intended prediction point is the time of order approval.

ShipIntel aims to estimate whether an order will be delivered
after its estimated delivery calendar date using information
available at the intended prediction point.

The initial historical population is restricted to eligible
completed deliveries.

Canceled, unavailable, incomplete and otherwise ineligible
orders are excluded according to the established business rules.

## 3. Source Dataset

The project uses the Brazilian Olist e-commerce dataset.

The original relational dataset contains nine CSV files.

| Dataset | Responsibility |
|---|---|
| Customers | Customer identifiers and locations |
| Orders | Order status and historical timestamps |
| Order items | Purchased products and commercial values |
| Products | Product categories and physical measurements |
| Sellers | Seller identifiers and locations |
| Geolocation | Geographic coordinates |
| Payments | Historical payment information |
| Reviews | Historical customer reviews |
| Category translation | English product category translations |

Payment and review datasets are included in the raw-data
quality assessment but are not used in the current processed
feature dataset.

## 4. ETL Architecture

```mermaid
flowchart TD
    A[Raw Olist CSV Datasets] --> B[Load Configuration]
    B --> C[Raw Data Validation]
    C --> D{Raw Quality Gate}
    D -->|Failed| X[Terminate Pipeline]
    D -->|Passed| E[Ingestion and Preprocessing]
    E --> F[Relational Integration]
    F --> G[Order-Level Aggregation]
    G --> H[Target Generation]
    H --> I[Processed Dataset Validation]
    I --> J{Processed Quality Gate}
    J -->|Failed| X
    J -->|Passed| K[Parquet Export]
    K --> L[Artifact Integrity Verification]
    L --> M[Execution Report]
    M --> N[Validated Historical Dataset]
```

## 5. Pipeline Stages

| Stage | Responsibility |
|---|---|
| Configuration | Load and validate YAML configuration |
| Raw validation | Execute the raw-data quality gate |
| Data integration | Ingest, preprocess and integrate datasets |
| Order aggregation | Construct order-level candidate features |
| Target generation | Generate historical delivery-delay labels |
| Processed validation | Validate the final historical dataset |
| Dataset export | Serialize and publish the Parquet artifact |
| Artifact verification | Verify the dataset and manifest |

## 6. Source Code Architecture

| Module | Responsibility |
|---|---|
| inspection.py | Raw dataset auditing |
| validation.py | Schema and primary-key validation |
| relationships.py | Foreign-key validation |
| numeric_validation.py | Numerical data validation |
| timestamp_validation.py | Timestamp and chronology validation |
| business_validation.py | Business-rule validation |
| validate_all.py | Consolidated raw-data quality gate |
| ingestion.py | Reusable dataset loading |
| order_preprocessing.py | Historical order eligibility |
| geolocation_preprocessing.py | Geographic data preparation |
| location_preprocessing.py | Customer and seller location preparation |
| product_preprocessing.py | Product data preparation |
| data_integration.py | Relational dataset integration |
| order_aggregation.py | Order-level feature aggregation |
| target_generation.py | Historical target generation |
| processed_validation.py | Processed dataset quality gate |
| dataset_export.py | Validated dataset serialization |
| etl_pipeline.py | Centralized ETL orchestration |

## 7. Data Quality Strategy

The pipeline implements two separate quality gates.

### 7.1 Raw Dataset Quality Gate

The raw-data quality gate validates:

- Required dataset availability
- Dataset schemas
- Primary-key completeness and uniqueness
- Foreign-key relationships
- Numerical ranges
- Timestamp validity
- Chronological consistency
- Business-rule eligibility

The established validation baseline is:

| Metric | Result |
|---|---:|
| Total checks | 52 |
| Passed checks | 40 |
| Checks with warnings | 12 |
| Failed checks | 0 |
| Skipped checks | 0 |
| ETL authorized | Yes |

Warnings are permitted only according to the established
validation policies.

Critical failures prevent downstream ETL execution.

### 7.2 Processed Dataset Quality Gate

The processed dataset quality gate validates:

- Exact output schema
- Data types
- Unique order identifiers
- Population reconciliation
- Order-item reconciliation
- Numerical completeness
- Commercial values
- Missing-value ratios
- Physical measurement consistency
- Geographic distance consistency
- Temporal chronology
- Binary target validity
- Independent target verification
- Candidate feature allowlist

The processed dataset passed all 30 validation checks.

No failed validation checks were reported.

## 8. Data Preprocessing

### 8.1 Order Preparation

Historical orders are filtered according to the configured
business eligibility rules.

Required timestamps are parsed and chronological relationships
are validated.

The historical prediction population excludes orders that
do not satisfy the intended prospective prediction scenario.

### 8.2 Geographic Preparation

Geographic records are screened and aggregated into a
ZIP-prefix-based coordinate lookup.

Customer and seller locations are associated with this lookup.

Approximate shipping distances are calculated using the
Haversine great-circle distance formula.

These distances are geographic estimates rather than actual
road-network or transportation-route distances.

### 8.3 Product Preparation

Product categories are translated where possible.

Missing category information is handled according to the
established preprocessing policy.

Product weight and approximate volume are prepared for
order-level aggregation.

### 8.4 Relational Integration

Strict join-cardinality checks are applied during integration.

Primary and foreign-key consistency is verified to prevent
unintended record duplication or loss.

The integration stage produced:

| Metric | Records |
|---|---:|
| Original order items | 112,650 |
| Eligible integrated items | 110,104 |
| Excluded items | 2,546 |
| Eligible historical orders | 96,394 |

## 9. Order-Level Aggregation

The integrated dataset is transformed from item-level
granularity to order-level granularity.

The aggregation stage constructs:

- Order complexity features
- Commercial features
- Product category features
- Physical measurement features
- Geographic distance features
- Measurement completeness features

Each order is represented by exactly one record.

### 9.1 Aggregation Policies

Commercial totals require complete contributing values.

Total product weight and volume remain missing when any
contributing item measurement is missing.

Distance statistics are calculated using available
measurements.

Completely unavailable distance information remains missing.

Dominant product category ties are resolved alphabetically
to ensure deterministic results.

Missing-value ratios preserve information about incomplete
measurements.

Numerical imputation is deferred to the model-training
preprocessing workflow.

## 10. Target Generation

The target variable is:

`is_delayed`

Target values:

- 0: Delivered on or before the estimated delivery date.
- 1: Delivered after the estimated delivery date.

Both timestamps are normalized to calendar dates before
comparison.

This prevents orders delivered during the estimated delivery
day from being incorrectly classified as delayed.

The actual delivery timestamp is retained separately as
`label_available_at`.

This column represents conservative historical label
availability and must not be used as a model input.

## 11. Processed Dataset Baseline

| Metric | Value |
|---|---:|
| Historical orders | 96,394 |
| Dataset columns | 21 |
| Candidate machine learning features | 15 |
| Reconciled order items | 110,104 |
| On-time deliveries | 89,862 |
| Delayed deliveries | 6,532 |
| Duplicate order identifiers | 0 |
| Missing target labels | 0 |
| Missing total product weights | 22 |
| Missing total product volumes | 16 |
| Completely missing shipping distances | 477 |

The target distribution is approximately:

- On-time deliveries: 93.22%
- Delayed deliveries: 6.78%

The dataset exhibits substantial class imbalance.

Accuracy alone is therefore insufficient for evaluating
future machine learning models.

## 12. Dataset Serialization

The validated historical dataset is exported using:

- Apache Parquet
- PyArrow
- Snappy compression
- Explicit index exclusion
- Temporary staging directories
- Exact round-trip verification
- SHA-256 integrity verification

The processed dataset is stored at:

`data/processed/shipintel_orders.parquet`

The dataset manifest is stored at:

`reports/dataset_manifest.json`

The generated dataset binary is excluded from Git.

## 13. Dataset Manifest

The manifest records:

- Dataset name
- Manifest version
- Generation timestamp
- File format and compression
- Row and column counts
- Column names and data types
- Primary key
- Candidate feature columns
- Target column
- Historical class distribution
- Validation status
- File size
- SHA-256 checksum
- Relevant library versions

The manifest supports artifact integrity checks and
reproducible downstream processing.

## 14. Pipeline Orchestration

The complete ETL pipeline can be executed with:

```powershell
python -m src.data.etl_pipeline
```

The orchestrator provides:

- Centralized execution
- Stage-level logging
- Unique execution identifiers
- Stage-level execution timings
- Raw validation report freshness checks
- Quality-gate enforcement
- Fail-fast execution
- Failure reporting
- Artifact verification

The consolidated execution report is written to:

`reports/etl_pipeline_report.json`

A successful execution returns exit code 0.

An unsuccessful execution returns a nonzero exit code.

## 15. Failure Handling

A failed stage prevents all dependent stages from executing.

Failed and skipped stages are recorded separately.

A failed raw-data validation prevents data integration
and dataset export.

Existing valid artifacts are preserved when a new execution
fails before artifact publication.

Consumers must verify the latest execution status before
using previously published artifacts.

## 16. Performance Baseline

The initial verified ETL execution produced the following
performance measurements.

| Pipeline stage | Duration (seconds) |
|---|---:|
| Configuration | 0.034 |
| Raw validation | 92.771 |
| Data integration | 25.476 |
| Order aggregation | 0.999 |
| Target generation | 1.707 |
| Processed validation | 1.300 |
| Dataset export | 2.186 |
| Artifact verification | 0.060 |
| Total execution | 124.567 |

Raw validation accounted for approximately 74.5% of
the measured execution time.

These results establish an initial local performance
baseline rather than a production service-level agreement.

Execution times depend on hardware, storage, operating
system and runtime conditions.

## 17. Automated Testing

The ETL implementation includes:

- Unit tests
- Integration tests
- Regression tests
- Quality-gate tests
- Serialization tests
- Fault injection tests
- Artifact integrity tests
- End-to-end tests
- Recovery tests
- Performance measurements

The current test suite contains 202 automated tests,
including six opt-in real-data end-to-end tests.

### 17.1 Ordinary Development Testing

```powershell
python -m pytest -W error -v
```

Expected result with end-to-end testing disabled:

196 passed, 6 skipped.

### 17.2 Full End-to-End Testing

```powershell
$env:SHIPINTEL_RUN_E2E = "1"
python -m pytest -W error -v -s
Remove-Item Env:SHIPINTEL_RUN_E2E -ErrorAction SilentlyContinue
```

The end-to-end testing workflow verifies:

1. Successful execution with the original datasets.
2. Failure when a required source dataset is unavailable.
3. Preservation of previously published artifacts.
4. Successful recovery after restoring the required dataset.
5. Exact logical dataset reproducibility.
6. Artifact integrity and execution performance.

All destructive testing operations are performed inside
isolated temporary project workspaces.

### 17.3 Verified Test Result

The complete release-quality test suite successfully
executed all 202 automated tests.

Recorded total test execution time: 142.09 seconds.

## 18. Code Quality

Code quality is checked using Ruff.

```powershell
python -m ruff check src tests
python -m ruff format --check src tests
```

Python warnings are treated as errors during the main
automated testing workflow.

## 19. Engineering Limitations

The current ETL pipeline has the following limitations:

- It assumes a single pipeline writer.
- Source files are assumed not to change during execution.
- Dataset and manifest publication are individually atomic,
  but they do not form one atomic multi-file transaction.
- Historical data does not represent every possible order
  outcome.
- Geographic distances are approximate.
- Product volume is an approximate physical measurement.
- Candidate feature availability at prediction time requires
  further assessment.
- Distributed processing has not been implemented.
- Data versioning and automated scheduling remain future work.

## 20. Next Development Phase

The next phase is exploratory data analysis.

The validated historical dataset will be investigated to
understand:

- Delivery delay patterns
- Feature distributions
- Class imbalance
- Missing-value behavior
- Geographic relationships
- Commercial relationships
- Temporal trends
- Potential feature leakage
- Statistical relationships with the prediction target