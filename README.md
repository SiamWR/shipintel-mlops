# ShipIntel

### Predictive Logistics Intelligence & MLOps Platform

## Overview

ShipIntel is an end-to-end machine learning engineering
platform designed to predict shipment delivery delays
using historical e-commerce data.

The project focuses on developing reproducible, reliable,
and scalable machine learning workflows, from raw data
processing to model deployment and monitoring.

## Business Problem

Logistics organizations need to identify shipments
that are likely to experience delivery delays.

ShipIntel aims to predict the probability of late
delivery at the time of order approval, enabling
operations teams to make proactive decisions.

## Project Objectives

- Build automated data engineering and ETL pipelines.
- Perform exploratory data analysis.
- Develop leakage-aware feature engineering pipelines.
- Train and evaluate multiple machine learning models.
- Implement deep learning using TensorFlow.
- Track experiments and manage model versions.
- Deploy models through REST APIs.
- Implement automated testing and CI/CD.
- Monitor data drift and model performance.
- Demonstrate cloud deployment using Azure ML.

## Planned Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Data Engineering | Pandas, SQL, PostgreSQL |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Backend | FastAPI |
| Testing | Pytest |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Monitoring | Evidently |
| Orchestration | Prefect |
| Cloud | Azure Machine Learning |
| Dashboard | Streamlit |

## Dataset

Brazilian E-Commerce Public Dataset by Olist.

Source:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Raw datasets are not distributed with this repository.

## Project Structure

    shipintel-mlops/
    ├── configs/
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── notebooks/
    ├── src/
    ├── tests/
    ├── reports/
    ├── docs/
    ├── requirements.in
    ├── requirements.txt
    └── README.md

## Development Roadmap

- [x] Project planning
- [x] Development environment setup
- [x] Project directory structure
- [ ] Data acquisition
- [ ] Data auditing and validation
- [ ] ETL pipeline
- [ ] Exploratory data analysis
- [ ] Feature engineering
- [ ] Machine learning development
- [ ] Deep learning development
- [ ] Experiment tracking
- [ ] Model deployment
- [ ] Automated testing and CI/CD
- [ ] Model monitoring
- [ ] Cloud deployment
- [ ] Final release

## Data Validation

ShipIntel implements a configuration-driven data
validation system covering:

- Schema validation
- Primary-key validation
- Foreign-key validation
- Numeric constraints
- Timestamp consistency
- Business-rule validation
- Training eligibility
- Automated data quality gates

Run the complete validation pipeline:

    python -m src.data.validate_all

Run automated tests:

    python -m pytest -W error -v

### Validation Results

- [Data Validation Documentation](docs/data_validation.md)
- [Consolidated Validation Report](reports/validation_summary.json)
- [Structural Validation](reports/data_validation.json)
- [Relationship Validation](reports/relationship_validation.json)
- [Numeric Validation](reports/numeric_validation.json)
- [Timestamp Validation](reports/timestamp_validation.json)
- [Business Validation](reports/business_validation.json)

## ETL Pipeline

ShipIntel includes a modular and automated ETL pipeline that
transforms nine relational Olist datasets into a validated
historical dataset for delivery-delay prediction.

### Architecture

```mermaid
flowchart TD
    A[Raw Olist Datasets] --> B[Raw Data Quality Gate]
    B --> C[Data Preprocessing]
    C --> D[Relational Integration]
    D --> E[Order-Level Aggregation]
    E --> F[Target Generation]
    F --> G[Processed Data Quality Gate]
    G --> H[Parquet Export]
    H --> I[SHA-256 Verification]
    I --> J[Historical ML Dataset]
```

### Engineering Capabilities

- Configurable raw-data validation
- Automated quality gates
- Relational dataset integration
- Order-level feature aggregation
- Historical target generation
- Measurement completeness handling
- Candidate feature allowlisting
- Validated Parquet serialization
- SHA-256 artifact integrity verification
- Centralized ETL orchestration
- Stage-level logging and timing
- Automated failure handling and recovery testing

### Processed Dataset

| Metric | Value |
|---|---:|
| Source datasets | 9 |
| Historical orders | 96,394 |
| Reconciled order items | 110,104 |
| Dataset columns | 21 |
| Candidate ML features | 15 |
| On-time orders | 89,862 |
| Delayed orders | 6,532 |
| Raw validation checks | 52 |
| Processed validation checks | 30 |
| ETL pipeline stages | 8 |
| Automated tests | 202 |

### Execute the ETL Pipeline

After configuring the development environment and obtaining
the required source datasets, execute:

```powershell
python -m src.data.etl_pipeline
```

Generated artifacts:

```text
data/processed/shipintel_orders.parquet
reports/dataset_manifest.json
reports/etl_pipeline_report.json
```

### Automated Testing

Run the ordinary development test suite:

```powershell
python -m pytest -W error -v
```

Enable real-data end-to-end testing:

```powershell
$env:SHIPINTEL_RUN_E2E = "1"
python -m pytest -W error -v -s
Remove-Item Env:SHIPINTEL_RUN_E2E -ErrorAction SilentlyContinue
```

Latest verified release-quality test result:

```text
202 passed in 142.09s
```

### Code Quality

```powershell
python -m ruff check src tests
python -m ruff format --check src tests
```

### Technical Documentation

- [Data Audit](docs/data_audit.md)
- [Data Validation](docs/data_validation.md)
- [ETL Pipeline Architecture](docs/etl_pipeline.md)
- [Processed Dataset Contract](docs/processed_dataset_contract.md)

### Development Status

Completed milestones:

- Project architecture and initialization
- Dataset acquisition
- Automated data auditing
- Configurable raw-data validation
- Professional ETL pipeline
- Validated historical dataset export
- End-to-end ETL testing

Upcoming development:

- Exploratory data analysis
- Feature engineering
- Chronological dataset preparation
- Machine learning model development
- Experiment tracking
- Model deployment
- Model monitoring
- CI/CD automation


## Project Status

In active development.

Model performance and deployment results will be
published after implementation and verification.