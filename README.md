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

## Project Status

In active development.

Model performance and deployment results will be
published after implementation and verification.