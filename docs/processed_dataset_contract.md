# ShipIntel — Processed Dataset Contract

## 1. Dataset Overview

| Attribute | Value |
|---|---|
| Dataset name | shipintel_orders |
| Dataset granularity | One row per eligible historical order |
| Storage format | Apache Parquet |
| Compression | Snappy |
| Primary key | order_id |
| Historical rows | 96,394 |
| Total columns | 21 |
| Candidate features | 15 |
| Target column | is_delayed |
| Prediction timestamp | order_approved_at |
| Label availability timestamp | label_available_at |

## 2. Dataset Location

Processed dataset:

`data/processed/shipintel_orders.parquet`

Dataset manifest:

`reports/dataset_manifest.json`

Processed validation report:

`reports/processed_dataset_validation.json`

## 3. Column Classification

The processed dataset contains:

| Column classification | Count |
|---|---:|
| Primary identifier | 1 |
| Candidate machine learning features | 15 |
| Temporal metadata | 4 |
| Target variable | 1 |
| Total | 21 |

## 4. Complete Column Contract

| Column | Observed data type | Role | Nullable | Description |
|---|---|---|---|---|
| order_id | string | Identifier | No | Unique historical order identifier |
| total_items | Int64 | Candidate feature | No | Number of order-item records |
| unique_products | int64 | Candidate feature | No | Number of distinct products |
| unique_sellers | int64 | Candidate feature | No | Number of distinct sellers |
| unique_product_categories | int64 | Candidate feature | No | Number of distinct product categories |
| dominant_product_category | string | Candidate feature | No | Most frequent product category |
| total_order_price | float64 | Candidate feature | No | Sum of order-item prices |
| total_freight_value | float64 | Candidate feature | No | Sum of freight charges |
| total_product_weight_g | float64 | Candidate feature | Yes | Complete combined product weight in grams |
| total_product_volume_cm3 | float64 | Candidate feature | Yes | Combined approximate product volume |
| min_shipping_distance_km | float64 | Candidate feature | Yes | Minimum known seller-to-customer distance |
| mean_shipping_distance_km | float64 | Candidate feature | Yes | Mean known item-level shipping distance |
| max_shipping_distance_km | float64 | Candidate feature | Yes | Maximum known seller-to-customer distance |
| distance_missing_ratio | Float64 | Candidate feature | No | Proportion of items with missing distances |
| weight_missing_ratio | Float64 | Candidate feature | No | Proportion of items with missing weights |
| volume_missing_ratio | Float64 | Candidate feature | No | Proportion of items with missing volumes |
| order_purchase_timestamp | datetime64[us] | Temporal metadata | No | Historical order purchase timestamp |
| order_approved_at | datetime64[us] | Temporal metadata | No | Intended prediction timestamp |
| order_estimated_delivery_date | datetime64[us] | Temporal metadata | No | Estimated delivery deadline |
| label_available_at | datetime64[us] | Outcome metadata | No | Historical actual delivery timestamp |
| is_delayed | int8 | Target | No | Binary delivery-delay classification |

The data types represent the verified export environment.

Nullable Pandas extension types do not imply that missing
values are permitted by the business-level data contract.

## 5. Primary-Key Contract

The primary key is:

`order_id`

Requirements:

- Must not contain missing values.
- Must not contain blank identifiers.
- Must be unique.
- Must represent exactly one historical order per row.

## 6. Numerical Feature Constraints

### 6.1 Order Complexity

The total number of order items must be at least one.

For every order:

- unique_products >= 1
- unique_sellers >= 1
- unique_product_categories >= 1

Distinct counts must not exceed total_items.

### 6.2 Commercial Features

- total_order_price >= 0
- total_freight_value >= 0

Commercial values represent the original Olist dataset's
Brazilian real monetary values.

Commercial totals must be complete and finite.

### 6.3 Physical Measurements

When available:

- total_product_weight_g > 0
- total_product_volume_cm3 > 0

Incomplete physical totals must remain missing.

Missing measurements must not be silently converted to zero.

### 6.4 Geographic Distance Features

When available:

- min_shipping_distance_km >= 0
- mean_shipping_distance_km >= 0
- max_shipping_distance_km >= 0

Distance statistics must satisfy:

minimum <= mean <= maximum

Distances represent approximate great-circle measurements
rather than actual transportation-route distances.

### 6.5 Missing-Value Ratios

Every missing-value ratio must be within the inclusive
interval [0, 1].

The ratio must represent a valid number of missing
measurements relative to total_items.

## 7. Missing-Value Policies

| Condition | Required representation |
|---|---|
| All item weights available | Complete total weight |
| Any item weight missing | Total weight missing |
| All item volumes available | Complete total volume |
| Any item volume missing | Total volume missing |
| Some distances available | Statistics from available distances |
| All distances missing | All distance statistics missing |

Numerical imputation must be performed during the
model-training preprocessing workflow.

Imputation parameters must be learned exclusively from
the training data.

## 8. Temporal Constraints

Historical timestamps must satisfy:

order_purchase_timestamp <= order_approved_at

order_approved_at < label_available_at

The approval calendar date must not be later than the
estimated delivery calendar date.

Timestamp comparisons assume a consistent source-local
time convention.

## 9. Target Definition

The target column is:

`is_delayed`

The target is generated by comparing the actual delivery
calendar date with the estimated delivery calendar date.

```python
is_delayed = (
    label_available_at.dt.normalize()
    > order_estimated_delivery_date.dt.normalize()
).astype("int8")
```

| Target value | Meaning |
|---:|---|
| 0 | Delivered on or before the estimated calendar date |
| 1 | Delivered after the estimated calendar date |

The target must not contain missing values.

The historical training dataset must contain both classes.

## 10. Candidate Feature Allowlist

The current candidate feature columns are:

```python
CANDIDATE_FEATURE_COLUMNS = (
    "total_items",
    "unique_products",
    "unique_sellers",
    "unique_product_categories",
    "dominant_product_category",
    "total_order_price",
    "total_freight_value",
    "total_product_weight_g",
    "total_product_volume_cm3",
    "min_shipping_distance_km",
    "mean_shipping_distance_km",
    "max_shipping_distance_km",
    "distance_missing_ratio",
    "weight_missing_ratio",
    "volume_missing_ratio",
)
```

These columns are candidates rather than a finalized
model-input specification.

Their historical and operational availability at the
prediction timestamp must be evaluated during feature
engineering.

## 11. Leakage Prevention

The following columns are excluded from the initial
model-input allowlist:

- order_id
- order_purchase_timestamp
- order_approved_at
- order_estimated_delivery_date
- label_available_at
- is_delayed

Permissible temporal features may later be derived from
purchase, approval and estimated delivery timestamps.

The label availability timestamp and actual delivery
outcome must never become prediction inputs.

Historical reviews and post-delivery information must
not be used as approval-time prediction features.

The final training pipeline must explicitly separate:

- Model features
- Target labels
- Temporal splitting metadata
- Historical label availability information

## 12. Historical Population

| Metric | Value |
|---|---:|
| Eligible historical orders | 96,394 |
| Reconciled order items | 110,104 |
| On-time deliveries | 89,862 |
| Delayed deliveries | 6,532 |
| Duplicate order identifiers | 0 |
| Missing targets | 0 |

These values define the regression baseline for the current
source dataset and business-rule configuration.

An intentional source-data or eligibility-policy change
requires reviewing the associated regression tests.

## 13. Missing Measurement Baseline

| Measurement | Missing orders |
|---|---:|
| Total product weight | 22 |
| Total product volume | 16 |
| Minimum shipping distance | 477 |
| Mean shipping distance | 477 |
| Maximum shipping distance | 477 |

## 14. Dataset Quality Requirements

Before being published, the dataset must satisfy all
processed quality-gate requirements.

The current implementation executes 30 validation checks.

Publication requires:

- Validation status: passed
- Failed validation checks: zero
- Successful Parquet round-trip verification
- Valid SHA-256 integrity metadata

## 15. Reproducibility

The processed dataset can be regenerated by executing:

```powershell
python -m src.data.etl_pipeline
```

Successful runs against unchanged source data and compatible
software environments must produce logically consistent
historical datasets.

Binary checksums may differ across serialization environments
even when logical dataset contents remain identical.

## 16. Downstream Usage

The dataset is intended for:

- Exploratory data analysis
- Feature engineering
- Chronological dataset preparation
- Supervised machine learning
- Model evaluation
- Experiment tracking

The processed historical dataset must not be passed directly
into a model without the appropriate feature selection,
temporal splitting and training-only preprocessing.