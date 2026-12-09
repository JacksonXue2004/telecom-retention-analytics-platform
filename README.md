# Telecom Retention Analytics Platform

An end-to-end analytics engineering and churn-risk scoring project built with Snowflake, dbt, Python, and scikit-learn.

## Architecture

```text
Raw CSV
  ↓
Snowflake RAW.TELCO_CUSTOMER_CHURN
  ↓
dbt staging: STG_TELCO_CUSTOMERS
  ↓
dbt intermediate: INT_CUSTOMER_CHURN_FEATURES
  ↓
dbt mart: MART_CHURN_MODEL_INPUT
  ↓
Python calibrated Logistic Regression Pipeline
  ↓
HOLDOUT_CHURN_RISK_SCORES
  ↓
Retention action summary views
```

![dbt lineage](docs/images/dbt_lineage.png)

Source data: IBM Telco Customer Churn sample dataset.

## Tools

- Snowflake: cloud data warehouse and scored-output storage
- dbt Projects on Snowflake: transformations, lineage, and 19 data-quality tests
- Python, pandas, and scikit-learn: extraction, modeling, calibration, and scoring
- Git and GitHub: version control and portfolio delivery

## Repository structure

```text
.
├── data/
│   ├── raw/                  # Local source data; excluded from Git
│   └── processed/            # Generated model input; excluded from Git
├── docs/                     # Project charter, architecture and lineage visuals
├── src/
│   ├── extract_model_input.py
│   ├── train_baseline.py
│   ├── compare_models.py
│   └── generate_risk_scores.py
├── outputs/                  # Generated models, scores, and metrics; excluded from Git
├── .env.example
├── .gitignore
└── README.md
```

## How to run locally

### 1. Create a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install snowflake-connector-python pandas scikit-learn python-dotenv joblib
```

### 3. Configure Snowflake credentials

Create a local `.env` file. Do not commit it.

```text
SNOWFLAKE_ACCOUNT=your_organization-your_account
SNOWFLAKE_USER=your_username
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_ROLE=ACCOUNTADMIN
SNOWFLAKE_WAREHOUSE=TELECOM_WH
SNOWFLAKE_DATABASE=TELECOM_ANALYTICS
SNOWFLAKE_SCHEMA=ANALYTICS
```

### 4. Run dbt models and tests

In Snowflake Workspaces, open `telecom_retention_dbt` and run:

```text
dbt run
dbt test
```

Expected test result:

```text
PASS=19 WARN=0 ERROR=0 SKIP=0 TOTAL=19
```

### 5. Run the Python workflow

```powershell
python src\extract_model_input.py
python src\train_baseline.py
python src\compare_models.py
python src\generate_risk_scores.py
```
