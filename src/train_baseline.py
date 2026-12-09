from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "mart_churn_model_input.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "logistic_regression_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "outputs" / "baseline_metrics.json"

TARGET_COLUMN = "is_churned"
ID_COLUMN = "customer_id"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "service_add_on_count",
]


def main():
    dataframe = pd.read_csv(DATA_PATH)

    X = dataframe.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = dataframe[TARGET_COLUMN].astype(int)

    categorical_features = [
        column for column in X.columns
        if column not in NUMERIC_FEATURES
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    predicted_label = pipeline.predict(X_test)
    predicted_probability = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, predicted_label)), 4),
        "precision": round(float(precision_score(y_test, predicted_label)), 4),
        "recall": round(float(recall_score(y_test, predicted_label)), 4),
        "f1": round(float(f1_score(y_test, predicted_label)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, predicted_probability)), 4),
        "pr_auc": round(float(average_precision_score(y_test, predicted_probability)), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("Baseline Logistic Regression results")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print(f"\nSaved pipeline to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()