from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "mart_churn_model_input.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "calibrated_logistic_risk_model.joblib"
SCORES_PATH = PROJECT_ROOT / "outputs" / "holdout_customer_risk_scores.csv"
METRICS_PATH = PROJECT_ROOT / "outputs" / "risk_scoring_metrics.json"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "service_add_on_count",
]


def assign_risk_tier(probability):
    if probability >= 0.65:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


def recommend_action(row):
    if row["risk_tier"] == "High" and row["is_month_to_month_contract"]:
        return "Prioritize contract-conversion retention offer"
    if row["risk_tier"] == "High" and not row["is_auto_pay"]:
        return "Offer autopay enrollment and proactive outreach"
    if row["risk_tier"] == "High":
        return "Prioritize proactive retention outreach"
    if row["risk_tier"] == "Medium":
        return "Monitor and test targeted service offer"
    return "No immediate intervention"


def main():
    dataframe = pd.read_csv(DATA_PATH)

    X = dataframe.drop(columns=["customer_id", "is_churned"])
    y = dataframe["is_churned"].astype(int)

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

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    base_pipeline = Pipeline(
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

    calibrated_model = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)

    churn_probability = calibrated_model.predict_proba(X_test)[:, 1]

    scores = dataframe.loc[X_test.index].copy()
    scores["churn_probability"] = churn_probability
    scores["risk_tier"] = scores["churn_probability"].apply(assign_risk_tier)
    scores["monthly_revenue_at_risk"] = (
        scores["churn_probability"] * scores["monthly_charges"]
    )
    scores["recommended_action"] = scores.apply(recommend_action, axis=1)

    output_columns = [
        "customer_id",
        "is_churned",
        "churn_probability",
        "risk_tier",
        "monthly_charges",
        "monthly_revenue_at_risk",
        "contract_type",
        "is_auto_pay",
        "tenure_months",
        "recommended_action",
    ]

    scores = scores[output_columns].sort_values(
        "churn_probability",
        ascending=False,
    )

    metrics = {
        "holdout_rows": int(len(scores)),
        "roc_auc": round(float(roc_auc_score(y_test, churn_probability)), 4),
        "pr_auc": round(float(average_precision_score(y_test, churn_probability)), 4),
        "brier_score": round(float(brier_score_loss(y_test, churn_probability)), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, MODEL_PATH)
    scores.to_csv(SCORES_PATH, index=False)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("Calibrated risk-scoring metrics")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print("\nRisk tiers")
    print(scores["risk_tier"].value_counts().to_string())

    print("\nTop 10 customers by predicted churn probability")
    print(scores.head(10).to_string(index=False))

    print(f"\nSaved risk scores to: {SCORES_PATH}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()