from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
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
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "model_comparison.csv"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "service_add_on_count",
]


def build_preprocessor(categorical_features):
    return ColumnTransformer(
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

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(categorical_features)),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)

        predicted_label = pipeline.predict(X_test)
        predicted_probability = pipeline.predict_proba(X_test)[:, 1]

        results.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predicted_label),
                "precision": precision_score(y_test, predicted_label),
                "recall": recall_score(y_test, predicted_label),
                "f1": f1_score(y_test, predicted_label),
                "roc_auc": roc_auc_score(y_test, predicted_probability),
                "pr_auc": average_precision_score(y_test, predicted_probability),
            }
        )

    results_dataframe = pd.DataFrame(results).round(4)
    results_dataframe.to_csv(OUTPUT_PATH, index=False)

    print(results_dataframe.to_string(index=False))
    print(f"\nSaved comparison to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()