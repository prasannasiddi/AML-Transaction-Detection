
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "AML_Suspicious_Transaction_Dataset.csv"
OUTPUT_PATH = ROOT / "artifacts" / "50k_model_comparison.csv"

df = pd.read_csv(DATA_PATH)

target = "is_suspicious"
drop_columns = ["transaction_id", target]

numeric = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h",
]
categorical = [
    "transaction_type",
    "device_type",
    "is_international",
    "previous_suspicious_activity",
]

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        eval_metric="logloss", random_state=42, n_jobs=-1
    ),
}

results = []

for include_history in [True, False]:
    features = numeric + (
        categorical if include_history
        else [c for c in categorical if c != "previous_suspicious_activity"]
    )

    X = df[features].copy()
    y = df[target]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    num_features = [c for c in numeric if c in features]
    cat_features = [c for c in categorical if c in features]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_features),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_features),
    ])

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model),
        ])

        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_val)[:, 1]

        # Choose threshold on validation data only.
        from sklearn.metrics import precision_recall_curve
        precision, recall, thresholds = precision_recall_curve(
            y_val, probabilities
        )
        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-10)
        )
        threshold = thresholds[f1_values.argmax()]

        test_probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (test_probabilities >= threshold).astype(int)

        results.append({
            "Model": name,
            "Previous_Suspicious_Activity_Included": include_history,
            "Threshold": threshold,
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "PR_AUC": average_precision_score(y_test, test_probabilities),
        })

        print(f"Completed: {name} | History feature: {include_history}")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)

print("\nFINAL MODEL COMPARISON")
print(pd.DataFrame(results).to_string(index=False))
print(f"\nResults saved to: {OUTPUT_PATH}")
