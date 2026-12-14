
from pathlib import Path
import pandas as pd
import numpy as np 

# HI-Small dataset location
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "HI-Small_Trans.csv"
# Load dataset
print("Loading HI-Small dataset...")
df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Shape:", df.shape)

# Inspect columns and data types
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Target distribution
target = "Is Laundering"

print("\nTarget distribution:")
print(df[target].value_counts())

print("\nTarget percentage:")
print(
    (df[target].value_counts(normalize=True) * 100).round(4)
)

print("\nInitial data inspection completed.")



# --------------------------------------------------
# DATE-WISE TRANSACTION DISTRIBUTION
# --------------------------------------------------

print("\nAnalysing transaction dates...")

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# --------------------------------------------------
# SENDER IDENTITY FOR BEHAVIOURAL FEATURES
# --------------------------------------------------

print("\nPreparing sender account identities...")

df["Sender_ID"] = (
    df["From Bank"].astype(str)
    + "_"
    + df["Account"]
)

print("Unique sender accounts:", df["Sender_ID"].nunique())
print("Sender identity feature created.")


# --------------------------------------------------
# TIME SINCE PREVIOUS SENDER TRANSACTION
# --------------------------------------------------

print("\nCalculating previous transaction gaps...")

sender_history = df[["Sender_ID", "Timestamp"]].copy()

sender_history["Original_Row"] = np.arange(
    len(df), dtype=np.int32
)

sender_history = sender_history.sort_values(
    ["Sender_ID", "Timestamp"],
    kind="mergesort"
)

sender_history["Previous_Gap_Minutes"] = (
    sender_history.groupby(
        "Sender_ID", sort=False
    )["Timestamp"]
    .diff()
    .dt.total_seconds()
    .div(60)
)

previous_gaps = np.full(
    len(df), np.nan, dtype=np.float32
)

previous_gaps[
    sender_history["Original_Row"].to_numpy()
] = sender_history[
    "Previous_Gap_Minutes"
].to_numpy(dtype=np.float32)

df["Previous_Transaction_Gap_Minutes"] = previous_gaps

df["Has_Previous_Sender_Transaction"] = (
    df["Previous_Transaction_Gap_Minutes"].notna()
).astype("int8")

df["Previous_Transaction_Gap_Minutes"] = (
    df["Previous_Transaction_Gap_Minutes"].fillna(-1)
)

print("Previous transaction gap created.")
print(
    "Transactions without previous sender history:",
    (df["Previous_Transaction_Gap_Minutes"] == -1).sum()
)
print(
    "Median previous transaction gap (minutes):",
    df.loc[
        df["Previous_Transaction_Gap_Minutes"] >= 0,
        "Previous_Transaction_Gap_Minutes"
    ].median()
)

del sender_history, previous_gaps

print("Temporary history data released.")


df["Transaction_Date"] = df["Timestamp"].dt.date

daily_summary = (
    df.groupby("Transaction_Date")["Is Laundering"]
    .agg(
        Total_Transactions="count",
        Laundering_Transactions="sum"
    )
)

daily_summary["Laundering_Percentage"] = (
    daily_summary["Laundering_Transactions"]
    / daily_summary["Total_Transactions"] * 100
)

print("\nDaily transaction summary:")
print(daily_summary.to_string())

print("\nDate-wise analysis completed.")


# --------------------------------------------------
# --------------------------------------------------
# PREVIOUS 24-HOUR SENDER TRANSACTION COUNT
# --------------------------------------------------

print("\nCalculating previous 24-hour sender activity...")

# Keep only the columns needed for this calculation
sender_activity = df[["Sender_ID", "Timestamp"]].copy()

# Preserve original row positions so results can be mapped back
sender_activity["Original_Row"] = np.arange(
    len(df), dtype=np.int32
)

# Sort by sender and transaction time
sender_activity = sender_activity.sort_values(
    ["Sender_ID", "Timestamp"],
    kind="mergesort"
)

# Count each sender's transactions in the previous 24 hours.
# closed="left" excludes the current transaction.
sender_activity["Previous_24H_Count"] = (
    sender_activity.groupby(
        "Sender_ID", sort=False
    )["Timestamp"]
    .transform(
        lambda timestamps: pd.Series(
            np.ones(len(timestamps), dtype=np.int8),
            index=pd.DatetimeIndex(timestamps)
        )
        .rolling(
            "24h",
            closed="left"
        )
        .sum()
        .to_numpy()
    )
)

# Restore the original dataframe row order
activity_counts = np.zeros(
    len(df), dtype=np.float32
)

activity_counts[
    sender_activity["Original_Row"].to_numpy()
] = sender_activity[
    "Previous_24H_Count"
].to_numpy(dtype=np.float32)

# Add the feature to the main dataframe
df["Sender_Transactions_Previous_24H"] = activity_counts

df["Sender_Transactions_Previous_24H"] = (
    df["Sender_Transactions_Previous_24H"].fillna(0)
)

# --------------------------------------------------
# CHECK SENDER ACTIVITY FEATURE
# --------------------------------------------------

print("\nChecking sender activity feature:")

print(
    "Zero values:",
    (df["Sender_Transactions_Previous_24H"] == 0).sum()
)

print(
    "Minimum:",
    df["Sender_Transactions_Previous_24H"].min()
)

print(
    "Maximum:",
    df["Sender_Transactions_Previous_24H"].max()
)

print("\nFirst 10 sender activity values:")

print(
    df[
        ["Sender_ID", "Timestamp", "Sender_Transactions_Previous_24H"]
    ].head(10).to_string(index=False)
)

print("\nPrevious 24-hour sender count created.")

print(
    "Average previous 24-hour transactions:",
    round(
        df["Sender_Transactions_Previous_24H"].mean(), 3
    )
)

print(
    "Maximum previous 24-hour transactions:",
    int(
        df["Sender_Transactions_Previous_24H"].max()
    )
)

print("\nPrevious 24-hour activity distribution:")

print(
    df["Sender_Transactions_Previous_24H"].describe(
        percentiles=[0.50, 0.90, 0.95, 0.99, 0.999]
    )
)

print("\nTransactions with zero previous activity:")

print(
    (df["Sender_Transactions_Previous_24H"] == 0).sum()
)

print("\nTransactions with more than 100 previous transactions:")

print(
    (df["Sender_Transactions_Previous_24H"] > 100).sum()
)

# --------------------------------------------------
# TOP SENDERS BY PREVIOUS 24-HOUR ACTIVITY
# --------------------------------------------------

print("\nTop 10 sender accounts by maximum previous 24-hour activity:")

print(
    sender_activity.groupby("Sender_ID")["Previous_24H_Count"]
    .max()
    .nlargest(10)
)

# --------------------------------------------------
# TOP SENDERS BY TOTAL TRANSACTION COUNT
# --------------------------------------------------

print("\nTop 10 sender accounts by total transaction count:")

print(
    df["Sender_ID"]
    .value_counts()
    .head(10)
)

# --------------------------------------------------
# TRANSACTION DATE RANGE FOR TOP SENDER ACCOUNTS
# --------------------------------------------------

print("\nTransaction date range for top sender accounts:")

top_senders = [
    "70_100428660",
    "70_1004286A8",
    "70_100428978"
]

print(
    df[df["Sender_ID"].isin(top_senders)]
    .groupby("Sender_ID")["Timestamp"]
    .agg(["min", "max", "count"])
)

print("\nDaily transaction counts for top sender accounts:")

print(
    df[df["Sender_ID"].isin(top_senders)]
    .groupby(["Sender_ID", "Transaction_Date"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

# Release temporary sender activity data
del sender_activity, activity_counts

print("Temporary sender activity data released.")



# --------------------------------------------------
# PAYMENT FORMAT DISTRIBUTION BY PERIOD
# --------------------------------------------------

print("\nPayment format analysis...")

df["Period"] = df["Timestamp"].dt.date

df["Period_Group"] = df["Timestamp"].dt.day.apply(
    lambda day: "Sep 1-10" if day <= 10 else "Sep 11-18"
)

payment_summary = pd.crosstab(
    df["Payment Format"],
    df["Period_Group"]
)

print("\nPayment formats across periods:")
print(payment_summary.to_string())

print("\nPayment format analysis completed.")

# --------------------------------------------------
# CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

print("\nChecking chronological data split...")

df["Split"] = "Distribution Shift"

df.loc[df["Timestamp"].dt.day <= 7, "Split"] = "Train"

df.loc[df["Timestamp"].dt.day == 8, "Split"] = "Validation"

df.loc[
    df["Timestamp"].dt.day.isin([9, 10]),
    "Split"
] = "Test"

split_summary = (
    df.groupby("Split")["Is Laundering"]
    .agg(
        Total_Transactions="count",
        Laundering_Transactions="sum"
    )
)

split_summary["Laundering_Percentage"] = (
    split_summary["Laundering_Transactions"]
    / split_summary["Total_Transactions"] * 100
)

print("\nProposed split summary:")
print(split_summary.to_string())

print("\nChronological split check completed.")


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

print("\nStarting feature engineering...")

# Create a separate feature dataset
features = df

# 1. Convert transaction amounts using log1p
features["Log_Amount_Received"] = np.log1p(
    features["Amount Received"].clip(lower=0)
)

features["Log_Amount_Paid"] = np.log1p(
    features["Amount Paid"].clip(lower=0)
)

# 2. Same-bank transaction indicator
features["Same_Bank"] = (
    features["From Bank"] == features["To Bank"]
).astype("int8")

# 3. Same-account transaction indicator
features["Same_Account"] = (
    (features["From Bank"] == features["To Bank"]) &
    (features["Account"] == features["Account.1"])
).astype("int8")

# 4. Extract time-based features
features["Transaction_Hour"] = (
    features["Timestamp"].dt.hour
)

features["Transaction_Day"] = (
    features["Timestamp"].dt.day
)

features["Transaction_Weekday"] = (
    features["Timestamp"].dt.day_of_week
)


print("\nEngineered features created:")
print([
    "Log_Amount_Received",
    "Log_Amount_Paid",
    "Same_Bank",
    "Same_Account",
    "Previous_Transaction_Gap_Minutes",
    "Has_Previous_Sender_Transaction",
    "Transaction_Hour",
    "Transaction_Day",
    "Transaction_Weekday",
    "Sender_Transactions_Previous_24H",
])
print("\nFeature engineering completed.")


# --------------------------------------------------
# SELECT FEATURES FOR MODEL TRAINING
# --------------------------------------------------

print("\nPreparing model input features...")

feature_columns = [
    "Log_Amount_Received",
    "Log_Amount_Paid",
    "Same_Bank",
    "Same_Account",
    "Previous_Transaction_Gap_Minutes",
    "Has_Previous_Sender_Transaction",
     "Sender_Transactions_Previous_24H",
    "Transaction_Hour",
    "Transaction_Weekday",
    "Receiving Currency",
    "Payment Currency",
    "Payment Format"
]

target_column = "Is Laundering"

print("\nSelected input features:")
for column in feature_columns:
    print(f"- {column}: {features[column].dtype}")

print("\nTarget column:", target_column)

print("\nNumber of input features:", len(feature_columns))

print("\nRaw account IDs, timestamps and target labels "
      "will not be used as model input features.")

print("\nFeature selection completed.")


# --------------------------------------------------
# MEMORY-EFFICIENT DATA PREPARATION
# --------------------------------------------------

print("\nOptimising categorical columns...")

categorical_columns = [
    "Receiving Currency",
    "Payment Currency",
    "Payment Format"
]

for column in categorical_columns:
    features[column] = features[column].astype("category")

# Reduce target storage
features[target_column] = features[target_column].astype("int8")

print("\nUpdated data types:")
print(features[feature_columns].dtypes)

print("\nCategorical unique values:")
for column in categorical_columns:
    print(f"{column}: {features[column].nunique()}")

print("\nSelected feature memory usage:")
memory_mb = (
    features[feature_columns].memory_usage(deep=True).sum()
    / (1024 ** 2)
)

print(f"{memory_mb:.2f} MB")

print("\nMemory optimisation completed.")


# --------------------------------------------------
# PREPARE TRAINING, VALIDATION AND TEST SETS
# --------------------------------------------------

print("\nPreparing chronological datasets...")

# Create date-based masks
train_mask = features["Timestamp"].dt.day <= 7

validation_mask = features["Timestamp"].dt.day == 8

test_mask = features["Timestamp"].dt.day.isin([9, 10])

# Extract model inputs
X_train = features.loc[train_mask, feature_columns]
X_validation = features.loc[validation_mask, feature_columns]
X_test = features.loc[test_mask, feature_columns]

# Extract target labels
y_train = features.loc[train_mask, target_column]
y_validation = features.loc[validation_mask, target_column]
y_test = features.loc[test_mask, target_column]

# Display dataset dimensions
print("\nTraining data:", X_train.shape)
print("Validation data:", X_validation.shape)
print("Testing data:", X_test.shape)

# Display positive and negative counts
print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nValidation target distribution:")
print(y_validation.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nDataset preparation completed.")

# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

print("\nBuilding preprocessing pipeline...")

numerical_features = [
    "Log_Amount_Received",
    "Log_Amount_Paid",
    "Same_Bank",
    "Same_Account",
    "Previous_Transaction_Gap_Minutes",
    "Has_Previous_Sender_Transaction",
    "Transaction_Hour",
    "Transaction_Weekday",
    "Sender_Transactions_Previous_24H",
]

categorical_features = [
    "Receiving Currency",
    "Payment Currency",
    "Payment Format"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
                dtype=np.float32
            ),
            categorical_features
        )
    ],
    remainder="drop"
)

print("\nNumerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("\nPreprocessing pipeline created successfully.")
print("One-Hot Encoding: Enabled")
print("Standard Scaling: Enabled")
print("Unknown categories: Handled safely")


# --------------------------------------------------
# FIT AND APPLY PREPROCESSING
# --------------------------------------------------

print("\nFitting preprocessing on training data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("\nTransforming validation data...")
X_validation_processed = preprocessor.transform(X_validation)

print("\nTransforming test data...")
X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing completed!")

print("\nProcessed dataset shapes:")
print("Training:", X_train_processed.shape)
print("Validation:", X_validation_processed.shape)
print("Testing:", X_test_processed.shape)

print("\nMatrix type:", type(X_train_processed).__name__)

print("\nPreprocessing execution completed.")


# --------------------------------------------------
# MODEL 1: LOGISTIC REGRESSION BASELINE
# --------------------------------------------------

import time
from sklearn.linear_model import SGDClassifier

print("\nTraining Logistic Regression baseline...")

logistic_model = SGDClassifier(
    loss="log_loss",
    penalty="l2",
    alpha=0.0001,
    max_iter=20,
    tol=0.001,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

start_time = time.time()

logistic_model.fit(
    X_train_processed,
    y_train
)

training_time = time.time() - start_time

print("\nLogistic Regression training completed!")
print(f"Training time: {training_time:.2f} seconds")
print("Iterations:", logistic_model.n_iter_)
print("Classes:", logistic_model.classes_)


# --------------------------------------------------
# VALIDATION: LOGISTIC REGRESSION
# --------------------------------------------------

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

print("\nEvaluating Logistic Regression on validation data...")

# Predictions at the default decision threshold
y_validation_pred = logistic_model.predict(
    X_validation_processed
)

# Continuous scores for PR-AUC
y_validation_scores = logistic_model.decision_function(
    X_validation_processed
)

# Calculate evaluation metrics
precision = precision_score(
    y_validation, y_validation_pred, zero_division=0
)

recall = recall_score(
    y_validation, y_validation_pred, zero_division=0
)

f1 = f1_score(
    y_validation, y_validation_pred, zero_division=0
)

pr_auc = average_precision_score(
    y_validation, y_validation_scores
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_validation, y_validation_pred))

print("\nClassification Report:")
print(classification_report(
    y_validation,
    y_validation_pred,
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

print("\nKey Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"PR-AUC:    {pr_auc:.4f}")

print("\nValidation evaluation completed.")


# --------------------------------------------------
# DECISION THRESHOLD TUNING
# --------------------------------------------------

from sklearn.metrics import precision_recall_curve

print("\nStarting decision threshold tuning...")

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_validation,
        y_validation_scores
    )
)

# Calculate F1 for each available threshold
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1] + recall_values[:-1] + 1e-10
    )
)

# Find threshold with the highest F1
best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("\nBest F1 threshold:")
print(f"Threshold: {best_threshold:.6f}")
print(f"Precision: {precision_values[best_index]:.4f}")
print(f"Recall: {recall_values[best_index]:.4f}")
print(f"F1 Score: {f1_values[best_index]:.4f}")

# Examine thresholds with minimum precision targets
print("\nThresholds for selected precision targets:")

for target_precision in [0.05, 0.10, 0.20]:
    valid_indices = np.where(
        precision_values[:-1] >= target_precision
    )[0]

    if len(valid_indices) > 0:
        selected_index = valid_indices[
            np.argmax(recall_values[valid_indices])
        ]

        print(
            f"Precision >= {target_precision:.0%}: "
            f"Threshold={thresholds[selected_index]:.6f}, "
            f"Actual Precision={precision_values[selected_index]:.4f}, "
            f"Recall={recall_values[selected_index]:.4f}"
        )
    else:
        print(
            f"Precision >= {target_precision:.0%}: "
            "No available threshold"
        )

print("\nThreshold tuning completed.")


# --------------------------------------------------
# MODEL 2: XGBOOST WITH CLASS-IMBALANCE HANDLING
# --------------------------------------------------

import time
from xgboost import XGBClassifier

print("\nTraining XGBoost model...")

# Calculate class imbalance using training data only
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print(f"Normal transactions: {negative_count}")
print(f"Suspicious transactions: {positive_count}")
print(f"Scale Pos Weight: {scale_pos_weight:.2f}")

# Create XGBoost model
xgb_model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

# Train model
start_time = time.time()

xgb_model.fit(
    X_train_processed,
    y_train
)

xgb_training_time = time.time() - start_time

print("\nXGBoost training completed!")
print(f"Training time: {xgb_training_time:.2f} seconds")


# --------------------------------------------------
# VALIDATION: XGBOOST
# --------------------------------------------------

print("\nEvaluating XGBoost on validation data...")

# Predict probabilities
y_xgb_scores = xgb_model.predict_proba(
    X_validation_processed
)[:, 1]

# Default threshold: 0.5
y_xgb_pred = (y_xgb_scores >= 0.5).astype(int)

# Calculate metrics
xgb_precision = precision_score(
    y_validation, y_xgb_pred, zero_division=0
)

xgb_recall = recall_score(
    y_validation, y_xgb_pred, zero_division=0
)

xgb_f1 = f1_score(
    y_validation, y_xgb_pred, zero_division=0
)

xgb_pr_auc = average_precision_score(
    y_validation, y_xgb_scores
)

print("\nXGBoost Confusion Matrix:")
print(confusion_matrix(y_validation, y_xgb_pred))

print("\nXGBoost Classification Report:")
print(classification_report(
    y_validation,
    y_xgb_pred,
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

print("\nXGBoost Key Metrics:")
print(f"Precision: {xgb_precision:.4f}")
print(f"Recall:    {xgb_recall:.4f}")
print(f"F1 Score:  {xgb_f1:.4f}")
print(f"PR-AUC:    {xgb_pr_auc:.4f}")

print("\nXGBoost validation evaluation completed.")


# --------------------------------------------------
# THRESHOLD TUNING: XGBOOST
# --------------------------------------------------

from sklearn.metrics import precision_recall_curve

print("\nStarting XGBoost threshold tuning...")

# Calculate precision and recall at different thresholds
xgb_precisions, xgb_recalls, xgb_thresholds = precision_recall_curve(
    y_validation,
    y_xgb_scores
)

# Calculate F1 score for each threshold
xgb_f1_scores = (
    2 * xgb_precisions[:-1] * xgb_recalls[:-1]
    / (xgb_precisions[:-1] + xgb_recalls[:-1] + 1e-10)
)

# Find threshold with the best F1 score
best_xgb_index = xgb_f1_scores.argmax()
best_xgb_threshold = xgb_thresholds[best_xgb_index]

print("\nBest XGBoost F1 threshold:")
print(f"Threshold: {best_xgb_threshold:.6f}")
print(f"Precision: {xgb_precisions[best_xgb_index]:.4f}")
print(f"Recall:    {xgb_recalls[best_xgb_index]:.4f}")
print(f"F1 Score:  {xgb_f1_scores[best_xgb_index]:.4f}")

# Check selected precision targets
print("\nXGBoost thresholds for selected precision targets:")

for target_precision in [0.05, 0.10, 0.20]:
    valid_indices = [
        i for i, p in enumerate(xgb_precisions[:-1])
        if p >= target_precision
    ]

    if valid_indices:
        best_index = max(
            valid_indices,
            key=lambda i: xgb_recalls[i]
        )

        print(
            f"Precision >= {target_precision:.0%}: "
            f"Threshold={xgb_thresholds[best_index]:.6f}, "
            f"Recall={xgb_recalls[best_index]:.4f}"
        )
    else:
        print(f"Precision >= {target_precision:.0%}: Not achieved")

print("\nXGBoost threshold tuning completed.")


# --------------------------------------------------
# XGBOOST: COMPARE SELECTED THRESHOLDS
# --------------------------------------------------

print("\nComparing XGBoost threshold strategies...")

# Best F1 threshold
threshold_candidates = {
    "Best F1": best_xgb_threshold,
    "20% Precision Target": 0.956735
}

for strategy, threshold in threshold_candidates.items():

    predictions = (y_xgb_scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        predictions
    ).ravel()

    precision_value = precision_score(
        y_validation, predictions, zero_division=0
    )

    recall_value = recall_score(
        y_validation, predictions, zero_division=0
    )

    f1_value = f1_score(
        y_validation, predictions, zero_division=0
    )

    print(f"\n{strategy}")
    print(f"Threshold: {threshold:.6f}")
    print(f"True Positives: {tp}")
    print(f"False Positives: {fp}")
    print(f"True Negatives: {tn}")
    print(f"False Negatives: {fn}")
    print(f"Precision: {precision_value:.4f}")
    print(f"Recall: {recall_value:.4f}")
    print(f"F1 Score: {f1_value:.4f}")

print("\nThreshold comparison completed.")


# --------------------------------------------------
# MODEL 3: XGBOOST TUNED CONFIGURATION
# --------------------------------------------------

print("\nTraining tuned XGBoost model...")

xgb_tuned_model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

start_time = time.time()

xgb_tuned_model.fit(
    X_train_processed,
    y_train
)

xgb_tuned_training_time = time.time() - start_time

print("\nTuned XGBoost training completed!")
print(f"Training time: {xgb_tuned_training_time:.2f} seconds")


# --------------------------------------------------
# VALIDATION: TUNED XGBOOST
# --------------------------------------------------

print("\nEvaluating tuned XGBoost...")

y_xgb_tuned_scores = xgb_tuned_model.predict_proba(
    X_validation_processed
)[:, 1]

y_xgb_tuned_pred = (
    y_xgb_tuned_scores >= 0.5
).astype(int)

print("\nTuned XGBoost Confusion Matrix:")
print(confusion_matrix(
    y_validation,
    y_xgb_tuned_pred
))

print("\nTuned XGBoost Metrics:")

print("Precision:",
      precision_score(y_validation, y_xgb_tuned_pred, zero_division=0))

print("Recall:",
      recall_score(y_validation, y_xgb_tuned_pred, zero_division=0))

print("F1 Score:",
      f1_score(y_validation, y_xgb_tuned_pred, zero_division=0))

print("PR-AUC:",
      average_precision_score(y_validation, y_xgb_tuned_scores))

print("\nTuned XGBoost validation completed.")

# --------------------------------------------------
# FINAL TEST EVALUATION: XGBOOST MODEL 1
# --------------------------------------------------

print("\nEvaluating final XGBoost model on test data...")

final_threshold = 0.956735

y_xgb_test_scores = xgb_model.predict_proba(
    X_test_processed
)[:, 1]

y_xgb_test_pred = (
    y_xgb_test_scores >= final_threshold
).astype(int)

print("\nFinal Test Confusion Matrix:")
print(confusion_matrix(y_test, y_xgb_test_pred))

print("\nFinal Test Metrics:")
print("Precision:",
      precision_score(y_test, y_xgb_test_pred, zero_division=0))

print("Recall:",
      recall_score(y_test, y_xgb_test_pred, zero_division=0))

print("F1 Score:",
      f1_score(y_test, y_xgb_test_pred, zero_division=0))

print("PR-AUC:",
      average_precision_score(y_test, y_xgb_test_scores))

print("\nFinal test evaluation completed.")

# --------------------------------------------------
# SAVE FINAL MODEL AND PREPROCESSING PIPELINE
# --------------------------------------------------

import os
import joblib

print("\nSaving final AML model...")

os.makedirs("artifacts", exist_ok=True)

final_artifact = {
    "model": xgb_model,
    "preprocessor": preprocessor,
    "threshold": final_threshold,
    "model_name": "XGBoost Model 1"
}

joblib.dump(
    final_artifact,
    "artifacts/aml_xgboost_pipeline.joblib"
)

print("\nFinal model saved successfully!")
print("Location: artifacts/aml_xgboost_pipeline.joblib")


