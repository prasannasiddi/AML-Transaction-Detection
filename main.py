
# Project: Banking Transaction & AML Fraud Detection

# Phase 1: Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# Execution settings
import sys
import os

QUIET_MODE = True

if QUIET_MODE:
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")

    plt.switch_backend("Agg")

    # Close figures instead of displaying them
    plt.show = lambda *args, **kwargs: plt.close("all")

import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.base import (
    BaseEstimator,
    TransformerMixin,
    clone
)

from sklearn.utils.validation import check_is_fitted
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
print("All libraries imported successfully!")

# Phase 2: Data Loading and Understanding

# Step 1: Load the dataset
df = pd.read_csv("data/AML_Suspicious_Transaction_Dataset.csv")

print("\nDataset loaded successfully!")

# Display the first five rows
print("\nFirst five rows of the dataset:")
print(df.head())

# Step 2: Understand dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

print("\nTotal number of rows:", df.shape[0])
print("Total number of columns:", df.shape[1])

# Step 3: Identify column names
print("\nDataset column names:")
print(df.columns)

print("\nColumn names as a list:")
print(df.columns.tolist())

print("\nIndividual column names:")

for column in df.columns:
    print(column)

# Step 4: Understand data types
print("\nData types of each column:")
print(df.dtypes)

print("\nNumber of columns by data type:")
print(df.dtypes.value_counts())

# Step 5: Inspect dataset information
print("\nDataset information:")
df.info()

# Step 6: Descriptive statistics
print("\nNumerical descriptive statistics:")
print(df.describe().T.to_string())

print("\nCategorical descriptive statistics:")
print(df.describe(include=["str"]).T)

# Step 7: Identify missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nMissing value percentage in each column:")
print((df.isnull().sum() / len(df)) * 100)

# Step 8: Identify duplicate records
print("\nTotal duplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate transaction IDs:")
print(df["transaction_id"].duplicated().sum())

print("\nDuplicate records excluding transaction ID:")
print(df.drop(columns=["transaction_id"]).duplicated().sum())

print("\nUnique transaction IDs:")
print(df["transaction_id"].nunique())

# Step 9: Verify target variable classes
print("\nUnique target variable classes:")
print(df["is_suspicious"].unique())

print("\nNumber of target classes:")
print(df["is_suspicious"].nunique())

print("\nUnique values in is_international:")
print(df["is_international"].unique())

print("\nUnique values in previous_suspicious_activity:")
print(df["previous_suspicious_activity"].unique())

binary_columns = [
    "is_international",
    "previous_suspicious_activity",
    "is_suspicious"
]

print("\nBinary column validation:")

for column in binary_columns:
    print(column, ":", df[column].isin([0, 1]).all())

# Step 10: Analyze class distribution

# Count observations in each target class
class_counts = df["is_suspicious"].value_counts().sort_index()

print("\nTarget class distribution:")
print(class_counts)

# Calculate percentage of each target class
class_percentages = (
    df["is_suspicious"].value_counts(normalize=True).sort_index() * 100
)

print("\nTarget class percentages:")
print(class_percentages)

# Create a class distribution summary
class_summary = pd.DataFrame({
    "Count": class_counts,
    "Percentage": class_percentages
})

print("\nClass distribution summary:")
print(class_summary)

# Calculate class imbalance ratio
imbalance_ratio = class_counts.max() / class_counts.min()

print("\nClass imbalance ratio:")
print(round(imbalance_ratio, 2))

print("\nData Loading and Understanding completed successfully!")


# Phase 3: Exploratory Data Analysis (EDA)

print("\nStarting Exploratory Data Analysis...")

# Step 1: Visualize target class distribution

# Create a figure
plt.figure(figsize=(8, 5))

# Create a count plot
sns.countplot(
    x="is_suspicious",
    data=df,
    order=[0, 1]
)

# Add plot title
plt.title("Target Class Distribution")

# Add axis labels
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

# Customize x-axis labels
plt.xticks(
    ticks=[0, 1],
    labels=["Non-suspicious", "Suspicious"]
)

# Adjust plot layout
plt.tight_layout()

# Display the plot
plt.show()

print("\nTarget class visualization completed successfully!")


# Step 2: Analyze transaction amount distribution

print("\nStarting transaction amount analysis...")

# Calculate transaction amount statistics
amount_mean = df["transaction_amount"].mean()
amount_median = df["transaction_amount"].median()
amount_skewness = df["transaction_amount"].skew()

print("\nTransaction amount statistics:")
print("Mean:", round(amount_mean, 2))
print("Median:", round(amount_median, 2))
print("Skewness:", round(amount_skewness, 4))

# Create a figure
plt.figure(figsize=(10, 6))

# Create a histogram with KDE
sns.histplot(
    data=df,
    x="transaction_amount",
    bins=50,
    kde=True
)

# Display mean
plt.axvline(
    amount_mean,
    color="red",
    linestyle="--",
    label="Mean"
)

# Display median
plt.axvline(
    amount_median,
    color="green",
    linestyle="--",
    label="Median"
)

# Add title and axis labels
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

# Display legend
plt.legend()

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nTransaction amount analysis completed successfully!")


# Step 3: Analyze account age distribution

print("\nStarting account age analysis...")

# Calculate account age statistics
age_mean = df["account_age_days"].mean()
age_median = df["account_age_days"].median()
age_skewness = df["account_age_days"].skew()

# Display account age statistics
print("\nAccount age statistics:")
print("Mean account age (days):", round(age_mean, 2))
print("Median account age (days):", round(age_median, 2))
print("Skewness:", round(age_skewness, 4))

# Convert average account age into years
age_mean_years = age_mean / 365.25

print("Average account age (years):", round(age_mean_years, 2))

# Create a figure
plt.figure(figsize=(10, 6))

# Create a histogram with KDE
sns.histplot(
    data=df,
    x="account_age_days",
    bins=30,
    kde=True
)

# Display mean
plt.axvline(
    age_mean,
    color="red",
    linestyle="--",
    label="Mean"
)

# Display median
plt.axvline(
    age_median,
    color="green",
    linestyle="--",
    label="Median"
)

# Add title and axis labels
plt.title("Account Age Distribution")
plt.xlabel("Account Age (Days)")
plt.ylabel("Frequency")

# Display legend
plt.legend()

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nAccount age analysis completed successfully!")


# Step 4: Analyze location risk score distribution

print("\nStarting location risk score analysis...")

# Calculate location risk score statistics
risk_mean = df["location_risk_score"].mean()
risk_median = df["location_risk_score"].median()
risk_skewness = df["location_risk_score"].skew()

# Display statistics
print("\nLocation risk score statistics:")
print("Mean:", round(risk_mean, 4))
print("Median:", round(risk_median, 4))
print("Skewness:", round(risk_skewness, 4))

# Validate location risk score range
valid_risk_scores = df["location_risk_score"].between(0, 1)

print("\nAre all risk scores between 0 and 1?")
print(valid_risk_scores.all())

# Count invalid risk scores
invalid_risk_count = (~valid_risk_scores).sum()

print("Number of invalid risk scores:", invalid_risk_count)

# Create a figure
plt.figure(figsize=(10, 6))

# Create a histogram with KDE
sns.histplot(
    data=df,
    x="location_risk_score",
    bins=20,
    kde=True
)

# Display mean
plt.axvline(
    risk_mean,
    color="red",
    linestyle="--",
    label="Mean"
)

# Display median
plt.axvline(
    risk_median,
    color="green",
    linestyle="--",
    label="Median"
)

# Add title and axis labels
plt.title("Location Risk Score Distribution")
plt.xlabel("Location Risk Score")
plt.ylabel("Frequency")

# Display legend
plt.legend()

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nLocation risk score analysis completed successfully!")


# Step 5: Analyze transaction frequency distribution

print("\nStarting transaction frequency analysis...")

# Calculate transaction frequency statistics
frequency_mean = df["num_transactions_last_24h"].mean()
frequency_median = df["num_transactions_last_24h"].median()
frequency_skewness = df["num_transactions_last_24h"].skew()

# Display statistics
print("\nTransaction frequency statistics:")
print("Mean:", round(frequency_mean, 2))
print("Median:", round(frequency_median, 2))
print("Skewness:", round(frequency_skewness, 4))

# Identify minimum and maximum transaction counts
print("Minimum:", df["num_transactions_last_24h"].min())
print("Maximum:", df["num_transactions_last_24h"].max())

# Count unique transaction frequencies
print(
    "Number of unique transaction frequencies:",
    df["num_transactions_last_24h"].nunique()
)

# Validate non-negative transaction counts
valid_frequency = df["num_transactions_last_24h"] >= 0

print("\nAre all transaction frequencies non-negative?")
print(valid_frequency.all())

# Count invalid transaction frequencies
invalid_frequency_count = (~valid_frequency).sum()

print("Number of invalid transaction frequencies:", invalid_frequency_count)

# Create a figure
plt.figure(figsize=(12, 6))

# Create a discrete histogram
sns.histplot(
    data=df,
    x="num_transactions_last_24h",
    discrete=True
)

# Display mean
plt.axvline(
    frequency_mean,
    color="red",
    linestyle="--",
    label="Mean"
)

# Display median
plt.axvline(
    frequency_median,
    color="green",
    linestyle="--",
    label="Median"
)

# Add title and axis labels
plt.title("Transaction Frequency Distribution")
plt.xlabel("Number of Transactions in Last 24 Hours")
plt.ylabel("Frequency")

# Customize x-axis ticks
plt.xticks(range(0, 51, 5))

# Display legend
plt.legend()

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nTransaction frequency analysis completed successfully!")


# Step 6: Analyze transaction type distribution

print("\nStarting transaction type analysis...")

# Identify unique transaction types
print("\nUnique transaction types:")
print(df["transaction_type"].unique())

# Count unique transaction types
print(
    "\nNumber of unique transaction types:",
    df["transaction_type"].nunique()
)

# Calculate transaction type frequencies
transaction_type_counts = df["transaction_type"].value_counts()

print("\nTransaction type distribution:")
print(transaction_type_counts)

# Calculate transaction type percentages
transaction_type_percentages = (
    df["transaction_type"].value_counts(normalize=True) * 100
)

print("\nTransaction type percentages:")
print(transaction_type_percentages.round(2))

# Create a summary DataFrame
transaction_type_summary = pd.DataFrame({
    "Count": transaction_type_counts,
    "Percentage": transaction_type_percentages.round(2)
})

print("\nTransaction type summary:")
print(transaction_type_summary)

# Identify most and least frequent transaction types
print(
    "\nMost frequent transaction type:",
    transaction_type_counts.idxmax()
)

print(
    "Least frequent transaction type:",
    transaction_type_counts.idxmin()
)

# Create a figure
plt.figure(figsize=(10, 6))

# Create a count plot
ax = sns.countplot(
    data=df,
    x="transaction_type",
    order=transaction_type_counts.index
)

# Display counts above the bars
for container in ax.containers:
    ax.bar_label(container, padding=3)

# Add title and axis labels
plt.title("Transaction Type Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

# Rotate x-axis labels
plt.xticks(rotation=30)

# Add extra space above the bars
plt.ylim(0, transaction_type_counts.max() * 1.1)

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nTransaction type analysis completed successfully!")


# Step 7: Analyze device type distribution

print("\nStarting device type analysis...")

# Identify unique device types
print("\nUnique device types:")
print(df["device_type"].unique())

# Count unique device types
print(
    "\nNumber of unique device types:",
    df["device_type"].nunique()
)

# Calculate device type frequencies
device_type_counts = df["device_type"].value_counts()

print("\nDevice type distribution:")
print(device_type_counts)

# Calculate device type percentages
device_type_percentages = (
    df["device_type"].value_counts(normalize=True) * 100
)

print("\nDevice type percentages:")
print(device_type_percentages.round(2))

# Create a summary DataFrame
device_type_summary = pd.DataFrame({
    "Count": device_type_counts,
    "Percentage": device_type_percentages.round(2)
})

print("\nDevice type summary:")
print(device_type_summary)

# Identify most and least frequent device types
print(
    "\nMost frequent device type:",
    device_type_counts.idxmax()
)

print(
    "Least frequent device type:",
    device_type_counts.idxmin()
)

# Create a figure
plt.figure(figsize=(8, 5))

# Create a count plot
ax = sns.countplot(
    data=df,
    x="device_type",
    order=device_type_counts.index
)

# Display counts above the bars
for container in ax.containers:
    ax.bar_label(container, padding=3)

# Add title and axis labels
plt.title("Device Type Distribution")
plt.xlabel("Device Type")
plt.ylabel("Number of Transactions")

# Add extra space above the bars
plt.ylim(0, device_type_counts.max() * 1.1)

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nDevice type analysis completed successfully!")


# Step 8: Analyze binary input features

print("\nStarting binary feature analysis...")

# Define binary input features
binary_features = [
    "is_international",
    "previous_suspicious_activity"
]

# Analyze each binary feature
for feature in binary_features:

    print("\nAnalyzing feature:", feature)

    # Calculate value counts
    binary_counts = df[feature].value_counts().sort_index()

    # Calculate percentages
    binary_percentages = (
        df[feature].value_counts(normalize=True).sort_index() * 100
    )

    # Create a summary DataFrame
    binary_summary = pd.DataFrame({
        "Count": binary_counts,
        "Percentage": binary_percentages.round(3)
    })

    print("\nFeature distribution:")
    print(binary_summary)

    # Calculate percentage of positive values
    print(
        "Percentage of value 1:",
        round(df[feature].mean() * 100, 3)
    )

# Create a figure containing two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Visualize international transactions
sns.countplot(
    data=df,
    x="is_international",
    order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("International Transaction Distribution")
axes[0].set_xlabel("Transaction Category")
axes[0].set_ylabel("Number of Transactions")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Domestic", "International"])

# Visualize previous suspicious activity
sns.countplot(
    data=df,
    x="previous_suspicious_activity",
    order=[0, 1],
    ax=axes[1]
)

axes[1].set_title("Previous Suspicious Activity Distribution")
axes[1].set_xlabel("Previous Suspicious Activity")
axes[1].set_ylabel("Number of Transactions")
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["No", "Yes"])

# Add numerical labels above the bars
for ax in axes:
    for container in ax.containers:
        ax.bar_label(container, padding=3)

    ax.set_ylim(0, 50000)

# Add an overall figure title
fig.suptitle("Binary Feature Analysis", fontsize=14)

# Adjust layout
plt.tight_layout()

# Display the graph
plt.show()

print("\nBinary feature analysis completed successfully!")


# Intermediate Step: Reserve training and testing datasets

print("\nStarting train-test split...")

# Separate input features and target variable
X = df.drop(columns=["transaction_id", "is_suspicious"])
y = df["is_suspicious"]

# Display feature and target dimensions
print("\nInput feature dimensions:", X.shape)
print("Target variable dimensions:", y.shape)

# Display selected input features
print("\nSelected input features:")
print(X.columns.tolist())

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display training and testing dimensions
print("\nTraining dataset dimensions:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting dataset dimensions:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# Display training target distribution
print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTraining target percentages:")
print(
    (y_train.value_counts(normalize=True).sort_index() * 100)
    .round(3)
)

# Display testing target distribution
print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())

print("\nTesting target percentages:")
print(
    (y_test.value_counts(normalize=True).sort_index() * 100)
    .round(3)
)

# Check for overlapping row indices
overlapping_indices = X_train.index.intersection(X_test.index)

print("\nNumber of overlapping row indices:")
print(len(overlapping_indices))

# Create a training-only DataFrame for further EDA
train_df = X_train.copy()
train_df["is_suspicious"] = y_train

print("\nTraining EDA dataset dimensions:")
print(train_df.shape)

print("\nTrain-test split completed successfully!")


# Step 9: Feature-target relationship analysis

# Step 9.1: Transaction amount vs suspicious activity

print("\nStarting transaction amount vs target analysis...")

# Calculate transaction amount statistics for each target class
amount_by_target = (
    train_df.groupby("is_suspicious")["transaction_amount"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print("\nTransaction amount statistics by target class:")
print(amount_by_target.round(2).to_string())

# Calculate median transaction amounts
non_suspicious_median = amount_by_target.loc[0, "median"]
suspicious_median = amount_by_target.loc[1, "median"]

# Calculate the difference between median amounts
median_difference = suspicious_median - non_suspicious_median

print("\nMedian amount comparison:")
print("Non-suspicious median:", round(non_suspicious_median, 2))
print("Suspicious median:", round(suspicious_median, 2))
print("Median difference:", round(median_difference, 2))

# Create a figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Create a box plot
sns.boxplot(
    data=train_df,
    x="is_suspicious",
    y="transaction_amount",
    order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Transaction Amount by Target Class")
axes[0].set_xlabel("Transaction Class")
axes[0].set_ylabel("Transaction Amount")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Non-suspicious", "Suspicious"])

# Create a distribution comparison
sns.histplot(
    data=train_df,
    x="transaction_amount",
    hue="is_suspicious",
    bins=50,
    stat="density",
    common_norm=False,
    element="step",
    fill=False,
    ax=axes[1]
)

axes[1].set_title("Transaction Amount Distribution by Class")
axes[1].set_xlabel("Transaction Amount")
axes[1].set_ylabel("Density")

# Add an overall figure title
fig.suptitle(
    "Transaction Amount vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display the graphs
plt.show()

print("\nTransaction amount vs target analysis completed successfully!")


# Step 9.2: Account age vs suspicious activity

print("\nStarting account age vs target analysis...")

# Calculate account age statistics for each target class
age_by_target = (
    train_df.groupby("is_suspicious")["account_age_days"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print("\nAccount age statistics by target class:")
print(age_by_target.round(2).to_string())

# Calculate median account ages
non_suspicious_age_median = age_by_target.loc[0, "median"]
suspicious_age_median = age_by_target.loc[1, "median"]

# Calculate the difference between median account ages
age_median_difference = (
    suspicious_age_median - non_suspicious_age_median
)

print("\nMedian account age comparison:")
print("Non-suspicious median:", non_suspicious_age_median)
print("Suspicious median:", suspicious_age_median)
print("Median difference (days):", age_median_difference)

# Define account age group boundaries
age_bins = [0, 365, 1095, 1825, 3650, np.inf]

# Define account age group labels
age_labels = [
    "0-1 year",
    "1-3 years",
    "3-5 years",
    "5-10 years",
    "10+ years"
]

# Create temporary account age groups
age_groups = pd.cut(
    train_df["account_age_days"],
    bins=age_bins,
    labels=age_labels,
    include_lowest=True
)

# Calculate suspicious transaction rates by account age group
age_group_summary = (
    train_df.groupby(age_groups, observed=True)["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Convert suspicious rate into percentage
age_group_summary["Suspicious_Rate"] *= 100

print("\nAccount age group summary:")
print(age_group_summary.round(2).to_string())

# Calculate overall training suspicious rate
overall_suspicious_rate = train_df["is_suspicious"].mean() * 100

print(
    "\nOverall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Create a figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Create account age box plot
sns.boxplot(
    data=train_df,
    x="is_suspicious",
    y="account_age_days",
    order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Account Age by Target Class")
axes[0].set_xlabel("Transaction Class")
axes[0].set_ylabel("Account Age (Days)")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Non-suspicious", "Suspicious"])

# Create suspicious rate bar chart
axes[1].bar(
    age_group_summary.index.astype(str),
    age_group_summary["Suspicious_Rate"]
)

# Add overall suspicious rate reference line
axes[1].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

# Add percentage labels above bars
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.2f%%", padding=3)

axes[1].set_title("Suspicious Rate by Account Age Group")
axes[1].set_xlabel("Account Age Group")
axes[1].set_ylabel("Suspicious Transactions (%)")
axes[1].tick_params(axis="x", labelrotation=30)
axes[1].set_ylim(0, 100)
axes[1].legend()

# Add overall figure title
fig.suptitle(
    "Account Age vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nAccount age vs target analysis completed successfully!")


# Step 9.3: Location risk score vs suspicious activity

print("\nStarting location risk score vs target analysis...")

# Calculate location risk score statistics by target class
risk_by_target = (
    train_df.groupby("is_suspicious")["location_risk_score"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print("\nLocation risk score statistics by target class:")
print(risk_by_target.round(4).to_string())

# Calculate median risk scores
non_suspicious_risk_median = risk_by_target.loc[0, "median"]
suspicious_risk_median = risk_by_target.loc[1, "median"]

# Calculate median difference
risk_median_difference = (
    suspicious_risk_median - non_suspicious_risk_median
)

print("\nMedian risk score comparison:")
print("Non-suspicious median:", round(non_suspicious_risk_median, 4))
print("Suspicious median:", round(suspicious_risk_median, 4))
print("Median difference:", round(risk_median_difference, 4))

# Define location risk score boundaries
risk_bins = np.linspace(0, 1, 6)

# Define risk group labels
risk_labels = [
    "Very Low",
    "Low",
    "Medium",
    "High",
    "Very High"
]

# Create temporary location risk groups
risk_groups = pd.cut(
    train_df["location_risk_score"],
    bins=risk_bins,
    labels=risk_labels,
    include_lowest=True
)

# Calculate suspicious rates for each risk group
risk_group_summary = (
    train_df.groupby(risk_groups, observed=True)["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Convert suspicious rate into percentage
risk_group_summary["Suspicious_Rate"] *= 100

print("\nLocation risk group summary:")
print(risk_group_summary.round(2).to_string())

# Identify highest and lowest suspicious rate groups
highest_risk_group = risk_group_summary["Suspicious_Rate"].idxmax()
lowest_risk_group = risk_group_summary["Suspicious_Rate"].idxmin()

print("\nHighest suspicious rate group:", highest_risk_group)
print("Lowest suspicious rate group:", lowest_risk_group)

print(
    "Overall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Create a figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Create location risk score box plot
sns.boxplot(
    data=train_df,
    x="is_suspicious",
    y="location_risk_score",
    order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Location Risk Score by Target Class")
axes[0].set_xlabel("Transaction Class")
axes[0].set_ylabel("Location Risk Score")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Non-suspicious", "Suspicious"])

# Create suspicious rate bar chart
axes[1].bar(
    risk_group_summary.index.astype(str),
    risk_group_summary["Suspicious_Rate"]
)

# Add overall suspicious rate reference line
axes[1].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

# Add percentage labels above bars
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.2f%%", padding=3)

axes[1].set_title("Suspicious Rate by Location Risk Group")
axes[1].set_xlabel("Location Risk Group")
axes[1].set_ylabel("Suspicious Transactions (%)")
axes[1].set_ylim(0, 100)
axes[1].legend()

# Add overall figure title
fig.suptitle(
    "Location Risk Score vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nLocation risk score vs target analysis completed successfully!")


# Step 9.4: Transaction frequency vs suspicious activity

print("\nStarting transaction frequency vs target analysis...")

# Calculate transaction frequency statistics by target class
frequency_by_target = (
    train_df.groupby("is_suspicious")["num_transactions_last_24h"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)

print("\nTransaction frequency statistics by target class:")
print(frequency_by_target.round(2).to_string())

# Calculate median transaction frequencies
non_suspicious_frequency_median = frequency_by_target.loc[0, "median"]
suspicious_frequency_median = frequency_by_target.loc[1, "median"]

# Calculate median difference
frequency_median_difference = (
    suspicious_frequency_median -
    non_suspicious_frequency_median
)

print("\nMedian transaction frequency comparison:")
print("Non-suspicious median:", non_suspicious_frequency_median)
print("Suspicious median:", suspicious_frequency_median)
print("Median difference:", frequency_median_difference)

# Define transaction frequency group boundaries
frequency_bins = [0, 10, 20, 30, 40, 50]

# Define transaction frequency group labels
frequency_labels = [
    "Very Low",
    "Low",
    "Medium",
    "High",
    "Very High"
]

# Create temporary transaction frequency groups
frequency_groups = pd.cut(
    train_df["num_transactions_last_24h"],
    bins=frequency_bins,
    labels=frequency_labels,
    include_lowest=True
)

# Calculate suspicious rates for each frequency group
frequency_group_summary = (
    train_df.groupby(frequency_groups, observed=True)["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Convert suspicious rate into percentage
frequency_group_summary["Suspicious_Rate"] *= 100

print("\nTransaction frequency group summary:")
print(frequency_group_summary.round(2).to_string())

# Identify highest and lowest suspicious rate groups
print(
    "\nHighest suspicious rate group:",
    frequency_group_summary["Suspicious_Rate"].idxmax()
)

print(
    "Lowest suspicious rate group:",
    frequency_group_summary["Suspicious_Rate"].idxmin()
)

# Calculate suspicious rates for individual transaction frequencies
individual_frequency_summary = (
    train_df.groupby("num_transactions_last_24h")["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Convert suspicious rate into percentage
individual_frequency_summary["Suspicious_Rate"] *= 100

print("\nIndividual transaction frequency summary:")
print(individual_frequency_summary.round(2).to_string())

# Display overall training suspicious rate
print(
    "\nOverall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Create a figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(19, 6))

# Create transaction frequency box plot
sns.boxplot(
    data=train_df,
    x="is_suspicious",
    y="num_transactions_last_24h",
    order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Transaction Frequency by Target Class")
axes[0].set_xlabel("Transaction Class")
axes[0].set_ylabel("Transactions in Last 24 Hours")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Non-suspicious", "Suspicious"])

# Create suspicious rate bar chart
axes[1].bar(
    frequency_group_summary.index.astype(str),
    frequency_group_summary["Suspicious_Rate"]
)

# Add overall suspicious rate reference line
axes[1].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

# Add percentage labels above bars
for container in axes[1].containers:
    axes[1].bar_label(container, fmt="%.2f%%", padding=3)

axes[1].set_title("Suspicious Rate by Frequency Group")
axes[1].set_xlabel("Transaction Frequency Group")
axes[1].set_ylabel("Suspicious Transactions (%)")
axes[1].set_ylim(0, 110)
axes[1].tick_params(axis="x", labelrotation=30)
axes[1].legend()

# Create individual transaction frequency line plot
axes[2].plot(
    individual_frequency_summary.index,
    individual_frequency_summary["Suspicious_Rate"],
    marker="o",
    markersize=3
)

# Add overall suspicious rate reference line
axes[2].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

axes[2].set_title("Suspicious Rate by Individual Frequency")
axes[2].set_xlabel("Transactions in Last 24 Hours")
axes[2].set_ylabel("Suspicious Transactions (%)")
axes[2].set_xticks(range(0, 51, 5))
axes[2].set_ylim(0, 105)
axes[2].legend()

# Add overall figure title
fig.suptitle(
    "Transaction Frequency vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nTransaction frequency vs target analysis completed successfully!")


# Step 9.5: Transaction type vs suspicious activity

print("\nStarting transaction type vs target analysis...")

# Create a cross-tabulation of transaction type and target
transaction_type_crosstab = pd.crosstab(
    train_df["transaction_type"],
    train_df["is_suspicious"]
)

print("\nTransaction type cross-tabulation:")
print(transaction_type_crosstab)

# Create a percentage-based cross-tabulation
transaction_type_normalized = pd.crosstab(
    train_df["transaction_type"],
    train_df["is_suspicious"],
    normalize="index"
) * 100

print("\nTransaction type percentage cross-tabulation:")
print(transaction_type_normalized.round(2))

# Calculate suspicious rates by transaction type
transaction_type_target_summary = (
    train_df.groupby("transaction_type")["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Calculate non-suspicious transaction counts
transaction_type_target_summary["Non_Suspicious_Transactions"] = (
    transaction_type_target_summary["Total_Transactions"] -
    transaction_type_target_summary["Suspicious_Transactions"]
)

# Convert suspicious rates into percentages
transaction_type_target_summary["Suspicious_Rate"] *= 100

# Sort transaction types by suspicious rate
transaction_type_target_summary = (
    transaction_type_target_summary.sort_values(
        by="Suspicious_Rate",
        ascending=False
    )
)

print("\nTransaction type target summary:")
print(transaction_type_target_summary.round(2).to_string())

# Identify highest suspicious rate transaction type
print(
    "\nHighest suspicious rate transaction type:",
    transaction_type_target_summary["Suspicious_Rate"].idxmax()
)

# Identify lowest suspicious rate transaction type
print(
    "Lowest suspicious rate transaction type:",
    transaction_type_target_summary["Suspicious_Rate"].idxmin()
)

# Calculate suspicious rate difference
transaction_type_rate_difference = (
    transaction_type_target_summary["Suspicious_Rate"].max() -
    transaction_type_target_summary["Suspicious_Rate"].min()
)

print(
    "Suspicious rate difference (percentage points):",
    round(transaction_type_rate_difference, 2)
)

# Display overall training suspicious rate
print(
    "\nOverall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Create a figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(21, 6))

# Create a grouped count plot
sns.countplot(
    data=train_df,
    x="transaction_type",
    hue="is_suspicious",
    order=transaction_type_target_summary.index,
    hue_order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Transaction Type by Target Class")
axes[0].set_xlabel("Transaction Type")
axes[0].set_ylabel("Number of Transactions")
axes[0].tick_params(axis="x", labelrotation=30)

# Customize legend
handles, labels = axes[0].get_legend_handles_labels()

axes[0].legend(
    handles,
    ["Non-suspicious", "Suspicious"],
    title="Transaction Class"
)

# Create a suspicious rate bar chart
axes[1].bar(
    transaction_type_target_summary.index,
    transaction_type_target_summary["Suspicious_Rate"]
)

# Add overall suspicious rate reference line
axes[1].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

# Add percentage labels
for container in axes[1].containers:
    axes[1].bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

axes[1].set_title("Suspicious Rate by Transaction Type")
axes[1].set_xlabel("Transaction Type")
axes[1].set_ylabel("Suspicious Transactions (%)")
axes[1].set_ylim(0, 110)
axes[1].tick_params(axis="x", labelrotation=30)
axes[1].legend()

# Prepare normalized data for stacked bar chart
transaction_type_stacked = (
    transaction_type_normalized.reindex(
        transaction_type_target_summary.index
    )
)

# Rename target columns for visualization
transaction_type_stacked = transaction_type_stacked.rename(
    columns={
        0: "Non-suspicious",
        1: "Suspicious"
    }
)

# Create a 100% stacked bar chart
transaction_type_stacked.plot(
    kind="bar",
    stacked=True,
    ax=axes[2]
)

axes[2].set_title("Target Percentage by Transaction Type")
axes[2].set_xlabel("Transaction Type")
axes[2].set_ylabel("Percentage of Transactions")
axes[2].set_ylim(0, 100)
axes[2].tick_params(axis="x", labelrotation=30)
axes[2].legend(title="Transaction Class")

# Add overall figure title
fig.suptitle(
    "Transaction Type vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nTransaction type vs target analysis completed successfully!")


# Step 9.6: Device type vs suspicious activity

print("\nStarting device type vs target analysis...")

# Create a cross-tabulation of device type and target
device_type_crosstab = pd.crosstab(
    train_df["device_type"],
    train_df["is_suspicious"]
)

print("\nDevice type cross-tabulation:")
print(device_type_crosstab)

# Create a percentage-based cross-tabulation
device_type_normalized = pd.crosstab(
    train_df["device_type"],
    train_df["is_suspicious"],
    normalize="index"
) * 100

print("\nDevice type percentage cross-tabulation:")
print(device_type_normalized.round(2))

# Calculate suspicious rates by device type
device_type_target_summary = (
    train_df.groupby("device_type")["is_suspicious"]
    .agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

# Calculate non-suspicious transaction counts
device_type_target_summary["Non_Suspicious_Transactions"] = (
    device_type_target_summary["Total_Transactions"] -
    device_type_target_summary["Suspicious_Transactions"]
)

# Convert suspicious rates into percentages
device_type_target_summary["Suspicious_Rate"] *= 100

# Sort device types by suspicious rate
device_type_target_summary = (
    device_type_target_summary.sort_values(
        by="Suspicious_Rate",
        ascending=False
    )
)

print("\nDevice type target summary:")
print(device_type_target_summary.round(2).to_string())

# Identify highest suspicious rate device type
print(
    "\nHighest suspicious rate device type:",
    device_type_target_summary["Suspicious_Rate"].idxmax()
)

# Identify lowest suspicious rate device type
print(
    "Lowest suspicious rate device type:",
    device_type_target_summary["Suspicious_Rate"].idxmin()
)

# Calculate suspicious rate difference
device_type_rate_difference = (
    device_type_target_summary["Suspicious_Rate"].max() -
    device_type_target_summary["Suspicious_Rate"].min()
)

print(
    "Suspicious rate difference (percentage points):",
    round(device_type_rate_difference, 2)
)

# Display overall training suspicious rate
print(
    "\nOverall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Create a figure with three subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Create a grouped count plot
sns.countplot(
    data=train_df,
    x="device_type",
    hue="is_suspicious",
    order=device_type_target_summary.index,
    hue_order=[0, 1],
    ax=axes[0]
)

axes[0].set_title("Device Type by Target Class")
axes[0].set_xlabel("Device Type")
axes[0].set_ylabel("Number of Transactions")

# Customize legend
handles, labels = axes[0].get_legend_handles_labels()

axes[0].legend(
    handles,
    ["Non-suspicious", "Suspicious"],
    title="Transaction Class"
)

# Create a suspicious rate bar chart
axes[1].bar(
    device_type_target_summary.index,
    device_type_target_summary["Suspicious_Rate"]
)

# Add overall suspicious rate reference line
axes[1].axhline(
    overall_suspicious_rate,
    color="red",
    linestyle="--",
    label="Overall Suspicious Rate"
)

# Add percentage labels
for container in axes[1].containers:
    axes[1].bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

axes[1].set_title("Suspicious Rate by Device Type")
axes[1].set_xlabel("Device Type")
axes[1].set_ylabel("Suspicious Transactions (%)")
axes[1].set_ylim(0, 110)
axes[1].legend()

# Prepare normalized data for stacked bar chart
device_type_stacked = (
    device_type_normalized.reindex(
        device_type_target_summary.index
    )
)

# Rename target columns for visualization
device_type_stacked = device_type_stacked.rename(
    columns={
        0: "Non-suspicious",
        1: "Suspicious"
    }
)

# Create a 100% stacked bar chart
device_type_stacked.plot(
    kind="bar",
    stacked=True,
    ax=axes[2]
)

axes[2].set_title("Target Percentage by Device Type")
axes[2].set_xlabel("Device Type")
axes[2].set_ylabel("Percentage of Transactions")
axes[2].set_ylim(0, 100)
axes[2].tick_params(axis="x", labelrotation=0)
axes[2].legend(title="Transaction Class")

# Add overall figure title
fig.suptitle(
    "Device Type vs Suspicious Activity",
    fontsize=14
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nDevice type vs target analysis completed successfully!")


# Step 9.7: Binary features vs suspicious activity

print("\nStarting binary features vs target analysis...")

# Define binary input features
binary_features = [
    "is_international",
    "previous_suspicious_activity"
]

# Define meaningful labels for binary feature values
binary_feature_labels = {
    "is_international": ["Domestic", "International"],
    "previous_suspicious_activity": ["No", "Yes"]
}

# Define meaningful feature titles
binary_feature_titles = {
    "is_international": "International Transactions",
    "previous_suspicious_activity": "Previous Suspicious Activity"
}

# Create a figure with four subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Analyze each binary feature
for i, feature in enumerate(binary_features):

    print("\nAnalyzing feature:", feature)

    # Create a cross-tabulation
    binary_crosstab = pd.crosstab(
        train_df[feature],
        train_df["is_suspicious"]
    ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)

    print("\nCross-tabulation:")
    print(binary_crosstab)

    # Create percentage-based cross-tabulation
    binary_normalized = pd.crosstab(
        train_df[feature],
        train_df["is_suspicious"],
        normalize="index"
    ) * 100

    print("\nPercentage cross-tabulation:")
    print(binary_normalized.round(2))

    # Calculate suspicious rates
    binary_target_summary = (
        train_df.groupby(feature)["is_suspicious"]
        .agg(
            Total_Transactions="count",
            Suspicious_Transactions="sum",
            Suspicious_Rate="mean"
        )
    )

    # Calculate non-suspicious transaction counts
    binary_target_summary["Non_Suspicious_Transactions"] = (
        binary_target_summary["Total_Transactions"] -
        binary_target_summary["Suspicious_Transactions"]
    )

    # Convert suspicious rates into percentages
    binary_target_summary["Suspicious_Rate"] *= 100

    print("\nBinary feature target summary:")
    print(binary_target_summary.round(2).to_string())

    # Extract suspicious rates for values 0 and 1
    rate_zero = binary_target_summary.loc[0, "Suspicious_Rate"]
    rate_one = binary_target_summary.loc[1, "Suspicious_Rate"]

    # Calculate percentage point difference
    rate_difference = rate_one - rate_zero

    print("\nSuspicious rate comparison:")
    print("Rate for value 0:", round(rate_zero, 2))
    print("Rate for value 1:", round(rate_one, 2))

    print(
        "Rate difference (percentage points):",
        round(rate_difference, 2)
    )

    # Calculate relative risk
    if rate_zero > 0:
        relative_risk = rate_one / rate_zero

        print(
            "Relative risk:",
            round(relative_risk, 4)
        )
    else:
        print("Relative risk: Undefined (zero baseline rate)")

    # Extract values from the contingency table
    a = binary_crosstab.loc[1, 1]
    b = binary_crosstab.loc[1, 0]
    c = binary_crosstab.loc[0, 1]
    d = binary_crosstab.loc[0, 0]

    # Calculate odds ratio
    if b * c > 0:
        odds_ratio = (a * d) / (b * c)

        print(
            "Odds ratio:",
            round(odds_ratio, 4)
        )
    else:
        print("Odds ratio: Undefined or infinite (zero denominator)")

    # Create grouped count plot
    sns.countplot(
        data=train_df,
        x=feature,
        hue="is_suspicious",
        order=[0, 1],
        hue_order=[0, 1],
        ax=axes[i, 0]
    )

    axes[i, 0].set_title(
        binary_feature_titles[feature] + " by Target Class"
    )

    axes[i, 0].set_xlabel(binary_feature_titles[feature])
    axes[i, 0].set_ylabel("Number of Transactions")

    axes[i, 0].set_xticks([0, 1])
    axes[i, 0].set_xticklabels(
        binary_feature_labels[feature]
    )

    # Customize legend
    handles, labels = axes[i, 0].get_legend_handles_labels()

    axes[i, 0].legend(
        handles,
        ["Non-suspicious", "Suspicious"],
        title="Transaction Class"
    )

    # Create suspicious rate bar chart
    axes[i, 1].bar(
        binary_feature_labels[feature],
        binary_target_summary.loc[[0, 1], "Suspicious_Rate"]
    )

    # Add overall suspicious rate reference line
    axes[i, 1].axhline(
        overall_suspicious_rate,
        color="red",
        linestyle="--",
        label="Overall Suspicious Rate"
    )

    # Add percentage labels above bars
    for container in axes[i, 1].containers:
        axes[i, 1].bar_label(
            container,
            fmt="%.2f%%",
            padding=3
        )

    axes[i, 1].set_title(
        "Suspicious Rate: " + binary_feature_titles[feature]
    )

    axes[i, 1].set_xlabel(binary_feature_titles[feature])
    axes[i, 1].set_ylabel("Suspicious Transactions (%)")
    axes[i, 1].set_ylim(0, 110)
    axes[i, 1].legend()

# Display overall training suspicious rate
print(
    "\nOverall training suspicious rate:",
    round(overall_suspicious_rate, 3)
)

# Add overall figure title
fig.suptitle(
    "Binary Features vs Suspicious Activity",
    fontsize=16
)

# Adjust layout
plt.tight_layout()

# Display graphs
plt.show()

print("\nBinary features vs target analysis completed successfully!")


# Step 10: Correlation analysis

print("\nStarting correlation analysis...")

# Select numerical and binary columns
correlation_columns = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h",
    "is_international",
    "previous_suspicious_activity",
    "is_suspicious"
]

# Create a DataFrame for correlation analysis
correlation_df = train_df[correlation_columns].copy()

print("\nCorrelation dataset dimensions:")
print(correlation_df.shape)

# Calculate Pearson correlation matrix
pearson_correlation = correlation_df.corr(
    method="pearson"
)

print("\nPearson correlation matrix:")
print(pearson_correlation.round(4).to_string())

# Calculate Spearman correlation matrix
spearman_correlation = correlation_df.corr(
    method="spearman"
)

print("\nSpearman correlation matrix:")
print(spearman_correlation.round(4).to_string())

# Extract Pearson correlations with target
pearson_target = (
    pearson_correlation["is_suspicious"]
    .drop("is_suspicious")
)

# Extract Spearman correlations with target
spearman_target = (
    spearman_correlation["is_suspicious"]
    .drop("is_suspicious")
)

# Create target correlation summary
target_correlation_summary = pd.DataFrame({
    "Pearson": pearson_target,
    "Spearman": spearman_target
})

# Calculate absolute Pearson correlations
target_correlation_summary["Absolute_Pearson"] = (
    target_correlation_summary["Pearson"].abs()
)

# Sort features by absolute Pearson correlation
target_correlation_summary = (
    target_correlation_summary.sort_values(
        by="Absolute_Pearson",
        ascending=False
    )
)

print("\nFeature-target correlation summary:")
print(target_correlation_summary.round(4).to_string())

# Identify strongest Pearson correlation with target
print(
    "\nStrongest absolute Pearson correlation with target:",
    pearson_target.abs().idxmax()
)

# Identify strongest Spearman correlation with target
print(
    "Strongest absolute Spearman correlation with target:",
    spearman_target.abs().idxmax()
)

# Calculate correlations between input features only
input_correlation = correlation_df.drop(
    columns=["is_suspicious"]
).corr(method="pearson")

# Identify highly correlated input feature pairs
high_correlation_pairs = []

# Compare each unique feature pair
for i in range(len(input_correlation.columns)):

    for j in range(i + 1, len(input_correlation.columns)):

        correlation_value = input_correlation.iloc[i, j]

        if abs(correlation_value) >= 0.8:

            high_correlation_pairs.append({
                "Feature_1": input_correlation.columns[i],
                "Feature_2": input_correlation.columns[j],
                "Correlation": round(correlation_value, 4)
            })

print("\nHighly correlated input feature pairs:")

if high_correlation_pairs:

    print(
        pd.DataFrame(high_correlation_pairs)
        .to_string(index=False)
    )

else:

    print("No input feature pairs with absolute Pearson correlation >= 0.8")

# Create a figure containing two heatmaps
fig, axes = plt.subplots(1, 2, figsize=(20, 9))

# Create Pearson correlation heatmap
sns.heatmap(
    pearson_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    ax=axes[0]
)

axes[0].set_title("Pearson Correlation Heatmap")

# Create Spearman correlation heatmap
sns.heatmap(
    spearman_correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    linewidths=0.5,
    ax=axes[1]
)

axes[1].set_title("Spearman Correlation Heatmap")

# Customize axis labels
for ax in axes:

    ax.tick_params(axis="x", labelrotation=45)
    ax.tick_params(axis="y", labelrotation=0)

# Add overall figure title
fig.suptitle(
    "Correlation Analysis",
    fontsize=16
)

plt.tight_layout()
plt.show()

# Create feature-target correlation comparison
fig, ax = plt.subplots(figsize=(12, 7))

target_correlation_summary[
    ["Pearson", "Spearman"]
].plot(
    kind="barh",
    ax=ax
)

# Display strongest absolute Pearson correlation at top
ax.invert_yaxis()

# Add zero correlation reference line
ax.axvline(
    0,
    color="black",
    linestyle="--"
)

ax.set_title("Feature-Target Correlation Comparison")
ax.set_xlabel("Correlation Coefficient")
ax.set_ylabel("Input Feature")
ax.set_xlim(-1, 1)

ax.legend(title="Correlation Method")

plt.tight_layout()
plt.show()

print("\nCorrelation analysis completed successfully!")


# Step 11: Outlier analysis using the IQR method

print("\nStarting outlier analysis...")

# Define numerical features
outlier_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

# Create an empty list to store outlier results
outlier_results = []

# Create a figure containing four box plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Convert the subplot array into a one-dimensional array
axes = axes.flatten()

# Analyze each numerical feature
for i, feature in enumerate(outlier_features):

    print("\nAnalyzing outliers in:", feature)

    # Calculate first and third quartiles
    q1 = train_df[feature].quantile(0.25)
    q3 = train_df[feature].quantile(0.75)

    # Calculate interquartile range
    iqr = q3 - q1

    # Calculate outlier boundaries
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Identify potential outliers
    outlier_mask = (
        (train_df[feature] < lower_bound) |
        (train_df[feature] > upper_bound)
    )

    # Count potential outliers
    outlier_count = outlier_mask.sum()

    # Count non-outliers
    non_outlier_count = (~outlier_mask).sum()

    # Calculate outlier percentage
    outlier_percentage = (
        outlier_count / len(train_df)
    ) * 100

    # Count lower and upper outliers
    lower_outliers = (
        train_df[feature] < lower_bound
    ).sum()

    upper_outliers = (
        train_df[feature] > upper_bound
    ).sum()

    # Count suspicious transactions among outliers
    suspicious_outliers = train_df.loc[
        outlier_mask, "is_suspicious"
    ].sum()

    # Calculate suspicious rate among outliers
    if outlier_count > 0:

        outlier_suspicious_rate = (
            train_df.loc[
                outlier_mask, "is_suspicious"
            ].mean() * 100
        )

    else:

        outlier_suspicious_rate = np.nan

    # Calculate suspicious rate among non-outliers
    non_outlier_suspicious_rate = (
        train_df.loc[
            ~outlier_mask, "is_suspicious"
        ].mean() * 100
    )

    # Display results
    print("Q1:", round(q1, 4))
    print("Q3:", round(q3, 4))
    print("IQR:", round(iqr, 4))

    print("Lower bound:", round(lower_bound, 4))
    print("Upper bound:", round(upper_bound, 4))

    print("Lower outliers:", lower_outliers)
    print("Upper outliers:", upper_outliers)

    print("Total outliers:", outlier_count)
    print("Non-outliers:", non_outlier_count)

    print(
        "Outlier percentage:",
        round(outlier_percentage, 4)
    )

    print("Suspicious outliers:", suspicious_outliers)

    print(
        "Suspicious rate among outliers:",
        round(outlier_suspicious_rate, 4)
    )

    print(
        "Suspicious rate among non-outliers:",
        round(non_outlier_suspicious_rate, 4)
    )

    # Store results in a dictionary
    outlier_results.append({
        "Feature": feature,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": outlier_percentage,
        "Suspicious_Outliers": suspicious_outliers,
        "Outlier_Suspicious_Rate": outlier_suspicious_rate,
        "Non_Outlier_Suspicious_Rate": non_outlier_suspicious_rate
    })

    # Create a box plot
    sns.boxplot(
        data=train_df,
        x=feature,
        ax=axes[i]
    )

    axes[i].set_title(
        feature.replace("_", " ").title()
    )

    axes[i].set_xlabel(
        feature.replace("_", " ").title()
    )

# Convert collected results into a DataFrame
outlier_summary = pd.DataFrame(outlier_results)

# Display complete outlier summary
print("\nComplete outlier analysis summary:")
print(
    outlier_summary.round(4).to_string(index=False)
)

# Identify the feature with the most outliers
most_outliers_feature = outlier_summary.loc[
    outlier_summary["Outlier_Count"].idxmax(),
    "Feature"
]

print(
    "\nFeature with the most potential outliers:",
    most_outliers_feature
)

# Add overall figure title
fig.suptitle(
    "Numerical Feature Outlier Analysis",
    fontsize=16
)

plt.tight_layout()
plt.show()

# Create outlier percentage comparison chart
fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    outlier_summary["Feature"],
    outlier_summary["Outlier_Percentage"]
)

# Display percentage labels
for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=3
    )

ax.set_title("Potential Outlier Percentage by Feature")
ax.set_xlabel("Outlier Percentage")
ax.set_ylabel("Numerical Feature")

# Add extra space for percentage labels
ax.set_xlim(
    0,
    max(
        1,
        outlier_summary["Outlier_Percentage"].max() * 1.25
    )
)

plt.tight_layout()
plt.show()

print("\nNo observations were removed during outlier analysis.")

print("\nOutlier analysis completed successfully!")


# Step 12: Final EDA findings and dataset integrity checks

print("\nStarting final EDA summary...")

# Define feature categories
numerical_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

categorical_features = [
    "transaction_type",
    "device_type"
]

binary_features = [
    "is_international",
    "previous_suspicious_activity"
]

# Display dataset overview
print("\n========== DATASET OVERVIEW ==========")

print("Total transactions:", len(df))
print("Total dataset columns:", df.shape[1])
print("Total input features:", X.shape[1])
print("Target variable: is_suspicious")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nNumerical features:", numerical_features)
print("Categorical features:", categorical_features)
print("Binary features:", binary_features)

# Display data quality summary
print("\n========== DATA QUALITY ==========")

print("Total missing values:", df.isnull().sum().sum())

print("Total duplicate rows:", df.duplicated().sum())

print(
    "Duplicate transaction IDs:",
    df["transaction_id"].duplicated().sum()
)

# Check duplicate input-feature combinations
duplicate_feature_count = X.duplicated().sum()

duplicate_feature_rows = X.duplicated(
    keep=False
).sum()

print(
    "Repeated input-feature combinations:",
    duplicate_feature_count
)

print(
    "Total rows involved in duplicate feature combinations:",
    duplicate_feature_rows
)

# Check identical feature combinations across datasets
overlapping_feature_combinations = (
    X_train.drop_duplicates()
    .merge(
        X_test.drop_duplicates(),
        on=X.columns.tolist(),
        how="inner"
    )
)

print(
    "Identical feature combinations across train and test:",
    len(overlapping_feature_combinations)
)

# Display class distribution summary
print("\n========== CLASS DISTRIBUTION ==========")

print(class_summary.round(3).to_string())

print(
    "\nClass imbalance ratio:",
    round(imbalance_ratio, 2)
)

print(
    "Training suspicious rate:",
    round(y_train.mean() * 100, 3)
)

# Display numerical skewness summary
print("\n========== NUMERICAL DISTRIBUTIONS ==========")

numerical_skewness = (
    train_df[numerical_features]
    .skew()
    .sort_values(ascending=False)
)

print(numerical_skewness.round(4).to_string())

# Display categorical feature cardinality
print("\n========== CATEGORICAL FEATURES ==========")

for feature in categorical_features:

    print("\nFeature:", feature)

    print(
        "Number of categories:",
        train_df[feature].nunique()
    )

    print(
        "Categories:",
        train_df[feature].unique().tolist()
    )

# Display feature-target correlations
print("\n========== FEATURE-TARGET CORRELATION ==========")

print(
    target_correlation_summary
    .round(4)
    .to_string()
)

# Display outlier summary
print("\n========== OUTLIER SUMMARY ==========")

print(
    outlier_summary[
        [
            "Feature",
            "Outlier_Count",
            "Outlier_Percentage",
            "Outlier_Suspicious_Rate"
        ]
    ].round(4).to_string(index=False)
)

# Calculate suspicious outlier percentage
amount_outlier_result = outlier_summary.loc[
    outlier_summary["Feature"] == "transaction_amount"
].iloc[0]

suspicious_outliers_percentage = (
    amount_outlier_result["Suspicious_Outliers"]
    / y_train.sum()
) * 100

print(
    "\nPercentage of suspicious training records "
    "identified as transaction amount outliers:",
    round(suspicious_outliers_percentage, 4)
)

# Create preliminary preprocessing plan
preprocessing_plan = pd.DataFrame([
    {
        "Component": "Missing values",
        "Decision": "No imputation currently required"
    },
    {
        "Component": "Transaction ID",
        "Decision": "Exclude from model inputs"
    },
    {
        "Component": "Categorical features",
        "Decision": "Use one-hot encoding"
    },
    {
        "Component": "Binary features",
        "Decision": "Retain original 0 and 1 values"
    },
    {
        "Component": "Numerical features",
        "Decision": "Evaluate model-specific scaling"
    },
    {
        "Component": "Transaction amount outliers",
        "Decision": "Retain valid observations"
    },
    {
        "Component": "Transaction amount skewness",
        "Decision": "Evaluate log transformation"
    },
    {
        "Component": "Class imbalance",
        "Decision": "Train baseline before resampling"
    },
    {
        "Component": "Feature selection",
        "Decision": "Evaluate before removing features"
    },
    {
        "Component": "Target leakage",
        "Decision": "Investigate feature provenance"
    }
])

print("\n========== PRELIMINARY PREPROCESSING PLAN ==========")

print(preprocessing_plan.to_string(index=False))

# Document potential dataset limitations
print("\n========== DATASET LIMITATIONS ==========")

print("1. Original label-generation process is unverified.")

print("2. Location risk score shows a threshold-like relationship.")

print("3. Previous suspicious activity shows a strong target association.")

print("4. Transaction amount may contain a label-generation threshold.")

print("5. Account identifiers and transaction timestamps are unavailable.")

print("6. Real-world fraud detection performance is not established.")

# Verify dataset integrity
assert len(X_train) + len(X_test) == len(X), \
    "Train-test record count mismatch"

assert len(X_train.index.intersection(X_test.index)) == 0, \
    "Overlapping train-test row indices detected"

assert X_train.columns.tolist() == X_test.columns.tolist(), \
    "Training and testing feature mismatch"

assert "is_suspicious" not in X.columns, \
    "Target variable found in input features"

assert "transaction_id" not in X.columns, \
    "Transaction ID found in input features"

print("\nBasic dataset integrity assertions passed!")

if duplicate_feature_count == 0:

    print("No duplicate input-feature combinations detected.")

else:

    print("Duplicate input-feature combinations require investigation.")

if len(overlapping_feature_combinations) == 0:

    print("No identical feature combinations across train and test.")

else:

    print("Warning: Identical features across train and test require review.")

print("\nFinal EDA summary completed successfully!")

print("\nPhase 3: Exploratory Data Analysis completed!")


# Phase 4: Data Cleaning and Dataset Integrity Investigation

print("\nStarting Phase 4...")

# Step 1: Investigate possible label-generation rules

print("\nStarting rule-based label investigation...")

# Define hypothetical rules
candidate_rules = {
    "High transaction amount":
        train_df["transaction_amount"] > 10000,

    "High location risk":
        train_df["location_risk_score"] > 0.8,

    "Previous suspicious activity":
        train_df["previous_suspicious_activity"] == 1
}

# Create an empty list to store results
rule_results = []

# Analyze each candidate rule
for rule_name, rule_mask in candidate_rules.items():

    # Count transactions satisfying the rule
    total_matching = rule_mask.sum()

    # Count suspicious transactions satisfying the rule
    suspicious_matching = train_df.loc[
        rule_mask, "is_suspicious"
    ].sum()

    # Count non-suspicious transactions satisfying the rule
    non_suspicious_matching = (
        total_matching - suspicious_matching
    )

    # Calculate suspicious rate
    if total_matching > 0:

        suspicious_rate = (
            suspicious_matching / total_matching
        ) * 100

    else:

        suspicious_rate = np.nan

    # Calculate percentage of suspicious records covered
    suspicious_coverage = (
        suspicious_matching / y_train.sum()
    ) * 100

    # Store rule results
    rule_results.append({
        "Rule": rule_name,
        "Matching_Transactions": total_matching,
        "Suspicious": suspicious_matching,
        "Non_Suspicious": non_suspicious_matching,
        "Suspicious_Rate": suspicious_rate,
        "Suspicious_Coverage": suspicious_coverage
    })

# Convert results into a DataFrame
rule_summary = pd.DataFrame(rule_results)

print("\nIndividual rule investigation summary:")

print(
    rule_summary.round(4).to_string(index=False)
)

print("\nRule-based label investigation completed successfully!")


# Step 2: Evaluate combined rule-based baseline

print("\nStarting combined rule-based baseline evaluation...")

# Retrieve individual rule masks
amount_rule = candidate_rules["High transaction amount"]

risk_rule = candidate_rules["High location risk"]

history_rule = candidate_rules["Previous suspicious activity"]

# Combine rules using logical OR
combined_rule = (
    amount_rule |
    risk_rule |
    history_rule
)

# Convert Boolean values into binary predictions
rule_predictions = combined_rule.astype(int)

# Display prediction distribution
print("\nRule-based prediction distribution:")

print(rule_predictions.value_counts().sort_index())

# Calculate number of matching rules per transaction
rule_match_count = (
    amount_rule.astype(int) +
    risk_rule.astype(int) +
    history_rule.astype(int)
)

print("\nNumber of rules matched per transaction:")

print(rule_match_count.value_counts().sort_index())

# Calculate evaluation metrics
rule_accuracy = accuracy_score(
    y_train, rule_predictions
)

rule_precision = precision_score(
    y_train, rule_predictions,
    zero_division=0
)

rule_recall = recall_score(
    y_train, rule_predictions,
    zero_division=0
)

rule_f1 = f1_score(
    y_train, rule_predictions,
    zero_division=0
)

# Display evaluation metrics
print("\nCombined rule-based baseline metrics:")

print("Accuracy:", round(rule_accuracy * 100, 4), "%")

print("Precision:", round(rule_precision * 100, 4), "%")

print("Recall:", round(rule_recall * 100, 4), "%")

print("F1-score:", round(rule_f1 * 100, 4), "%")

# Generate confusion matrix
rule_cm = confusion_matrix(
    y_train,
    rule_predictions,
    labels=[0, 1]
)

print("\nRule-based confusion matrix:")

print(rule_cm)

# Extract individual confusion matrix values
tn, fp, fn, tp = rule_cm.ravel()

print("\nConfusion matrix components:")

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Display classification report
print("\nRule-based classification report:")

print(
    classification_report(
        y_train,
        rule_predictions,
        labels=[0, 1],
        target_names=[
            "Non-suspicious",
            "Suspicious"
        ],
        digits=4,
        zero_division=0
    )
)

# Identify incorrect predictions
incorrect_rule_predictions = train_df.loc[
    rule_predictions != y_train
]

print("\nNumber of incorrect rule predictions:")

print(len(incorrect_rule_predictions))

print("\nFirst 10 incorrectly classified transactions:")

print(
    incorrect_rule_predictions.head(10).to_string()
)

# Compare with majority-class baseline
majority_accuracy = (y_train == 0).mean()

print("\nMajority-class baseline accuracy:")

print(round(majority_accuracy * 100, 4), "%")

print("\nAccuracy improvement over majority baseline:")

print(
    round(
        (rule_accuracy - majority_accuracy) * 100,
        4
    ),
    "percentage points"
)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    rule_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Non-suspicious",
        "Suspicious"
    ],
    yticklabels=[
        "Non-suspicious",
        "Suspicious"
    ]
)

plt.title("Combined Rule-Based Baseline Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.tight_layout()

plt.show()

print("\nCombined rule-based baseline evaluation completed successfully!")

# Restore terminal output
if QUIET_MODE:
    sys.stdout.close()
    sys.stdout = original_stdout

# Short verification summary
print("\n========== VERIFICATION SUMMARY ==========")

print("Accuracy:", round(rule_accuracy * 100, 4))
print("Precision:", round(rule_precision * 100, 4))
print("Recall:", round(rule_recall * 100, 4))
print("F1-score:", round(rule_f1 * 100, 4))

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("Incorrect predictions:", len(incorrect_rule_predictions))

print("\nExecution completed successfully!")


# Step 3: Rule prediction error analysis

print("\n========== RULE ERROR ANALYSIS ==========")

# Identify false negative predictions
false_negative_mask = (
    (y_train == 1) &
    (rule_predictions == 0)
)

false_negative_records = train_df.loc[
    false_negative_mask
].copy()

print("Total false negatives:",
      len(false_negative_records))

# Analyze missed transactions
print("Minimum missed transaction amount:",
      false_negative_records["transaction_amount"].min())

print("Maximum missed transaction amount:",
      false_negative_records["transaction_amount"].max())

print("International missed transactions:",
      false_negative_records["is_international"].sum())

# Investigate the fourth candidate rule
international_amount_rule = (
    (X_train["transaction_amount"] > 5000) &
    (X_train["is_international"] == 1)
)

# Identify transactions newly captured by the fourth rule
newly_flagged_mask = (
    international_amount_rule &
    ~combined_rule
)

newly_flagged_count = newly_flagged_mask.sum()

new_true_positives = (
    newly_flagged_mask &
    (y_train == 1)
).sum()

new_false_positives = (
    newly_flagged_mask &
    (y_train == 0)
).sum()

print("\nFourth candidate rule results:")

print("Newly flagged transactions:",
      newly_flagged_count)

print("Recovered suspicious transactions:",
      new_true_positives)

print("New false positives:",
      new_false_positives)

# Combine all four candidate rules
extended_rule = (
    combined_rule |
    international_amount_rule
)

extended_predictions = extended_rule.astype(int)

# Evaluate extended rule
extended_accuracy = accuracy_score(
    y_train, extended_predictions
)

extended_precision = precision_score(
    y_train, extended_predictions,
    zero_division=0
)

extended_recall = recall_score(
    y_train, extended_predictions,
    zero_division=0
)

extended_f1 = f1_score(
    y_train, extended_predictions,
    zero_division=0
)

extended_cm = confusion_matrix(
    y_train,
    extended_predictions,
    labels=[0, 1]
)

ext_tn, ext_fp, ext_fn, ext_tp = extended_cm.ravel()

# Short verification summary
print("\n========== EXTENDED RULE SUMMARY ==========")

print("Accuracy:", round(extended_accuracy * 100, 4))
print("Precision:", round(extended_precision * 100, 4))
print("Recall:", round(extended_recall * 100, 4))
print("F1-score:", round(extended_f1 * 100, 4))

print("True Negatives:", ext_tn)
print("False Positives:", ext_fp)
print("False Negatives:", ext_fn)
print("True Positives:", ext_tp)

print("\nRule prediction error analysis completed successfully!")


# Step 4: Target leakage investigation

# Define feature provenance and availability concerns
leakage_audit = pd.DataFrame([
    {
        "Feature": "account_age_days",
        "Concern": "Low",
        "Reason": "Account age should be available at transaction time"
    },
    {
        "Feature": "transaction_amount",
        "Concern": "Low",
        "Reason": "Amount is known when the transaction occurs"
    },
    {
        "Feature": "transaction_type",
        "Concern": "Low",
        "Reason": "Transaction type should be available at prediction time"
    },
    {
        "Feature": "device_type",
        "Concern": "Low",
        "Reason": "Device information should be available at prediction time"
    },
    {
        "Feature": "location_risk_score",
        "Concern": "Requires verification",
        "Reason": "Risk score calculation process is unknown"
    },
    {
        "Feature": "num_transactions_last_24h",
        "Concern": "Requires verification",
        "Reason": "Must not include future transactions"
    },
    {
        "Feature": "is_international",
        "Concern": "Low",
        "Reason": "International status should be known at transaction time"
    },
    {
        "Feature": "previous_suspicious_activity",
        "Concern": "Requires verification",
        "Reason": "Must contain only historical information"
    }
])

# Check for direct target inclusion
target_in_features = "is_suspicious" in X_train.columns

# Check for transaction identifier inclusion
id_in_features = "transaction_id" in X_train.columns

# Check for index overlap
train_test_overlap = len(
    X_train.index.intersection(X_test.index)
)

# Verify that all input features are covered by the audit
audit_complete = (
    set(leakage_audit["Feature"]) ==
    set(X_train.columns)
)

# Count features requiring verification
features_requiring_verification = (
    leakage_audit["Concern"] == "Requires verification"
).sum()

# Perform structural integrity assertions
assert not target_in_features, "Target leakage detected"

assert not id_in_features, "Transaction ID included"

assert train_test_overlap == 0, "Train-test overlap detected"

assert audit_complete, "Feature audit is incomplete"

# Display short verification summary
print("\n========== LEAKAGE AUDIT SUMMARY ==========")

print("Total features audited:", len(leakage_audit))

print("Target included in inputs:", target_in_features)

print("Transaction ID included:", id_in_features)

print("Train-test index overlap:", train_test_overlap)

print("Feature audit complete:", audit_complete)

print("Features requiring provenance verification:",
      features_requiring_verification)

print("Four-rule training accuracy:",
      round(extended_accuracy * 100, 4))

print("Original label-generation process: Unverified")

print("Real-world generalization: Not established")

print("Structural integrity checks: Passed")

print("\nPreliminary target leakage audit completed successfully!")


# Step 5: Final data cleaning decisions

# Create a separate cleaned dataset
cleaned_df = df.copy()

# Validate numerical feature ranges
valid_amounts = (
    cleaned_df["transaction_amount"] > 0
).all()

valid_account_age = (
    cleaned_df["account_age_days"] >= 0
).all()

valid_location_risk = (
    cleaned_df["location_risk_score"].between(0, 1)
).all()

valid_transaction_frequency = (
    cleaned_df["num_transactions_last_24h"] >= 0
).all()

# Validate binary columns
binary_columns = [
    "is_international",
    "previous_suspicious_activity",
    "is_suspicious"
]

valid_binary_columns = (
    cleaned_df[binary_columns].isin([0, 1])
    .all()
    .all()
)

# Calculate final data quality statistics
final_missing_values = cleaned_df.isnull().sum().sum()

final_duplicate_rows = cleaned_df.duplicated().sum()

final_duplicate_ids = (
    cleaned_df["transaction_id"].duplicated().sum()
)

# Calculate number of removed records
records_removed = len(df) - len(cleaned_df)

# Perform final validation
assert valid_amounts, "Invalid transaction amounts"

assert valid_account_age, "Invalid account age"

assert valid_location_risk, "Invalid location risk scores"

assert valid_transaction_frequency, "Invalid transaction frequency"

assert valid_binary_columns, "Invalid binary values"

assert final_missing_values == 0, "Missing values detected"

assert final_duplicate_rows == 0, "Duplicate rows detected"

assert final_duplicate_ids == 0, "Duplicate transaction IDs detected"

# Verify that the original dataset remains unchanged
assert cleaned_df.equals(df), "Unexpected dataset modification"

# Display short verification summary
print("\n========== FINAL DATA CLEANING SUMMARY ==========")

print("Original records:", len(df))

print("Cleaned records:", len(cleaned_df))

print("Records removed:", records_removed)

print("Missing values:", final_missing_values)

print("Duplicate rows:", final_duplicate_rows)

print("Duplicate transaction IDs:", final_duplicate_ids)

print("Valid transaction amounts:", valid_amounts)

print("Valid account ages:", valid_account_age)

print("Valid location risk scores:", valid_location_risk)

print("Valid transaction frequencies:",
      valid_transaction_frequency)

print("Valid binary columns:", valid_binary_columns)

print("Potential amount outliers: Retained")

print("Class resampling: Not performed")

print("Original dataset preserved:", cleaned_df.equals(df))

print("Dataset provenance: Verification pending")

print("\nAll final data quality checks passed!")

print("\nPhase 4: Data Cleaning and Integrity Investigation completed successfully!")


# Phase 6: Data Preprocessing

print("\nStarting Phase 6: Data Preprocessing...")

# Step 1: Identify feature categories

# Numerical features
numerical_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

# Categorical features
categorical_features = [
    "transaction_type",
    "device_type"
]

# Binary features
binary_features = [
    "is_international",
    "previous_suspicious_activity"
]

# Combine all feature categories
all_preprocessing_features = (
    numerical_features +
    categorical_features +
    binary_features
)

# Verify that all input features are included
feature_coverage_valid = (
    set(all_preprocessing_features) ==
    set(X_train.columns)
)

# Check for repeated feature names
duplicate_feature_names = (
    len(all_preprocessing_features) -
    len(set(all_preprocessing_features))
)

# Validate training and testing column consistency
column_consistency = (
    X_train.columns.tolist() ==
    X_test.columns.tolist()
)

# Validate numerical data types
numerical_types_valid = all(
    pd.api.types.is_numeric_dtype(X_train[column])
    for column in numerical_features
)

# Validate binary feature values
binary_values_valid = (
    X_train[binary_features]
    .isin([0, 1])
    .all()
    .all()
)

# Validate that all features are assigned correctly
assert feature_coverage_valid, "Feature coverage mismatch"

assert duplicate_feature_names == 0, "Duplicate feature names"

assert column_consistency, "Train-test column mismatch"

assert numerical_types_valid, "Invalid numerical data types"

assert binary_values_valid, "Invalid binary values"

# Display short verification summary
print("\n========== PREPROCESSING STEP 1 SUMMARY ==========")

print("Numerical features:", len(numerical_features))

print("Categorical features:", len(categorical_features))

print("Binary features:", len(binary_features))

print("Total assigned features:",
      len(all_preprocessing_features))

print("Feature coverage valid:", feature_coverage_valid)

print("Duplicate feature names:", duplicate_feature_names)

print("Train-test column consistency:", column_consistency)

print("Numerical data types valid:", numerical_types_valid)

print("Binary values valid:", binary_values_valid)

print("Training dimensions:", X_train.shape)

print("Testing dimensions:", X_test.shape)

print("Transformations applied: None")

print("\nPreprocessing feature identification completed successfully!")


# Step 2: Categorical encoding investigation

print("\n========== CATEGORICAL ENCODING SUMMARY ==========")

# Store categorical feature information
categorical_encoding_info = []

# Analyze each categorical feature using training data
for feature in categorical_features:

    unique_categories = sorted(
        X_train[feature].unique().tolist()
    )

    category_count = X_train[feature].nunique()

    missing_count = X_train[feature].isnull().sum()

    # Store feature information
    categorical_encoding_info.append({
        "Feature": feature,
        "Unique_Categories": category_count,
        "Missing_Values": missing_count,
        "Encoding_Method": "One-Hot Encoding"
    })

    print("\nFeature:", feature)

    print("Categories:", unique_categories)

    print("Number of categories:", category_count)

    print("Missing values:", missing_count)

# Convert collected information into a DataFrame
categorical_encoding_summary = pd.DataFrame(
    categorical_encoding_info
)

# Calculate expected encoded categorical columns
expected_encoded_columns = (
    categorical_encoding_summary[
        "Unique_Categories"
    ].sum()
)

# Calculate expected total feature count
expected_total_features = (
    len(numerical_features) +
    expected_encoded_columns +
    len(binary_features)
)

# Validate categorical features
assert (
    categorical_encoding_summary["Missing_Values"] == 0
).all(), "Missing categorical values detected"

# Display final summary
print("\nEncoding plan:")

print(categorical_encoding_summary.to_string(index=False))

print("\nOriginal input features:",
      X_train.shape[1])

print("Original categorical features:",
      len(categorical_features))

print("Expected one-hot encoded columns:",
      expected_encoded_columns)

print("Expected total features:",
      expected_total_features)

print("Encoding method: One-Hot Encoding")

print("Drop categories: No")

print("Encoder fitted: No")

print("\nCategorical encoding investigation completed successfully!")

# Step 3: One-hot encoding implementation

# Initialize the one-hot encoder
one_hot_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    drop=None,
    dtype=np.int64
)

# Fit and transform training categorical features
encoded_train_categories = one_hot_encoder.fit_transform(
    X_train[categorical_features]
)

# Retrieve encoded feature names
encoded_feature_names = (
    one_hot_encoder.get_feature_names_out(
        categorical_features
    )
)

# Convert encoded training data into a DataFrame
encoded_train_df = pd.DataFrame(
    encoded_train_categories,
    columns=encoded_feature_names,
    index=X_train.index
)

# Validate encoded dimensions
encoded_dimensions_valid = (
    encoded_train_df.shape ==
    (len(X_train), expected_encoded_columns)
)

# Validate encoded binary values
encoded_values_valid = (
    encoded_train_df.isin([0, 1])
    .all()
    .all()
)

# Verify that row indices are preserved
encoded_indices_valid = (
    encoded_train_df.index.equals(X_train.index)
)

# Each training record should have exactly
# one active category per categorical feature
active_categories_valid = (
    encoded_train_df.sum(axis=1) ==
    len(categorical_features)
).all()

# Combine numerical, encoded and binary features
X_train_encoded = pd.concat(
    [
        X_train[numerical_features],
        encoded_train_df,
        X_train[binary_features]
    ],
    axis=1
)

# Validate combined training dimensions
combined_dimensions_valid = (
    X_train_encoded.shape ==
    (len(X_train), expected_total_features)
)

# Check for missing values after concatenation
encoded_missing_values = (
    X_train_encoded.isnull().sum().sum()
)

# Validate numerical data types
all_encoded_features_numeric = all(
    pd.api.types.is_numeric_dtype(
        X_train_encoded[column]
    )
    for column in X_train_encoded.columns
)

# Perform validation assertions
assert encoded_dimensions_valid
assert encoded_values_valid
assert encoded_indices_valid
assert active_categories_valid
assert combined_dimensions_valid
assert encoded_missing_values == 0
assert all_encoded_features_numeric

# Display short verification summary
print("\n========== ONE-HOT ENCODING SUMMARY ==========")

print("Original training dimensions:", X_train.shape)

print("Encoded categorical dimensions:",
      encoded_train_df.shape)

print("Combined training dimensions:",
      X_train_encoded.shape)

print("Encoded feature names:",
      encoded_feature_names.tolist())

print("Encoded dimensions valid:",
      encoded_dimensions_valid)

print("Encoded binary values valid:",
      encoded_values_valid)

print("Row indices preserved:",
      encoded_indices_valid)

print("Active categories per row valid:",
      active_categories_valid)

print("Combined dimensions valid:",
      combined_dimensions_valid)

print("Missing values after encoding:",
      encoded_missing_values)

print("All input features numerical:",
      all_encoded_features_numeric)

print("Encoder fitted on: Training data only")

print("Testing data transformed: No")

print("\nOne-hot encoding implementation completed successfully!")


# Step 4: Feature scaling investigation

print("\n========== FEATURE SCALING INVESTIGATION ==========")

# Select numerical training features
numerical_train_df = X_train[numerical_features].copy()

# Calculate numerical feature statistics
scaling_summary = pd.DataFrame({
    "Minimum": numerical_train_df.min(),
    "Maximum": numerical_train_df.max(),
    "Mean": numerical_train_df.mean(),
    "Median": numerical_train_df.median(),
    "Std": numerical_train_df.std(),
    "Skewness": numerical_train_df.skew()
})

# Calculate feature ranges
scaling_summary["Range"] = (
    scaling_summary["Maximum"] -
    scaling_summary["Minimum"]
)

# Calculate first and third quartiles
scaling_summary["Q1"] = (
    numerical_train_df.quantile(0.25)
)

scaling_summary["Q3"] = (
    numerical_train_df.quantile(0.75)
)

# Calculate interquartile range
scaling_summary["IQR"] = (
    scaling_summary["Q3"] -
    scaling_summary["Q1"]
)

# Identify largest and smallest feature ranges
largest_range_feature = (
    scaling_summary["Range"].idxmax()
)

smallest_range_feature = (
    scaling_summary["Range"].idxmin()
)

# Calculate ratio between feature ranges
range_ratio = (
    scaling_summary["Range"].max() /
    scaling_summary["Range"].min()
)

# Check for constant numerical features
constant_features = (
    scaling_summary["Range"] == 0
).sum()

# Check for missing numerical values
numerical_missing_values = (
    numerical_train_df.isnull().sum().sum()
)

# Validate numerical feature statistics
assert numerical_missing_values == 0
assert constant_features == 0

# Display numerical scaling summary
print("\nNumerical feature statistics:")

print(scaling_summary.round(4).to_string())

print("\nLargest range feature:",
      largest_range_feature)

print("Largest feature range:",
      round(scaling_summary["Range"].max(), 4))

print("Smallest range feature:",
      smallest_range_feature)

print("Smallest feature range:",
      round(scaling_summary["Range"].min(), 4))

print("Largest-to-smallest range ratio:",
      round(range_ratio, 4))

print("Constant numerical features:",
      constant_features)

print("Missing numerical values:",
      numerical_missing_values)

print("\nScaling plan:")

print("Numerical features: Evaluate scaling")

print("One-hot encoded features: Retain 0 and 1")

print("Binary features: Retain 0 and 1")

print("Scaling techniques: Standard, MinMax, Robust")

print("Statistics calculated from: Training data only")

print("Scaler fitted: No")

print("Testing data transformed: No")

print("\nFeature scaling investigation completed successfully!")


# Step 5: StandardScaler implementation

# Initialize StandardScaler
standard_scaler = StandardScaler()

# Fit and transform numerical training features
standard_scaled_train = standard_scaler.fit_transform(
    X_train[numerical_features]
)

# Convert scaled numerical data into a DataFrame
standard_scaled_train_df = pd.DataFrame(
    standard_scaled_train,
    columns=numerical_features,
    index=X_train.index
)

# Retrieve learned scaling parameters
standard_scaler_parameters = pd.DataFrame({
    "Feature": numerical_features,
    "Learned_Mean": standard_scaler.mean_,
    "Learned_Variance": standard_scaler.var_,
    "Learned_Scale": standard_scaler.scale_
})

# Compare statistics before and after scaling
standard_scaling_comparison = pd.DataFrame({
    "Original_Mean": X_train[numerical_features].mean(),
    "Scaled_Mean": standard_scaled_train_df.mean(),
    "Original_Std": X_train[numerical_features].std(ddof=0),
    "Scaled_Std": standard_scaled_train_df.std(ddof=0),
    "Original_Skewness": X_train[numerical_features].skew(),
    "Scaled_Skewness": standard_scaled_train_df.skew()
})

# Combine scaled numerical, encoded categorical
# and original binary features
X_train_standard_scaled = pd.concat(
    [
        standard_scaled_train_df,
        encoded_train_df,
        X_train[binary_features]
    ],
    axis=1
)

# Validate scaled numerical dimensions
standard_dimensions_valid = (
    standard_scaled_train_df.shape ==
    (len(X_train), len(numerical_features))
)

# Validate approximately zero means
standard_means_valid = np.allclose(
    standard_scaled_train_df.mean(),
    0,
    atol=1e-8
)

# Validate approximately unit standard deviations
standard_std_valid = np.allclose(
    standard_scaled_train_df.std(ddof=0),
    1,
    atol=1e-8
)

# Verify that skewness remains unchanged
standard_skewness_valid = np.allclose(
    X_train[numerical_features].skew(),
    standard_scaled_train_df.skew(),
    atol=1e-8
)

# Verify row indices
standard_indices_valid = (
    standard_scaled_train_df.index.equals(
        X_train.index
    )
)

# Validate combined feature dimensions
standard_combined_dimensions_valid = (
    X_train_standard_scaled.shape ==
    (len(X_train), expected_total_features)
)

# Verify categorical features remain unchanged
standard_categorical_unchanged = (
    X_train_standard_scaled[encoded_feature_names]
    .equals(encoded_train_df)
)

# Verify binary features remain unchanged
standard_binary_unchanged = (
    X_train_standard_scaled[binary_features]
    .equals(X_train[binary_features])
)

# Check for missing values
standard_missing_values = (
    X_train_standard_scaled.isnull().sum().sum()
)

# Check for infinite values
standard_finite_values = np.isfinite(
    X_train_standard_scaled.to_numpy()
).all()

# Perform validation assertions
assert standard_dimensions_valid
assert standard_means_valid
assert standard_std_valid
assert standard_skewness_valid
assert standard_indices_valid
assert standard_combined_dimensions_valid
assert standard_categorical_unchanged
assert standard_binary_unchanged
assert standard_missing_values == 0
assert standard_finite_values

# Display verification summary
print("\n========== STANDARD SCALER SUMMARY ==========")

print("\nLearned scaler parameters:")

print(
    standard_scaler_parameters.round(4)
    .to_string(index=False)
)

print("\nBefore and after scaling comparison:")

print(
    standard_scaling_comparison.round(6)
    .to_string()
)

print("\nOriginal numerical dimensions:",
      X_train[numerical_features].shape)

print("Scaled numerical dimensions:",
      standard_scaled_train_df.shape)

print("Combined training dimensions:",
      X_train_standard_scaled.shape)

print("Scaled dimensions valid:",
      standard_dimensions_valid)

print("Approximately zero means:",
      standard_means_valid)

print("Approximately unit standard deviations:",
      standard_std_valid)

print("Skewness preserved:",
      standard_skewness_valid)

print("Row indices preserved:",
      standard_indices_valid)

print("Combined dimensions valid:",
      standard_combined_dimensions_valid)

print("Categorical features unchanged:",
      standard_categorical_unchanged)

print("Binary features unchanged:",
      standard_binary_unchanged)

print("Missing values:",
      standard_missing_values)

print("All values finite:",
      standard_finite_values)

print("Scaler fitted on: Training data only")

print("Testing data transformed: No")

print("\nStandardScaler implementation completed successfully!")


# Step 6: MinMaxScaler implementation

# Initialize MinMaxScaler
minmax_scaler = MinMaxScaler(
    feature_range=(0, 1)
)

# Fit and transform numerical training features
minmax_scaled_train = minmax_scaler.fit_transform(
    X_train[numerical_features]
)

# Convert scaled data into a DataFrame
minmax_scaled_train_df = pd.DataFrame(
    minmax_scaled_train,
    columns=numerical_features,
    index=X_train.index
)

# Retrieve learned scaler parameters
minmax_scaler_parameters = pd.DataFrame({
    "Feature": numerical_features,
    "Learned_Minimum": minmax_scaler.data_min_,
    "Learned_Maximum": minmax_scaler.data_max_,
    "Learned_Range": minmax_scaler.data_range_,
    "Learned_Scale": minmax_scaler.scale_
})

# Compare original and scaled statistics
minmax_scaling_comparison = pd.DataFrame({
    "Original_Min": X_train[numerical_features].min(),
    "Original_Max": X_train[numerical_features].max(),
    "Scaled_Min": minmax_scaled_train_df.min(),
    "Scaled_Max": minmax_scaled_train_df.max(),
    "Scaled_Mean": minmax_scaled_train_df.mean(),
    "Scaled_Std": minmax_scaled_train_df.std(ddof=0),
    "Original_Skewness": X_train[numerical_features].skew(),
    "Scaled_Skewness": minmax_scaled_train_df.skew()
})

# Combine scaled numerical, encoded categorical
# and original binary features
X_train_minmax_scaled = pd.concat(
    [
        minmax_scaled_train_df,
        encoded_train_df,
        X_train[binary_features]
    ],
    axis=1
)

# Validate scaled numerical dimensions
minmax_dimensions_valid = (
    minmax_scaled_train_df.shape ==
    (len(X_train), len(numerical_features))
)

# Verify minimum values are approximately zero
minmax_minimum_valid = np.allclose(
    minmax_scaled_train_df.min(),
    0,
    atol=1e-8
)

# Verify maximum values are approximately one
minmax_maximum_valid = np.allclose(
    minmax_scaled_train_df.max(),
    1,
    atol=1e-8
)

# Validate all scaled training values
# Allow small floating-point differences
minmax_range_valid = (
    (minmax_scaled_train_df >= -1e-8) &
    (minmax_scaled_train_df <= 1 + 1e-8)
).all().all()

# Verify skewness is preserved
minmax_skewness_valid = np.allclose(
    X_train[numerical_features].skew(),
    minmax_scaled_train_df.skew(),
    atol=1e-8
)

# Verify location risk score remains unchanged
minmax_risk_unchanged = np.allclose(
    X_train["location_risk_score"],
    minmax_scaled_train_df["location_risk_score"],
    atol=1e-8
)

# Verify row indices
minmax_indices_valid = (
    minmax_scaled_train_df.index.equals(
        X_train.index
    )
)

# Validate combined training dimensions
minmax_combined_dimensions_valid = (
    X_train_minmax_scaled.shape ==
    (len(X_train), expected_total_features)
)

# Verify encoded categorical features
minmax_categorical_unchanged = (
    X_train_minmax_scaled[encoded_feature_names]
    .equals(encoded_train_df)
)

# Verify original binary features
minmax_binary_unchanged = (
    X_train_minmax_scaled[binary_features]
    .equals(X_train[binary_features])
)

# Check for missing values
minmax_missing_values = (
    X_train_minmax_scaled.isnull().sum().sum()
)

# Check for infinite values
minmax_finite_values = np.isfinite(
    X_train_minmax_scaled.to_numpy()
).all()

# Perform validation assertions
assert minmax_dimensions_valid
assert minmax_minimum_valid
assert minmax_maximum_valid
assert minmax_range_valid
assert minmax_skewness_valid
assert minmax_risk_unchanged
assert minmax_indices_valid
assert minmax_combined_dimensions_valid
assert minmax_categorical_unchanged
assert minmax_binary_unchanged
assert minmax_missing_values == 0
assert minmax_finite_values

# Display verification summary
print("\n========== MINMAX SCALER SUMMARY ==========")

print("\nLearned scaler parameters:")

print(
    minmax_scaler_parameters.round(6)
    .to_string(index=False)
)

print("\nBefore and after scaling comparison:")

print(
    minmax_scaling_comparison.round(6)
    .to_string()
)

print("\nOriginal numerical dimensions:",
      X_train[numerical_features].shape)

print("Scaled numerical dimensions:",
      minmax_scaled_train_df.shape)

print("Combined training dimensions:",
      X_train_minmax_scaled.shape)

print("Scaled dimensions valid:",
      minmax_dimensions_valid)

print("Minimum values approximately zero:",
      minmax_minimum_valid)

print("Maximum values approximately one:",
      minmax_maximum_valid)

print("All scaled values within range:",
      minmax_range_valid)

print("Skewness preserved:",
      minmax_skewness_valid)

print("Location risk score unchanged:",
      minmax_risk_unchanged)

print("Row indices preserved:",
      minmax_indices_valid)

print("Combined dimensions valid:",
      minmax_combined_dimensions_valid)

print("Categorical features unchanged:",
      minmax_categorical_unchanged)

print("Binary features unchanged:",
      minmax_binary_unchanged)

print("Missing values:",
      minmax_missing_values)

print("All values finite:",
      minmax_finite_values)

print("Scaler fitted on: Training data only")

print("Testing data transformed: No")

print("\nMinMaxScaler implementation completed successfully!")


# Step 7: RobustScaler implementation

# Initialize RobustScaler
robust_scaler = RobustScaler(
    with_centering=True,
    with_scaling=True,
    quantile_range=(25.0, 75.0),
    unit_variance=False
)

# Fit and transform numerical training features
robust_scaled_train = robust_scaler.fit_transform(
    X_train[numerical_features]
)

# Convert scaled numerical data into a DataFrame
robust_scaled_train_df = pd.DataFrame(
    robust_scaled_train,
    columns=numerical_features,
    index=X_train.index
)

# Retrieve learned scaler parameters
robust_scaler_parameters = pd.DataFrame({
    "Feature": numerical_features,
    "Learned_Median": robust_scaler.center_,
    "Learned_IQR": robust_scaler.scale_
})

# Calculate original numerical feature IQR
original_iqr = (
    X_train[numerical_features].quantile(0.75) -
    X_train[numerical_features].quantile(0.25)
)

# Calculate scaled numerical feature IQR
robust_scaled_iqr = (
    robust_scaled_train_df.quantile(0.75) -
    robust_scaled_train_df.quantile(0.25)
)

# Compare original and scaled statistics
robust_scaling_comparison = pd.DataFrame({
    "Original_Median": X_train[numerical_features].median(),
    "Scaled_Median": robust_scaled_train_df.median(),
    "Original_IQR": original_iqr,
    "Scaled_IQR": robust_scaled_iqr,
    "Scaled_Min": robust_scaled_train_df.min(),
    "Scaled_Max": robust_scaled_train_df.max(),
    "Original_Skewness": X_train[numerical_features].skew(),
    "Scaled_Skewness": robust_scaled_train_df.skew()
})

# Combine scaled numerical, encoded categorical
# and original binary features
X_train_robust_scaled = pd.concat(
    [
        robust_scaled_train_df,
        encoded_train_df,
        X_train[binary_features]
    ],
    axis=1
)

# Validate scaled numerical dimensions
robust_dimensions_valid = (
    robust_scaled_train_df.shape ==
    (len(X_train), len(numerical_features))
)

# Verify approximately zero medians
robust_medians_valid = np.allclose(
    robust_scaled_train_df.median(),
    0,
    atol=1e-8
)

# Verify approximately unit IQR
robust_iqr_valid = np.allclose(
    robust_scaled_iqr,
    1,
    atol=1e-8
)

# Verify learned median values
robust_learned_medians_valid = np.allclose(
    robust_scaler.center_,
    X_train[numerical_features].median()
)

# Verify learned IQR values
robust_learned_iqr_valid = np.allclose(
    robust_scaler.scale_,
    original_iqr
)

# Verify skewness is preserved
robust_skewness_valid = np.allclose(
    X_train[numerical_features].skew(),
    robust_scaled_train_df.skew(),
    atol=1e-8
)

# Verify row indices
robust_indices_valid = (
    robust_scaled_train_df.index.equals(
        X_train.index
    )
)

# Validate combined training dimensions
robust_combined_dimensions_valid = (
    X_train_robust_scaled.shape ==
    (len(X_train), expected_total_features)
)

# Verify encoded categorical features
robust_categorical_unchanged = (
    X_train_robust_scaled[encoded_feature_names]
    .equals(encoded_train_df)
)

# Verify original binary features
robust_binary_unchanged = (
    X_train_robust_scaled[binary_features]
    .equals(X_train[binary_features])
)

# Check for missing values
robust_missing_values = (
    X_train_robust_scaled.isnull().sum().sum()
)

# Check for infinite values
robust_finite_values = np.isfinite(
    X_train_robust_scaled.to_numpy()
).all()

# Perform validation assertions
assert robust_dimensions_valid
assert robust_medians_valid
assert robust_iqr_valid
assert robust_learned_medians_valid
assert robust_learned_iqr_valid
assert robust_skewness_valid
assert robust_indices_valid
assert robust_combined_dimensions_valid
assert robust_categorical_unchanged
assert robust_binary_unchanged
assert robust_missing_values == 0
assert robust_finite_values

# Display verification summary
print("\n========== ROBUST SCALER SUMMARY ==========")

print("\nLearned scaler parameters:")

print(
    robust_scaler_parameters.round(6)
    .to_string(index=False)
)

print("\nBefore and after scaling comparison:")

print(
    robust_scaling_comparison.round(6)
    .to_string()
)

print("\nOriginal numerical dimensions:",
      X_train[numerical_features].shape)

print("Scaled numerical dimensions:",
      robust_scaled_train_df.shape)

print("Combined training dimensions:",
      X_train_robust_scaled.shape)

print("Scaled dimensions valid:",
      robust_dimensions_valid)

print("Approximately zero medians:",
      robust_medians_valid)

print("Approximately unit IQR:",
      robust_iqr_valid)

print("Learned medians valid:",
      robust_learned_medians_valid)

print("Learned IQR values valid:",
      robust_learned_iqr_valid)

print("Skewness preserved:",
      robust_skewness_valid)

print("Row indices preserved:",
      robust_indices_valid)

print("Combined dimensions valid:",
      robust_combined_dimensions_valid)

print("Categorical features unchanged:",
      robust_categorical_unchanged)

print("Binary features unchanged:",
      robust_binary_unchanged)

print("Missing values:",
      robust_missing_values)

print("All values finite:",
      robust_finite_values)

print("Scaler fitted on: Training data only")

print("Testing data transformed: No")

print("\nRobustScaler implementation completed successfully!")


# Step 8: ColumnTransformer implementation

# Initialize a reusable preprocessing object
column_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                drop=None,
                dtype=np.int64
            ),
            categorical_features
        ),
        (
            "binary",
            "passthrough",
            binary_features
        )
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

# Fit and transform training data only
column_transformed_train = (
    column_preprocessor.fit_transform(X_train)
)

# Retrieve transformed feature names
column_transformed_feature_names = (
    column_preprocessor.get_feature_names_out()
)

# Convert transformed output into a DataFrame
column_transformed_train_df = pd.DataFrame(
    column_transformed_train,
    columns=column_transformed_feature_names,
    index=X_train.index
)

# Validate transformed dimensions
column_dimensions_valid = (
    column_transformed_train_df.shape ==
    (len(X_train), expected_total_features)
)

# Validate feature names
column_feature_names_valid = (
    column_transformed_train_df.columns.tolist() ==
    X_train_standard_scaled.columns.tolist()
)

# Verify numerical features match
# our manual StandardScaler implementation
column_numerical_valid = np.allclose(
    column_transformed_train_df[numerical_features],
    standard_scaled_train_df
)

# Verify categorical features match
# our manual OneHotEncoder implementation
column_categorical_valid = np.allclose(
    column_transformed_train_df[encoded_feature_names],
    encoded_train_df
)

# Verify binary features remain unchanged
column_binary_valid = np.allclose(
    column_transformed_train_df[binary_features],
    X_train[binary_features]
)

# Compare complete manual and automated outputs
column_manual_match = np.allclose(
    column_transformed_train_df.to_numpy(),
    X_train_standard_scaled.to_numpy()
)

# Verify row indices are preserved
column_indices_valid = (
    column_transformed_train_df.index.equals(
        X_train.index
    )
)

# Check duplicate feature names
column_duplicate_features = (
    column_transformed_train_df.columns
    .duplicated()
    .sum()
)

# Check for missing values
column_missing_values = (
    column_transformed_train_df.isnull()
    .sum()
    .sum()
)

# Check for infinite values
column_finite_values = np.isfinite(
    column_transformed_train_df.to_numpy()
).all()

# Verify excluded columns
column_target_excluded = (
    "is_suspicious" not in
    column_transformed_train_df.columns
)

column_id_excluded = (
    "transaction_id" not in
    column_transformed_train_df.columns
)

# Perform validation assertions
assert column_dimensions_valid
assert column_feature_names_valid
assert column_numerical_valid
assert column_categorical_valid
assert column_binary_valid
assert column_manual_match
assert column_indices_valid
assert column_duplicate_features == 0
assert column_missing_values == 0
assert column_finite_values
assert column_target_excluded
assert column_id_excluded

# Display verification summary
print("\n========== COLUMN TRANSFORMER SUMMARY ==========")

print("\nOriginal training dimensions:",
      X_train.shape)

print("Transformed training dimensions:",
      column_transformed_train_df.shape)

print("\nTransformed feature names:")

for feature in column_transformed_feature_names:
    print(feature)

print("\nPreprocessing configuration:")

print("Numerical transformer: StandardScaler")

print("Categorical transformer: OneHotEncoder")

print("Binary transformer: Passthrough")

print("Remaining columns: Drop")

print("\nValidation results:")

print("Transformed dimensions valid:",
      column_dimensions_valid)

print("Feature names valid:",
      column_feature_names_valid)

print("Numerical transformation valid:",
      column_numerical_valid)

print("Categorical transformation valid:",
      column_categorical_valid)

print("Binary features unchanged:",
      column_binary_valid)

print("Manual and automated outputs match:",
      column_manual_match)

print("Row indices preserved:",
      column_indices_valid)

print("Duplicate feature names:",
      column_duplicate_features)

print("Missing values:",
      column_missing_values)

print("All values finite:",
      column_finite_values)

print("Target variable excluded:",
      column_target_excluded)

print("Transaction ID excluded:",
      column_id_excluded)

print("Preprocessor fitted on: Training data only")

print("Testing data transformed: No")

print("\nColumnTransformer implementation completed successfully!")


# Step 9: Scikit-learn Pipeline implementation

# Create a fresh copy of the preprocessing configuration
pipeline_preprocessor = clone(column_preprocessor)

# Initialize preprocessing pipeline
preprocessing_pipeline = Pipeline(
    steps=[
        (
            "preprocessing",
            pipeline_preprocessor
        )
    ]
)

# Fit and transform training data only
pipeline_transformed_train = (
    preprocessing_pipeline.fit_transform(X_train)
)

# Retrieve transformed feature names
pipeline_feature_names = (
    preprocessing_pipeline.get_feature_names_out()
)

# Convert transformed output into a DataFrame
pipeline_transformed_train_df = pd.DataFrame(
    pipeline_transformed_train,
    columns=pipeline_feature_names,
    index=X_train.index
)

# Validate transformed dimensions
pipeline_dimensions_valid = (
    pipeline_transformed_train_df.shape ==
    (len(X_train), expected_total_features)
)

# Verify feature names
pipeline_feature_names_valid = (
    pipeline_transformed_train_df.columns.tolist() ==
    column_transformed_train_df.columns.tolist()
)

# Compare pipeline and ColumnTransformer outputs
pipeline_column_match = np.allclose(
    pipeline_transformed_train_df.to_numpy(),
    column_transformed_train_df.to_numpy()
)

# Compare pipeline and manual preprocessing outputs
pipeline_manual_match = np.allclose(
    pipeline_transformed_train_df.to_numpy(),
    X_train_standard_scaled.to_numpy()
)

# Verify row indices
pipeline_indices_valid = (
    pipeline_transformed_train_df.index.equals(
        X_train.index
    )
)

# Retrieve fitted preprocessing component
fitted_pipeline_preprocessor = (
    preprocessing_pipeline.named_steps[
        "preprocessing"
    ]
)

# Retrieve fitted numerical transformer
fitted_pipeline_scaler = (
    fitted_pipeline_preprocessor.named_transformers_[
        "numerical"
    ]
)

# Retrieve fitted categorical transformer
fitted_pipeline_encoder = (
    fitted_pipeline_preprocessor.named_transformers_[
        "categorical"
    ]
)

# Verify scaler learned the correct means
pipeline_scaler_valid = np.allclose(
    fitted_pipeline_scaler.mean_,
    standard_scaler.mean_
)

# Verify encoder learned the correct categories
pipeline_encoder_valid = all(
    np.array_equal(
        pipeline_categories,
        manual_categories
    )
    for pipeline_categories, manual_categories in zip(
        fitted_pipeline_encoder.categories_,
        one_hot_encoder.categories_
    )
)

# Verify binary features remain unchanged
pipeline_binary_valid = np.allclose(
    pipeline_transformed_train_df[binary_features],
    X_train[binary_features]
)

# Check duplicate feature names
pipeline_duplicate_features = (
    pipeline_transformed_train_df.columns
    .duplicated()
    .sum()
)

# Check for missing values
pipeline_missing_values = (
    pipeline_transformed_train_df.isnull()
    .sum()
    .sum()
)

# Check for infinite values
pipeline_finite_values = np.isfinite(
    pipeline_transformed_train_df.to_numpy()
).all()

# Verify excluded columns
pipeline_target_excluded = (
    "is_suspicious" not in
    pipeline_transformed_train_df.columns
)

pipeline_id_excluded = (
    "transaction_id" not in
    pipeline_transformed_train_df.columns
)

# Perform validation assertions
assert pipeline_dimensions_valid
assert pipeline_feature_names_valid
assert pipeline_column_match
assert pipeline_manual_match
assert pipeline_indices_valid
assert pipeline_scaler_valid
assert pipeline_encoder_valid
assert pipeline_binary_valid
assert pipeline_duplicate_features == 0
assert pipeline_missing_values == 0
assert pipeline_finite_values
assert pipeline_target_excluded
assert pipeline_id_excluded

# Display verification summary
print("\n========== PREPROCESSING PIPELINE SUMMARY ==========")

print("\nPipeline steps:")

for step_name, step_object in preprocessing_pipeline.steps:
    print(
        step_name,
        ":",
        type(step_object).__name__
    )

print("\nOriginal training dimensions:",
      X_train.shape)

print("Transformed training dimensions:",
      pipeline_transformed_train_df.shape)

print("Number of pipeline steps:",
      len(preprocessing_pipeline.steps))

print("\nValidation results:")

print("Transformed dimensions valid:",
      pipeline_dimensions_valid)

print("Feature names valid:",
      pipeline_feature_names_valid)

print("Pipeline and ColumnTransformer outputs match:",
      pipeline_column_match)

print("Pipeline and manual outputs match:",
      pipeline_manual_match)

print("Row indices preserved:",
      pipeline_indices_valid)

print("Learned scaler parameters valid:",
      pipeline_scaler_valid)

print("Learned encoder categories valid:",
      pipeline_encoder_valid)

print("Binary features unchanged:",
      pipeline_binary_valid)

print("Duplicate feature names:",
      pipeline_duplicate_features)

print("Missing values:",
      pipeline_missing_values)

print("All values finite:",
      pipeline_finite_values)

print("Target variable excluded:",
      pipeline_target_excluded)

print("Transaction ID excluded:",
      pipeline_id_excluded)

print("Pipeline fitted on: Training data only")

print("Testing data transformed: No")

print("Machine learning model trained: No")

print("\nPreprocessing pipeline implementation completed successfully!")


# Step 10: Final preprocessing validation

# Create a reusable preprocessing function
def create_preprocessor(scaling_method="standard"):

    # Available numerical transformations
    available_scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler()
    }

    # Validate the requested scaling method
    if scaling_method not in available_scalers:
        raise ValueError(
            f"Unsupported scaling method: {scaling_method}"
        )

    # Select numerical transformer
    numerical_transformer = (
        available_scalers[scaling_method]
    )

    # Create and return preprocessing configuration
    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_transformer,
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None,
                    dtype=np.int64
                ),
                categorical_features
            ),
            (
                "binary",
                "passthrough",
                binary_features
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


# Store previously verified manual outputs
manual_preprocessing_outputs = {
    "none": X_train_encoded,
    "standard": X_train_standard_scaled,
    "minmax": X_train_minmax_scaled,
    "robust": X_train_robust_scaled
}

# Store preprocessing configurations
preprocessing_configurations = {}

# Store validation results
preprocessing_validation_results = []

# Validate every preprocessing configuration
for scaling_method in manual_preprocessing_outputs:

    # Create a fresh preprocessing object
    current_preprocessor = create_preprocessor(
        scaling_method
    )

    # Create a preprocessing pipeline
    current_pipeline = Pipeline(
        steps=[
            ("preprocessing", current_preprocessor)
        ]
    )

    # Fit and transform training data only
    current_transformed_data = (
        current_pipeline.fit_transform(X_train)
    )

    # Retrieve transformed feature names
    current_feature_names = (
        current_pipeline.get_feature_names_out()
    )

    # Convert transformed output into a DataFrame
    current_transformed_df = pd.DataFrame(
        current_transformed_data,
        columns=current_feature_names,
        index=X_train.index
    )

    # Retrieve corresponding manual output
    manual_output = (
        manual_preprocessing_outputs[scaling_method]
    )

    # Validate dimensions
    dimensions_valid = (
        current_transformed_df.shape ==
        (len(X_train), expected_total_features)
    )

    # Validate feature names
    feature_names_valid = (
        current_transformed_df.columns.tolist() ==
        manual_output.columns.tolist()
    )

    # Compare manual and automated outputs
    manual_match = np.allclose(
        current_transformed_df.to_numpy(),
        manual_output.to_numpy()
    )

    # Validate row indices
    indices_valid = (
        current_transformed_df.index.equals(
            X_train.index
        )
    )

    # Validate categorical features
    categorical_valid = np.allclose(
        current_transformed_df[encoded_feature_names],
        encoded_train_df
    )

    # Validate binary features
    binary_valid = np.allclose(
        current_transformed_df[binary_features],
        X_train[binary_features]
    )

    # Check missing values
    missing_values = (
        current_transformed_df.isnull().sum().sum()
    )

    # Check duplicate feature names
    duplicate_features = (
        current_transformed_df.columns
        .duplicated()
        .sum()
    )

    # Check finite numerical values
    finite_values = np.isfinite(
        current_transformed_df.to_numpy()
    ).all()

    # Verify target and transaction ID exclusion
    excluded_columns_valid = (
        "is_suspicious" not in
        current_transformed_df.columns
        and
        "transaction_id" not in
        current_transformed_df.columns
    )

    # Combine all validation conditions
    all_checks_passed = all([
        dimensions_valid,
        feature_names_valid,
        manual_match,
        indices_valid,
        categorical_valid,
        binary_valid,
        missing_values == 0,
        duplicate_features == 0,
        finite_values,
        excluded_columns_valid
    ])

    # Verify preprocessing configuration
    assert all_checks_passed, (
        f"Validation failed for {scaling_method}"
    )

    # Store a fresh, unfitted configuration
    # for future model training
    preprocessing_configurations[scaling_method] = (
        clone(current_preprocessor)
    )

    # Store validation results
    preprocessing_validation_results.append({
        "Scaling_Method": scaling_method,
        "Rows": current_transformed_df.shape[0],
        "Features": current_transformed_df.shape[1],
        "Manual_Match": manual_match,
        "Missing_Values": missing_values,
        "Duplicate_Features": duplicate_features,
        "Finite_Values": finite_values,
        "Validation_Passed": all_checks_passed
    })


# Create final preprocessing validation summary
preprocessing_validation_summary = pd.DataFrame(
    preprocessing_validation_results
)

# Verify all preprocessing configurations
all_configurations_valid = (
    preprocessing_validation_summary[
        "Validation_Passed"
    ].all()
)

# Verify original training data remains unchanged
original_training_preserved = X_train.equals(
    df.loc[X_train.index, X_train.columns]
)

# Verify original testing data remains unchanged
original_testing_preserved = X_test.equals(
    df.loc[X_test.index, X_test.columns]
)

# Verify training and testing row separation
preprocessing_split_overlap = len(
    X_train.index.intersection(X_test.index)
)

# Final validation assertions
assert all_configurations_valid
assert original_training_preserved
assert original_testing_preserved
assert preprocessing_split_overlap == 0
assert len(preprocessing_configurations) == 4

# Display final preprocessing summary
print("\n========== FINAL PREPROCESSING SUMMARY ==========")

print("\nPreprocessing configuration results:")

print(
    preprocessing_validation_summary
    .to_string(index=False)
)

print("\nAvailable preprocessing configurations:")

for method in preprocessing_configurations:
    print(method)

print("\nOriginal training dimensions:",
      X_train.shape)

print("Original testing dimensions:",
      X_test.shape)

print("Transformed training dimensions:",
      (len(X_train), expected_total_features))

print("Numerical features:",
      len(numerical_features))

print("Original categorical features:",
      len(categorical_features))

print("Encoded categorical features:",
      expected_encoded_columns)

print("Binary features:",
      len(binary_features))

print("Total preprocessing configurations:",
      len(preprocessing_configurations))

print("All configurations valid:",
      all_configurations_valid)

print("Original training data preserved:",
      original_training_preserved)

print("Original testing data preserved:",
      original_testing_preserved)

print("Overlapping train-test row indices:",
      preprocessing_split_overlap)

print("Stored configurations: Unfitted")

print("Preprocessing fitted on: Training data only")

print("Testing data transformed: No")

print("Records removed during preprocessing: 0")

print("Class resampling performed: No")

print("Final scaler selected: No")

print("Machine learning model trained: No")

print("Dataset provenance verified: No")

print("\nPhase 6: Data Preprocessing completed successfully!")


# Phase 7: Feature Engineering

# Step 1: Feature engineering investigation

# Create an independent copy of training features
feature_engineering_train = X_train.copy()

# Define candidate engineered features
feature_engineering_candidates = [
    {
        "Feature": "log_transaction_amount",
        "Technique": "Log transformation",
        "Source": "transaction_amount",
        "Purpose": "Reduce right skewness"
    },
    {
        "Feature": "account_age_years",
        "Technique": "Unit conversion",
        "Source": "account_age_days",
        "Purpose": "Improve interpretability"
    },
    {
        "Feature": "amount_risk_interaction",
        "Technique": "Feature interaction",
        "Source": "transaction_amount, location_risk_score",
        "Purpose": "Represent combined amount and risk"
    },
    {
        "Feature": "international_amount",
        "Technique": "Feature interaction",
        "Source": "transaction_amount, is_international",
        "Purpose": "Represent international transaction amount"
    },
    {
        "Feature": "amount_frequency_interaction",
        "Technique": "Feature interaction",
        "Source": "transaction_amount, num_transactions_last_24h",
        "Purpose": "Explore combined amount and activity"
    },
    {
        "Feature": "account_age_group",
        "Technique": "Binning",
        "Source": "account_age_days",
        "Purpose": "Explore nonlinear age relationships"
    },
    {
        "Feature": "high_value_transaction",
        "Technique": "Binary feature creation",
        "Source": "transaction_amount",
        "Purpose": "Investigate threshold-based representation"
    }
]

# Convert candidate feature information into a DataFrame
feature_candidate_summary = pd.DataFrame(
    feature_engineering_candidates
)

# Count candidate features
total_candidate_features = len(
    feature_candidate_summary
)

# Identify duplicate candidate names
duplicate_candidate_names = (
    feature_candidate_summary["Feature"]
    .duplicated()
    .sum()
)

# Verify candidate names do not conflict
# with existing feature names
candidate_name_conflicts = set(
    feature_candidate_summary["Feature"]
).intersection(
    X_train.columns
)

# Analyze numerical feature skewness
feature_skewness = (
    X_train[numerical_features]
    .skew()
)

# Identify the feature with highest absolute skewness
highest_skew_feature = (
    feature_skewness.abs().idxmax()
)

# Identify highly skewed features
highly_skewed_features = feature_skewness[
    feature_skewness.abs() > 1
]

# Verify all candidate source columns exist
candidate_sources_valid = all(
    source.strip() in X_train.columns
    for source_group in feature_candidate_summary["Source"]
    for source in source_group.split(",")
)

# Verify original training data remains unchanged
feature_original_preserved = (
    feature_engineering_train.equals(X_train)
)

# Verify target and transaction ID exclusion
feature_target_excluded = (
    "is_suspicious" not in
    feature_engineering_train.columns
)

feature_id_excluded = (
    "transaction_id" not in
    feature_engineering_train.columns
)

# Verify candidate feature definitions
assert duplicate_candidate_names == 0
assert len(candidate_name_conflicts) == 0
assert candidate_sources_valid
assert feature_original_preserved
assert feature_target_excluded
assert feature_id_excluded

# Display verification summary
print("\n========== FEATURE ENGINEERING INVESTIGATION ==========")

print("\nOriginal training dimensions:",
      X_train.shape)

print("Feature engineering working dimensions:",
      feature_engineering_train.shape)

print("\nCandidate engineered features:")

print(
    feature_candidate_summary.to_string(
        index=False
    )
)

print("\nNumerical feature skewness:")

print(feature_skewness.round(6))

print("\nHighest absolute skewness feature:",
      highest_skew_feature)

print("Highest absolute skewness:",
      round(feature_skewness.abs().max(), 6))

print("\nHighly skewed numerical features:")

print(highly_skewed_features.round(6))

print("\nTotal candidate features:",
      total_candidate_features)

print("Duplicate candidate names:",
      duplicate_candidate_names)

print("Candidate name conflicts:",
      len(candidate_name_conflicts))

print("Candidate source columns valid:",
      candidate_sources_valid)

print("Original training data preserved:",
      feature_original_preserved)

print("Target variable excluded:",
      feature_target_excluded)

print("Transaction ID excluded:",
      feature_id_excluded)

print("\nFeature engineering plan:")

print("First transformation: Log transformation")

print("First feature: transaction_amount")

print("Feature evaluation: Training data only")

print("New features created: 0")

print("Testing data transformed: No")

print("Machine learning model trained: No")

print("Dataset provenance verified: No")

print("\nFeature engineering investigation completed successfully!")


# Step 2: Log transformation of transaction amount

# Retrieve original transaction amounts
original_transaction_amount = (
    feature_engineering_train["transaction_amount"]
)

# Validate the mathematical domain of log1p
log_domain_valid = (
    original_transaction_amount > -1
).all()

# Verify transaction amounts are non-negative
transaction_amount_nonnegative = (
    original_transaction_amount >= 0
).all()

# Verify missing values
original_amount_missing = (
    original_transaction_amount.isnull().sum()
)

assert log_domain_valid
assert transaction_amount_nonnegative
assert original_amount_missing == 0

# Create the log-transformed feature
feature_engineering_train[
    "log_transaction_amount"
] = np.log1p(
    original_transaction_amount
)

# Retrieve transformed feature
log_transaction_amount = (
    feature_engineering_train[
        "log_transaction_amount"
    ]
)

# Calculate original and transformed statistics
log_transformation_summary = pd.DataFrame({
    "Original_Amount": [
        original_transaction_amount.count(),
        original_transaction_amount.min(),
        original_transaction_amount.max(),
        original_transaction_amount.mean(),
        original_transaction_amount.median(),
        original_transaction_amount.std(),
        original_transaction_amount.skew()
    ],
    "Log_Transformed_Amount": [
        log_transaction_amount.count(),
        log_transaction_amount.min(),
        log_transaction_amount.max(),
        log_transaction_amount.mean(),
        log_transaction_amount.median(),
        log_transaction_amount.std(),
        log_transaction_amount.skew()
    ]
}, index=[
    "Count",
    "Minimum",
    "Maximum",
    "Mean",
    "Median",
    "Standard_Deviation",
    "Skewness"
])

# Reverse the log transformation
reconstructed_amount = np.expm1(
    log_transaction_amount
)

# Verify reversibility
log_reconstruction_valid = np.allclose(
    original_transaction_amount,
    reconstructed_amount,
    rtol=1e-9,
    atol=1e-8
)

# Calculate maximum reconstruction error
log_reconstruction_error = np.abs(
    original_transaction_amount -
    reconstructed_amount
).max()

# Verify original feature is preserved
log_original_amount_preserved = (
    feature_engineering_train["transaction_amount"]
    .equals(X_train["transaction_amount"])
)

# Verify all original features remain unchanged
log_original_features_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Verify engineered dataset dimensions
log_dimensions_valid = (
    feature_engineering_train.shape ==
    (len(X_train), X_train.shape[1] + 1)
)

# Verify row indices
log_indices_valid = (
    feature_engineering_train.index.equals(
        X_train.index
    )
)

# Check missing values
log_missing_values = (
    log_transaction_amount.isnull().sum()
)

# Check infinite values
log_finite_values = np.isfinite(
    log_transaction_amount
).all()

# Verify transformed amounts are non-negative
log_nonnegative_values = (
    log_transaction_amount >= 0
).all()

# Verify target and transaction ID exclusion
log_target_excluded = (
    "is_suspicious" not in
    feature_engineering_train.columns
)

log_id_excluded = (
    "transaction_id" not in
    feature_engineering_train.columns
)

# Perform validation assertions
assert log_reconstruction_valid
assert log_original_amount_preserved
assert log_original_features_preserved
assert log_dimensions_valid
assert log_indices_valid
assert log_missing_values == 0
assert log_finite_values
assert log_nonnegative_values
assert log_target_excluded
assert log_id_excluded

# Display verification summary
print("\n========== LOG TRANSFORMATION SUMMARY ==========")

print("\nOriginal and transformed statistics:")

print(
    log_transformation_summary
    .round(6)
    .to_string()
)

print("\nOriginal training dimensions:",
      X_train.shape)

print("Engineered training dimensions:",
      feature_engineering_train.shape)

print("New feature:",
      "log_transaction_amount")

print("New features created:",
      feature_engineering_train.shape[1] -
      X_train.shape[1])

print("\nValidation results:")

print("Log transformation domain valid:",
      log_domain_valid)

print("Original amounts non-negative:",
      transaction_amount_nonnegative)

print("Transformed amounts non-negative:",
      log_nonnegative_values)

print("Engineered dimensions valid:",
      log_dimensions_valid)

print("Original transaction amount preserved:",
      log_original_amount_preserved)

print("All original features preserved:",
      log_original_features_preserved)

print("Row indices preserved:",
      log_indices_valid)

print("Missing values:",
      log_missing_values)

print("All transformed values finite:",
      log_finite_values)

print("Reverse transformation valid:",
      log_reconstruction_valid)

print("Maximum reconstruction error:",
      f"{log_reconstruction_error:.12e}")

print("Target variable excluded:",
      log_target_excluded)

print("Transaction ID excluded:",
      log_id_excluded)

print("\nTransformation applied to: Training data only")

print("Testing data transformed: No")

print("Records removed: 0")

print("Machine learning model trained: No")

print("\nLog transformation completed successfully!")


# Step 3: Skewness analysis and visualization

# Retrieve original and transformed features
original_amount = feature_engineering_train[
    "transaction_amount"
]

transformed_amount = feature_engineering_train[
    "log_transaction_amount"
]

# Calculate skewness
original_skewness = original_amount.skew()

transformed_skewness = transformed_amount.skew()

# Calculate absolute skewness
original_absolute_skewness = abs(
    original_skewness
)

transformed_absolute_skewness = abs(
    transformed_skewness
)

# Calculate absolute skewness reduction
absolute_skewness_reduction = (
    original_absolute_skewness -
    transformed_absolute_skewness
)

# Calculate percentage reduction
if original_absolute_skewness > 0:

    skewness_reduction_percentage = (
        absolute_skewness_reduction /
        original_absolute_skewness
    ) * 100

else:

    skewness_reduction_percentage = np.nan


# Define a reusable skewness interpretation function
def interpret_skewness(skewness_value):

    magnitude = abs(skewness_value)

    if magnitude <= 0.5:

        return "Approximately symmetric"

    elif magnitude <= 1:

        if skewness_value > 0:
            return "Moderately right-skewed"

        else:
            return "Moderately left-skewed"

    else:

        if skewness_value > 0:
            return "Highly right-skewed"

        else:
            return "Highly left-skewed"


# Create skewness comparison summary
skewness_comparison = pd.DataFrame({
    "Feature": [
        "transaction_amount",
        "log_transaction_amount"
    ],
    "Skewness": [
        original_skewness,
        transformed_skewness
    ],
    "Absolute_Skewness": [
        original_absolute_skewness,
        transformed_absolute_skewness
    ],
    "Interpretation": [
        interpret_skewness(original_skewness),
        interpret_skewness(transformed_skewness)
    ]
})


# Define a reusable IQR outlier function
def calculate_iqr_outliers(feature):

    q1 = feature.quantile(0.25)

    q3 = feature.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr

    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (
        (feature < lower_bound) |
        (feature > upper_bound)
    )

    outlier_count = outlier_mask.sum()

    outlier_percentage = (
        outlier_count / len(feature)
    ) * 100

    return {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower_Bound": lower_bound,
        "Upper_Bound": upper_bound,
        "Outlier_Count": outlier_count,
        "Outlier_Percentage": outlier_percentage
    }


# Calculate original and transformed IQR outliers
original_amount_outliers = (
    calculate_iqr_outliers(original_amount)
)

transformed_amount_outliers = (
    calculate_iqr_outliers(transformed_amount)
)

# Create outlier comparison DataFrame
log_outlier_comparison = pd.DataFrame({
    "Original_Amount": original_amount_outliers,
    "Log_Transformed_Amount":
        transformed_amount_outliers
})


# Calculate correlation with target variable
original_pearson = original_amount.corr(
    y_train,
    method="pearson"
)

transformed_pearson = transformed_amount.corr(
    y_train,
    method="pearson"
)

original_spearman = original_amount.corr(
    y_train,
    method="spearman"
)

transformed_spearman = transformed_amount.corr(
    y_train,
    method="spearman"
)

# Create correlation comparison summary
log_correlation_comparison = pd.DataFrame({
    "Feature": [
        "transaction_amount",
        "log_transaction_amount"
    ],
    "Pearson_Correlation": [
        original_pearson,
        transformed_pearson
    ],
    "Spearman_Correlation": [
        original_spearman,
        transformed_spearman
    ]
})


# Verify transaction rankings remain unchanged
original_amount_ranks = original_amount.rank()

transformed_amount_ranks = transformed_amount.rank()

transaction_ranks_preserved = (
    original_amount_ranks.equals(
        transformed_amount_ranks
    )
)

# Verify Spearman correlation is preserved
spearman_correlation_preserved = np.isclose(
    original_spearman,
    transformed_spearman,
    atol=1e-10
)

# Check whether absolute skewness decreased
absolute_skewness_reduced = (
    transformed_absolute_skewness <
    original_absolute_skewness
)

# Verify whether skewness direction changed
skewness_direction_changed = (
    np.sign(original_skewness) !=
    np.sign(transformed_skewness)
)

# Verify all original features remain unchanged
skewness_original_features_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Verify dataset dimensions
skewness_dimensions_valid = (
    feature_engineering_train.shape ==
    (len(X_train), X_train.shape[1] + 1)
)

# Verify transformed feature contains finite values
skewness_finite_values = np.isfinite(
    transformed_amount
).all()


# Perform validation assertions
assert transaction_ranks_preserved
assert spearman_correlation_preserved
assert skewness_original_features_preserved
assert skewness_dimensions_valid
assert skewness_finite_values


# Create distribution comparison visualizations
fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

# Original amount histogram
sns.histplot(
    original_amount,
    bins=50,
    kde=True,
    ax=axes[0, 0]
)

axes[0, 0].set_title(
    "Original Transaction Amount Distribution"
)

axes[0, 0].set_xlabel(
    "Transaction Amount"
)

# Log-transformed amount histogram
sns.histplot(
    transformed_amount,
    bins=50,
    kde=True,
    ax=axes[0, 1]
)

axes[0, 1].set_title(
    "Log-Transformed Amount Distribution"
)

axes[0, 1].set_xlabel(
    "Log Transaction Amount"
)

# Original amount boxplot
sns.boxplot(
    x=original_amount,
    ax=axes[1, 0]
)

axes[1, 0].set_title(
    "Original Transaction Amount Boxplot"
)

# Log-transformed amount boxplot
sns.boxplot(
    x=transformed_amount,
    ax=axes[1, 1]
)

axes[1, 1].set_title(
    "Log-Transformed Amount Boxplot"
)

# Add overall figure title
fig.suptitle(
    "Transaction Amount Transformation Analysis",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

plt.show()


# Display verification summary
print("\n========== SKEWNESS ANALYSIS SUMMARY ==========")

print("\nSkewness comparison:")

print(
    skewness_comparison
    .round(6)
    .to_string(index=False)
)

print("\nAbsolute skewness reduction:",
      round(absolute_skewness_reduction, 6))

print("Absolute skewness reduction percentage:",
      round(skewness_reduction_percentage, 4))

print("Absolute skewness reduced:",
      absolute_skewness_reduced)

print("Skewness direction changed:",
      skewness_direction_changed)

print("\nIQR outlier comparison:")

print(
    log_outlier_comparison
    .round(6)
    .to_string()
)

print("\nTarget correlation comparison:")

print(
    log_correlation_comparison
    .round(6)
    .to_string(index=False)
)

print("\nValidation results:")

print("Transaction rankings preserved:",
      transaction_ranks_preserved)

print("Spearman correlation preserved:",
      spearman_correlation_preserved)

print("Original features preserved:",
      skewness_original_features_preserved)

print("Engineered dimensions valid:",
      skewness_dimensions_valid)

print("All transformed values finite:",
      skewness_finite_values)

print("Engineered training dimensions:",
      feature_engineering_train.shape)

print("New features created in this step: 0")

print("Records removed: 0")

print("Testing data transformed: No")

print("Machine learning model trained: No")

print("\nSkewness analysis completed successfully!")


# Step 4: Feature interaction techniques

# Record dimensions before creating interactions
interaction_previous_dimensions = (
    feature_engineering_train.shape
)

# Define interaction feature names
interaction_features = [
    "amount_risk_interaction",
    "international_amount",
    "amount_frequency_interaction"
]

# Verify interaction names do not already exist
interaction_name_conflicts = set(
    interaction_features
).intersection(
    feature_engineering_train.columns
)

assert len(interaction_name_conflicts) == 0


# Feature 1: Amount-risk interaction
feature_engineering_train[
    "amount_risk_interaction"
] = (
    feature_engineering_train["transaction_amount"] *
    feature_engineering_train["location_risk_score"]
)


# Feature 2: International transaction amount
feature_engineering_train[
    "international_amount"
] = (
    feature_engineering_train["transaction_amount"] *
    feature_engineering_train["is_international"]
)


# Feature 3: Amount-frequency interaction
feature_engineering_train[
    "amount_frequency_interaction"
] = (
    feature_engineering_train["transaction_amount"] *
    feature_engineering_train[
        "num_transactions_last_24h"
    ]
)


# Create descriptive statistics summary
interaction_statistics = (
    feature_engineering_train[interaction_features]
    .describe()
    .T
)

# Add skewness information
interaction_statistics["Skewness"] = (
    feature_engineering_train[interaction_features]
    .skew()
)


# Investigate correlations with target
interaction_correlation_results = []

for feature in interaction_features:

    pearson_value = (
        feature_engineering_train[feature]
        .corr(y_train, method="pearson")
    )

    spearman_value = (
        feature_engineering_train[feature]
        .corr(y_train, method="spearman")
    )

    interaction_correlation_results.append({
        "Feature": feature,
        "Pearson_Correlation": pearson_value,
        "Spearman_Correlation": spearman_value
    })


# Create correlation summary
interaction_correlation_summary = pd.DataFrame(
    interaction_correlation_results
)

# Calculate absolute Pearson correlation
interaction_correlation_summary[
    "Absolute_Pearson"
] = (
    interaction_correlation_summary[
        "Pearson_Correlation"
    ].abs()
)

# Sort interactions by absolute Pearson correlation
interaction_correlation_summary = (
    interaction_correlation_summary.sort_values(
        by="Absolute_Pearson",
        ascending=False
    )
)

# Identify strongest individual linear association
strongest_interaction = (
    interaction_correlation_summary.iloc[0]["Feature"]
)


# Validate amount-risk interaction
amount_risk_valid = np.allclose(
    feature_engineering_train[
        "amount_risk_interaction"
    ],
    X_train["transaction_amount"] *
    X_train["location_risk_score"]
)

# Verify amount-risk interaction does not
# exceed original transaction amount
amount_risk_range_valid = (
    (
        feature_engineering_train[
            "amount_risk_interaction"
        ] >= 0
    ) &
    (
        feature_engineering_train[
            "amount_risk_interaction"
        ] <= X_train["transaction_amount"]
    )
).all()


# Identify domestic transactions
domestic_mask = (
    X_train["is_international"] == 0
)

# Identify international transactions
international_mask = (
    X_train["is_international"] == 1
)

# Verify domestic interaction values equal zero
domestic_amount_valid = (
    feature_engineering_train.loc[
        domestic_mask,
        "international_amount"
    ] == 0
).all()

# Verify international interaction values
# equal original transaction amounts
international_amount_valid = np.allclose(
    feature_engineering_train.loc[
        international_mask,
        "international_amount"
    ],
    X_train.loc[
        international_mask,
        "transaction_amount"
    ]
)


# Validate amount-frequency interaction
amount_frequency_valid = np.allclose(
    feature_engineering_train[
        "amount_frequency_interaction"
    ],
    X_train["transaction_amount"] *
    X_train["num_transactions_last_24h"]
)


# Verify original features remain unchanged
interaction_original_features_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Verify previously created log feature
interaction_log_feature_preserved = (
    np.allclose(
        feature_engineering_train[
            "log_transaction_amount"
        ],
        np.log1p(X_train["transaction_amount"])
    )
)

# Validate dataset dimensions
interaction_dimensions_valid = (
    feature_engineering_train.shape ==
    (
        interaction_previous_dimensions[0],
        interaction_previous_dimensions[1] +
        len(interaction_features)
    )
)

# Verify row indices
interaction_indices_valid = (
    feature_engineering_train.index.equals(
        X_train.index
    )
)

# Check missing values
interaction_missing_values = (
    feature_engineering_train[interaction_features]
    .isnull()
    .sum()
    .sum()
)

# Check infinite values
interaction_finite_values = np.isfinite(
    feature_engineering_train[interaction_features]
    .to_numpy()
).all()

# Verify all interaction values are non-negative
interaction_nonnegative_values = (
    feature_engineering_train[interaction_features]
    >= 0
).all().all()

# Check duplicate feature names
interaction_duplicate_features = (
    feature_engineering_train.columns
    .duplicated()
    .sum()
)

# Verify excluded columns
interaction_target_excluded = (
    "is_suspicious" not in
    feature_engineering_train.columns
)

interaction_id_excluded = (
    "transaction_id" not in
    feature_engineering_train.columns
)


# Perform validation assertions
assert amount_risk_valid
assert amount_risk_range_valid
assert domestic_amount_valid
assert international_amount_valid
assert amount_frequency_valid
assert interaction_original_features_preserved
assert interaction_log_feature_preserved
assert interaction_dimensions_valid
assert interaction_indices_valid
assert interaction_missing_values == 0
assert interaction_finite_values
assert interaction_nonnegative_values
assert interaction_duplicate_features == 0
assert interaction_target_excluded
assert interaction_id_excluded


# Display verification summary
print("\n========== FEATURE INTERACTION SUMMARY ==========")

print("\nInteraction feature statistics:")

print(
    interaction_statistics
    .round(6)
    .to_string()
)

print("\nInteraction feature correlations:")

print(
    interaction_correlation_summary
    .round(6)
    .to_string(index=False)
)

print("\nStrongest individual linear association:",
      strongest_interaction)

print("\nDomestic transactions:",
      domestic_mask.sum())

print("International transactions:",
      international_mask.sum())

print("\nOriginal training dimensions:",
      X_train.shape)

print("Dimensions before interactions:",
      interaction_previous_dimensions)

print("Dimensions after interactions:",
      feature_engineering_train.shape)

print("Interaction features created:",
      len(interaction_features))

print("Total engineered features:",
      feature_engineering_train.shape[1] -
      X_train.shape[1])

print("\nValidation results:")

print("Amount-risk interaction valid:",
      amount_risk_valid)

print("Amount-risk range valid:",
      amount_risk_range_valid)

print("Domestic amount interaction valid:",
      domestic_amount_valid)

print("International amount interaction valid:",
      international_amount_valid)

print("Amount-frequency interaction valid:",
      amount_frequency_valid)

print("Original features preserved:",
      interaction_original_features_preserved)

print("Log-transformed feature preserved:",
      interaction_log_feature_preserved)

print("Engineered dimensions valid:",
      interaction_dimensions_valid)

print("Row indices preserved:",
      interaction_indices_valid)

print("Missing values:",
      interaction_missing_values)

print("All interaction values finite:",
      interaction_finite_values)

print("All interaction values non-negative:",
      interaction_nonnegative_values)

print("Duplicate feature names:",
      interaction_duplicate_features)

print("Target variable excluded:",
      interaction_target_excluded)

print("Transaction ID excluded:",
      interaction_id_excluded)

print("\nFeature interactions created on: Training data only")

print("Testing data transformed: No")

print("Records removed: 0")

print("Machine learning model trained: No")

print("\nFeature interaction implementation completed successfully!")


# Step 5: Transaction-specific derived features

# Record dimensions before creating derived features
derived_previous_dimensions = (
    feature_engineering_train.shape
)

# Define new derived feature names
derived_features = [
    "account_age_years",
    "account_age_group",
    "high_value_transaction"
]

# Verify feature names do not already exist
derived_name_conflicts = set(
    derived_features
).intersection(
    feature_engineering_train.columns
)

assert len(derived_name_conflicts) == 0


# Feature 1: Convert account age into years
feature_engineering_train[
    "account_age_years"
] = (
    feature_engineering_train[
        "account_age_days"
    ] / 365.25
)


# Feature 2: Create account age groups

# Define fixed age intervals in days
derived_age_bins = [
    0,
    365,
    1095,
    1825,
    3650,
    np.inf
]

# Define category labels
derived_age_labels = [
    "0-1 years",
    "1-3 years",
    "3-5 years",
    "5-10 years",
    "10+ years"
]

# Convert continuous account age into categories
feature_engineering_train[
    "account_age_group"
] = pd.cut(
    feature_engineering_train[
        "account_age_days"
    ],
    bins=derived_age_bins,
    labels=derived_age_labels,
    include_lowest=True,
    ordered=True
)


# Feature 3: Create high-value transaction indicator

# Calculate threshold using training data only
high_value_threshold = X_train[
    "transaction_amount"
].quantile(0.95)

# Create binary indicator
feature_engineering_train[
    "high_value_transaction"
] = (
    feature_engineering_train[
        "transaction_amount"
    ] > high_value_threshold
).astype(int)


# Analyze account age in years
account_age_years_statistics = (
    feature_engineering_train[
        "account_age_years"
    ].describe()
)

# Calculate correlation between age representations
age_representation_correlation = (
    feature_engineering_train[
        "account_age_years"
    ].corr(
        X_train["account_age_days"]
    )
)


# Analyze account age group distribution
derived_age_counts = (
    feature_engineering_train[
        "account_age_group"
    ].value_counts(sort=False)
)

derived_age_percentages = (
    derived_age_counts /
    len(feature_engineering_train)
) * 100

# Create age group summary
derived_age_summary = pd.DataFrame({
    "Count": derived_age_counts,
    "Percentage": derived_age_percentages
})


# Analyze high-value transaction distribution
high_value_counts = (
    feature_engineering_train[
        "high_value_transaction"
    ].value_counts().sort_index()
)

high_value_percentages = (
    high_value_counts /
    len(feature_engineering_train)
) * 100

# Create high-value transaction summary
high_value_summary = pd.DataFrame({
    "Count": high_value_counts,
    "Percentage": high_value_percentages
})


# Create temporary analysis dataset
derived_analysis_df = (
    feature_engineering_train[
        derived_features
    ].copy()
)

# Add target for training-only analysis
derived_analysis_df["is_suspicious"] = y_train


# Analyze suspicious rate by account age group
derived_age_target_summary = (
    derived_analysis_df.groupby(
        "account_age_group",
        observed=True
    )["is_suspicious"].agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

derived_age_target_summary[
    "Suspicious_Rate"
] *= 100


# Analyze suspicious rate by high-value indicator
high_value_target_summary = (
    derived_analysis_df.groupby(
        "high_value_transaction"
    )["is_suspicious"].agg(
        Total_Transactions="count",
        Suspicious_Transactions="sum",
        Suspicious_Rate="mean"
    )
)

high_value_target_summary[
    "Suspicious_Rate"
] *= 100

# Calculate difference in suspicious rates
high_value_rate_difference = (
    high_value_target_summary.loc[
        1, "Suspicious_Rate"
    ] -
    high_value_target_summary.loc[
        0, "Suspicious_Rate"
    ]
)


# Validate account age conversion
derived_age_conversion_valid = np.allclose(
    feature_engineering_train[
        "account_age_years"
    ] * 365.25,
    X_train["account_age_days"]
)

# Validate account age groups
derived_age_groups_valid = (
    feature_engineering_train[
        "account_age_group"
    ].isin(derived_age_labels)
).all()

# Verify age group counts
derived_age_count_valid = (
    derived_age_counts.sum() ==
    len(X_train)
)

# Validate high-value binary feature
high_value_binary_valid = (
    feature_engineering_train[
        "high_value_transaction"
    ].isin([0, 1])
).all()

# Verify high-value indicator calculation
high_value_calculation_valid = (
    feature_engineering_train[
        "high_value_transaction"
    ].equals(
        (
            X_train["transaction_amount"] >
            high_value_threshold
        ).astype(int)
    )
)

# Verify original features remain unchanged
derived_original_features_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Validate engineered dimensions
derived_dimensions_valid = (
    feature_engineering_train.shape ==
    (
        derived_previous_dimensions[0],
        derived_previous_dimensions[1] +
        len(derived_features)
    )
)

# Verify row indices
derived_indices_valid = (
    feature_engineering_train.index.equals(
        X_train.index
    )
)

# Check missing values across engineered dataset
derived_missing_values = (
    feature_engineering_train.isnull()
    .sum()
    .sum()
)

# Check finite values in numerical derived features
derived_finite_values = np.isfinite(
    feature_engineering_train[
        [
            "account_age_years",
            "high_value_transaction"
        ]
    ].to_numpy()
).all()

# Check duplicate feature names
derived_duplicate_features = (
    feature_engineering_train.columns
    .duplicated()
    .sum()
)

# Verify target and transaction ID exclusion
derived_target_excluded = (
    "is_suspicious" not in
    feature_engineering_train.columns
)

derived_id_excluded = (
    "transaction_id" not in
    feature_engineering_train.columns
)


# Perform validation assertions
assert derived_age_conversion_valid
assert derived_age_groups_valid
assert derived_age_count_valid
assert high_value_binary_valid
assert high_value_calculation_valid
assert derived_original_features_preserved
assert derived_dimensions_valid
assert derived_indices_valid
assert derived_missing_values == 0
assert derived_finite_values
assert derived_duplicate_features == 0
assert derived_target_excluded
assert derived_id_excluded


# Display verification summary
print("\n========== DERIVED FEATURES SUMMARY ==========")

print("\nAccount age in years statistics:")

print(
    account_age_years_statistics.round(6)
)

print("\nCorrelation between age in days and years:",
      round(age_representation_correlation, 6))

print("\nAccount age group distribution:")

print(
    derived_age_summary
    .round(4)
    .to_string()
)

print("\nHigh-value transaction threshold:",
      round(high_value_threshold, 6))

print("Threshold percentile: 95")

print("\nHigh-value transaction distribution:")

print(
    high_value_summary
    .round(4)
    .to_string()
)

print("\nSuspicious rate by account age group:")

print(
    derived_age_target_summary
    .round(4)
    .to_string()
)

print("\nSuspicious rate by high-value indicator:")

print(
    high_value_target_summary
    .round(4)
    .to_string()
)

print("\nHigh-value suspicious rate difference:",
      round(high_value_rate_difference, 4),
      "percentage points")

print("\nOriginal training dimensions:",
      X_train.shape)

print("Dimensions before derived features:",
      derived_previous_dimensions)

print("Dimensions after derived features:",
      feature_engineering_train.shape)

print("New derived features created:",
      len(derived_features))

print("Total engineered features:",
      feature_engineering_train.shape[1] -
      X_train.shape[1])

print("\nValidation results:")

print("Account age conversion valid:",
      derived_age_conversion_valid)

print("Account age groups valid:",
      derived_age_groups_valid)

print("Account age group counts valid:",
      derived_age_count_valid)

print("High-value binary feature valid:",
      high_value_binary_valid)

print("High-value calculation valid:",
      high_value_calculation_valid)

print("Original features preserved:",
      derived_original_features_preserved)

print("Engineered dimensions valid:",
      derived_dimensions_valid)

print("Row indices preserved:",
      derived_indices_valid)

print("Missing values:",
      derived_missing_values)

print("Numerical derived values finite:",
      derived_finite_values)

print("Duplicate feature names:",
      derived_duplicate_features)

print("Target variable excluded:",
      derived_target_excluded)

print("Transaction ID excluded:",
      derived_id_excluded)

print("\nThreshold learned from: Training data only")

print("Testing data transformed: No")

print("Records removed: 0")

print("Machine learning model trained: No")

print("\nTransaction-specific derived features completed successfully!")


# Step 6: Feature relevance, redundancy and selection

# Define numerical features
engineered_numerical_features = numerical_features + [
    "log_transaction_amount",
    "amount_risk_interaction",
    "international_amount",
    "amount_frequency_interaction",
    "account_age_years"
]

# Define categorical features
engineered_categorical_features = categorical_features + [
    "account_age_group"
]

# Define binary features
engineered_binary_features = binary_features + [
    "high_value_transaction"
]

# Combine all feature groups
all_engineered_features = (
    engineered_numerical_features +
    engineered_categorical_features +
    engineered_binary_features
)

# Validate feature coverage
relevance_feature_coverage = (
    set(all_engineered_features) ==
    set(feature_engineering_train.columns)
)

assert relevance_feature_coverage
assert len(all_engineered_features) == 15
assert len(set(all_engineered_features)) == 15


# Create independent dataset for relevance analysis
relevance_analysis_df = (
    feature_engineering_train[
        all_engineered_features
    ].copy()
)


# Encode categorical features for mutual information
# Integer codes are used only for statistical analysis
for feature in engineered_categorical_features:

    relevance_analysis_df[feature] = (
        relevance_analysis_df[feature]
        .astype("category")
        .cat.codes
    )


# Identify discrete features
discrete_feature_names = (
    engineered_categorical_features +
    engineered_binary_features +
    [
        "account_age_days",
        "num_transactions_last_24h"
    ]
)

# Create discrete feature mask
discrete_feature_mask = [
    feature in discrete_feature_names
    for feature in relevance_analysis_df.columns
]


# Validate analysis dataset
assert relevance_analysis_df.isnull().sum().sum() == 0

assert np.isfinite(
    relevance_analysis_df.to_numpy()
).all()

assert relevance_analysis_df.index.equals(
    y_train.index
)


# Calculate mutual information
mutual_information_scores = mutual_info_classif(
    relevance_analysis_df,
    y_train,
    discrete_features=discrete_feature_mask,
    n_neighbors=3,
    random_state=42
)


# Create feature relevance results
feature_relevance_results = []

for feature, mi_score in zip(
    relevance_analysis_df.columns,
    mutual_information_scores
):

    # Identify feature type
    if feature in engineered_numerical_features:

        feature_type = "Numerical"

    elif feature in engineered_categorical_features:

        feature_type = "Categorical"

    else:

        feature_type = "Binary"


    # Calculate correlations only for numerical
    # and binary features
    if feature_type != "Categorical":

        pearson_score = (
            feature_engineering_train[feature]
            .corr(y_train, method="pearson")
        )

        spearman_score = (
            feature_engineering_train[feature]
            .corr(y_train, method="spearman")
        )

    else:

        pearson_score = np.nan

        spearman_score = np.nan


    # Identify original or engineered feature
    if feature in X_train.columns:

        feature_origin = "Original"

    else:

        feature_origin = "Engineered"


    # Store feature relevance information
    feature_relevance_results.append({
        "Feature": feature,
        "Type": feature_type,
        "Origin": feature_origin,
        "Unique_Values": (
            feature_engineering_train[feature]
            .nunique()
        ),
        "Pearson": pearson_score,
        "Spearman": spearman_score,
        "Mutual_Information": mi_score
    })


# Create feature relevance summary
feature_relevance_summary = pd.DataFrame(
    feature_relevance_results
)

# Sort features by mutual information
feature_relevance_summary = (
    feature_relevance_summary.sort_values(
        by="Mutual_Information",
        ascending=False
    ).reset_index(drop=True)
)

# Add ranking
feature_relevance_summary.insert(
    0,
    "Rank",
    range(1, len(feature_relevance_summary) + 1)
)


# Identify highest-ranked feature
highest_mi_feature = (
    feature_relevance_summary.iloc[0]["Feature"]
)

# Identify highest-ranked engineered feature
highest_engineered_mi_feature = (
    feature_relevance_summary.loc[
        feature_relevance_summary["Origin"] ==
        "Engineered"
    ].iloc[0]["Feature"]
)


# Identify constant features
constant_engineered_features = (
    feature_relevance_summary.loc[
        feature_relevance_summary[
            "Unique_Values"
        ] <= 1,
        "Feature"
    ].tolist()
)


# Analyze feature redundancy
redundancy_analysis_features = (
    engineered_numerical_features +
    engineered_binary_features
)

# Calculate Pearson correlation matrix
feature_redundancy_matrix = (
    feature_engineering_train[
        redundancy_analysis_features
    ].corr(method="pearson")
)

# Define exploratory correlation threshold
redundancy_threshold = 0.90

# Identify highly correlated feature pairs
high_redundancy_pairs = []

for i in range(
    len(redundancy_analysis_features)
):

    for j in range(
        i + 1,
        len(redundancy_analysis_features)
    ):

        feature_1 = redundancy_analysis_features[i]

        feature_2 = redundancy_analysis_features[j]

        correlation_value = (
            feature_redundancy_matrix.loc[
                feature_1,
                feature_2
            ]
        )

        if abs(correlation_value) >= redundancy_threshold:

            high_redundancy_pairs.append({
                "Feature_1": feature_1,
                "Feature_2": feature_2,
                "Pearson_Correlation":
                    correlation_value,
                "Absolute_Correlation":
                    abs(correlation_value)
            })


# Create redundancy summary
feature_redundancy_summary = pd.DataFrame(
    high_redundancy_pairs,
    columns=[
        "Feature_1",
        "Feature_2",
        "Pearson_Correlation",
        "Absolute_Correlation"
    ]
)

# Sort highly correlated pairs
feature_redundancy_summary = (
    feature_redundancy_summary.sort_values(
        by="Absolute_Correlation",
        ascending=False
    )
)


# Verify known age feature redundancy
age_redundancy_confirmed = np.isclose(
    feature_redundancy_matrix.loc[
        "account_age_days",
        "account_age_years"
    ],
    1.0,
    atol=1e-10
)


# Create provisional feature decisions
feature_selection_decisions = pd.DataFrame([
    {
        "Feature": "log_transaction_amount",
        "Decision": "Evaluate",
        "Reason": "Alternative amount representation"
    },
    {
        "Feature": "amount_risk_interaction",
        "Decision": "Evaluate with caution",
        "Reason": "Depends on risk score provenance"
    },
    {
        "Feature": "international_amount",
        "Decision": "Evaluate",
        "Reason": "Amount and international interaction"
    },
    {
        "Feature": "amount_frequency_interaction",
        "Decision": "Evaluate with caution",
        "Reason": "Depends on historical frequency"
    },
    {
        "Feature": "account_age_years",
        "Decision": "Propose exclusion",
        "Reason": "Redundant linear unit conversion"
    },
    {
        "Feature": "account_age_group",
        "Decision": "Evaluate",
        "Reason": "Possible nonlinear age representation"
    },
    {
        "Feature": "high_value_transaction",
        "Decision": "Evaluate",
        "Reason": "Training percentile-based indicator"
    }
])


# Create provisional feature subset
# Exclude redundant age-in-years representation
provisional_selected_features = [
    feature
    for feature in feature_engineering_train.columns
    if feature != "account_age_years"
]

# Create independent provisional dataset
provisional_feature_train = (
    feature_engineering_train[
        provisional_selected_features
    ].copy()
)


# Validate mutual information scores
mi_scores_valid = (
    np.isfinite(mutual_information_scores).all()
    and
    (mutual_information_scores >= 0).all()
)

# Verify feature relevance coverage
relevance_results_valid = (
    len(feature_relevance_summary) ==
    feature_engineering_train.shape[1]
)

# Verify original features remain unchanged
relevance_original_features_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Verify full engineered dataset remains available
full_engineered_dataset_preserved = (
    feature_engineering_train.shape ==
    (len(X_train), 15)
)

# Verify provisional dataset dimensions
provisional_dimensions_valid = (
    provisional_feature_train.shape ==
    (len(X_train), 14)
)

# Verify original features in provisional dataset
provisional_original_features_preserved = (
    provisional_feature_train[X_train.columns]
    .equals(X_train)
)

# Verify row indices
provisional_indices_valid = (
    provisional_feature_train.index.equals(
        X_train.index
    )
)

# Check missing values
provisional_missing_values = (
    provisional_feature_train.isnull()
    .sum()
    .sum()
)

# Check duplicate feature names
provisional_duplicate_features = (
    provisional_feature_train.columns
    .duplicated()
    .sum()
)

# Verify target and ID exclusion
provisional_target_excluded = (
    "is_suspicious" not in
    provisional_feature_train.columns
)

provisional_id_excluded = (
    "transaction_id" not in
    provisional_feature_train.columns
)


# Perform validation assertions
assert mi_scores_valid
assert relevance_results_valid
assert age_redundancy_confirmed
assert relevance_original_features_preserved
assert full_engineered_dataset_preserved
assert provisional_dimensions_valid
assert provisional_original_features_preserved
assert provisional_indices_valid
assert provisional_missing_values == 0
assert provisional_duplicate_features == 0
assert provisional_target_excluded
assert provisional_id_excluded


# Create feature relevance visualizations
fig, axes = plt.subplots(
    1,
    2,
    figsize=(20, 9)
)

# Plot mutual information scores
sns.barplot(
    data=feature_relevance_summary,
    x="Mutual_Information",
    y="Feature",
    ax=axes[0]
)

axes[0].set_title(
    "Feature Relevance: Mutual Information"
)

axes[0].set_xlabel(
    "Mutual Information Score"
)

# Plot feature redundancy heatmap
sns.heatmap(
    feature_redundancy_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=axes[1]
)

axes[1].set_title(
    "Feature Redundancy: Pearson Correlation"
)

plt.tight_layout()

plt.show()


# Display verification summary
print("\n========== FEATURE RELEVANCE SUMMARY ==========")

print("\nFeature type counts:")

print("Numerical features:",
      len(engineered_numerical_features))

print("Categorical features:",
      len(engineered_categorical_features))

print("Binary features:",
      len(engineered_binary_features))

print("\nFeature relevance ranking:")

print(
    feature_relevance_summary
    .round(6)
    .to_string(index=False)
)

print("\nHighest mutual information feature:",
      highest_mi_feature)

print("Highest engineered mutual information feature:",
      highest_engineered_mi_feature)

print("\nConstant features:",
      constant_engineered_features)

print("\nHighly correlated feature pairs:")

print("Absolute correlation threshold:",
      redundancy_threshold)

print(
    feature_redundancy_summary
    .round(6)
    .to_string(index=False)
)

print("Highly correlated pairs:",
      len(feature_redundancy_summary))

print("Age feature redundancy confirmed:",
      age_redundancy_confirmed)

print("\nProvisional feature selection decisions:")

print(
    feature_selection_decisions
    .to_string(index=False)
)

print("\nOriginal training dimensions:",
      X_train.shape)

print("Full engineered training dimensions:",
      feature_engineering_train.shape)

print("Provisional selected dimensions:",
      provisional_feature_train.shape)

print("Provisionally excluded feature:",
      "account_age_years")

print("\nValidation results:")

print("Feature coverage valid:",
      relevance_feature_coverage)

print("Mutual information scores valid:",
      mi_scores_valid)

print("Relevance results valid:",
      relevance_results_valid)

print("Original features preserved:",
      relevance_original_features_preserved)

print("Full engineered dataset preserved:",
      full_engineered_dataset_preserved)

print("Provisional dimensions valid:",
      provisional_dimensions_valid)

print("Provisional original features preserved:",
      provisional_original_features_preserved)

print("Row indices preserved:",
      provisional_indices_valid)

print("Missing values:",
      provisional_missing_values)

print("Duplicate feature names:",
      provisional_duplicate_features)

print("Target variable excluded:",
      provisional_target_excluded)

print("Transaction ID excluded:",
      provisional_id_excluded)

print("\nFeature relevance evaluated on: Training data only")

print("Final feature subset selected: No")

print("Testing data transformed: No")

print("Records removed: 0")

print("Predictive model trained: No")

print("Dataset provenance verified: No")

print("\nFeature relevance and selection completed successfully!")


# Step 7: Feature ablation experiment preparation

# Define dependencies of engineered features
feature_dependencies = {
    "log_transaction_amount": [
        "transaction_amount"
    ],
    "amount_risk_interaction": [
        "transaction_amount",
        "location_risk_score"
    ],
    "international_amount": [
        "transaction_amount",
        "is_international"
    ],
    "amount_frequency_interaction": [
        "transaction_amount",
        "num_transactions_last_24h"
    ],
    "account_age_years": [
        "account_age_days"
    ],
    "account_age_group": [
        "account_age_days"
    ],
    "high_value_transaction": [
        "transaction_amount"
    ]
}


# Define reusable dependency-aware removal function
def remove_features_with_dependencies(
    available_features,
    excluded_features
):

    # Convert excluded features into a set
    excluded = set(excluded_features)

    # Identify engineered features depending
    # on excluded original features
    for engineered_feature, source_features in (
        feature_dependencies.items()
    ):

        if excluded.intersection(source_features):

            excluded.add(engineered_feature)

    # Return features that are not excluded
    return [
        feature
        for feature in available_features
        if feature not in excluded
    ]


# Define original and engineered feature lists
original_feature_list = X_train.columns.tolist()

full_engineered_feature_list = (
    feature_engineering_train.columns.tolist()
)

selected_engineered_feature_list = (
    provisional_selected_features.copy()
)


# Define ablation experiment configurations
ablation_configurations = {

    "A_Original_Baseline":
        original_feature_list.copy(),

    "B_Full_Engineered":
        full_engineered_feature_list.copy(),

    "C_Selected_Engineered":
        selected_engineered_feature_list.copy(),

    "D_Without_Location_Risk":
        remove_features_with_dependencies(
            selected_engineered_feature_list,
            ["location_risk_score"]
        ),

    "E_Without_Previous_Activity":
        remove_features_with_dependencies(
            selected_engineered_feature_list,
            ["previous_suspicious_activity"]
        ),

    "F_Without_Risk_And_Previous_Activity":
        remove_features_with_dependencies(
            selected_engineered_feature_list,
            [
                "location_risk_score",
                "previous_suspicious_activity"
            ]
        ),

    "G_Without_Unverified_Features":
        remove_features_with_dependencies(
            selected_engineered_feature_list,
            [
                "location_risk_score",
                "previous_suspicious_activity",
                "num_transactions_last_24h"
            ]
        ),

    "H_Without_Rule_Driving_Features":
        remove_features_with_dependencies(
            selected_engineered_feature_list,
            [
                "transaction_amount",
                "location_risk_score",
                "is_international",
                "previous_suspicious_activity"
            ]
        ),

    "I_Log_Amount_Replacement": [
        "log_transaction_amount"
        if feature == "transaction_amount"
        else feature
        for feature in original_feature_list
    ]
}


# Define expected feature counts
expected_ablation_counts = {
    "A_Original_Baseline": 8,
    "B_Full_Engineered": 15,
    "C_Selected_Engineered": 14,
    "D_Without_Location_Risk": 12,
    "E_Without_Previous_Activity": 13,
    "F_Without_Risk_And_Previous_Activity": 11,
    "G_Without_Unverified_Features": 9,
    "H_Without_Rule_Driving_Features": 5,
    "I_Log_Amount_Replacement": 8
}


# Store ablation validation results
ablation_validation_results = []


# Validate every experiment configuration
for experiment_name, selected_features in (
    ablation_configurations.items()
):

    # Create temporary experiment dataset
    experiment_df = (
        feature_engineering_train[
            selected_features
        ].copy()
    )

    # Identify original and engineered features
    original_count = sum(
        feature in original_feature_list
        for feature in selected_features
    )

    engineered_count = sum(
        feature in feature_dependencies
        for feature in selected_features
    )

    # Identify excluded original features
    excluded_original_features = [
        feature
        for feature in original_feature_list
        if feature not in selected_features
    ]

    # Identify excluded engineered features
    excluded_engineered_features = [
        feature
        for feature in feature_dependencies
        if feature not in selected_features
    ]

    # Validate dimensions
    experiment_dimensions_valid = (
        experiment_df.shape ==
        (
            len(X_train),
            expected_ablation_counts[
                experiment_name
            ]
        )
    )

    # Verify all selected features exist
    experiment_features_valid = all(
        feature in feature_engineering_train.columns
        for feature in selected_features
    )

    # Verify row indices
    experiment_indices_valid = (
        experiment_df.index.equals(
            X_train.index
        )
    )

    # Verify missing values
    experiment_missing_values = (
        experiment_df.isnull()
        .sum()
        .sum()
    )

    # Verify duplicate feature names
    experiment_duplicate_features = (
        experiment_df.columns
        .duplicated()
        .sum()
    )

    # Identify numerical columns
    experiment_numeric_df = (
        experiment_df.select_dtypes(
            include=[np.number]
        )
    )

    # Verify numerical values are finite
    experiment_finite_values = np.isfinite(
        experiment_numeric_df.to_numpy()
    ).all()

    # Verify target and transaction ID exclusion
    experiment_target_excluded = (
        "is_suspicious" not in
        experiment_df.columns
    )

    experiment_id_excluded = (
        "transaction_id" not in
        experiment_df.columns
    )

    # Verify all validation conditions
    experiment_validation_passed = all([
        experiment_dimensions_valid,
        experiment_features_valid,
        experiment_indices_valid,
        experiment_missing_values == 0,
        experiment_duplicate_features == 0,
        experiment_finite_values,
        experiment_target_excluded,
        experiment_id_excluded
    ])

    # Stop execution if validation fails
    assert experiment_validation_passed, (
        f"Validation failed: {experiment_name}"
    )

    # Store validation information
    ablation_validation_results.append({
        "Experiment": experiment_name,
        "Rows": experiment_df.shape[0],
        "Features": experiment_df.shape[1],
        "Original_Features": original_count,
        "Engineered_Features": engineered_count,
        "Missing_Values": experiment_missing_values,
        "Validation_Passed":
            experiment_validation_passed
    })


# Create ablation validation summary
ablation_validation_summary = pd.DataFrame(
    ablation_validation_results
)


# Validate dependency-aware exclusion
dependency_ablation_checks = {

    "D_Without_Location_Risk": [
        "location_risk_score",
        "amount_risk_interaction"
    ],

    "E_Without_Previous_Activity": [
        "previous_suspicious_activity"
    ],

    "F_Without_Risk_And_Previous_Activity": [
        "location_risk_score",
        "previous_suspicious_activity",
        "amount_risk_interaction"
    ],

    "G_Without_Unverified_Features": [
        "location_risk_score",
        "previous_suspicious_activity",
        "num_transactions_last_24h",
        "amount_risk_interaction",
        "amount_frequency_interaction"
    ],

    "H_Without_Rule_Driving_Features": [
        "transaction_amount",
        "location_risk_score",
        "is_international",
        "previous_suspicious_activity",
        "log_transaction_amount",
        "amount_risk_interaction",
        "international_amount",
        "amount_frequency_interaction",
        "high_value_transaction"
    ]
}


# Verify excluded features are not present
dependency_checks_valid = all(
    not set(excluded_features).intersection(
        ablation_configurations[experiment_name]
    )
    for experiment_name, excluded_features in
    dependency_ablation_checks.items()
)


# Validate log replacement experiment
log_replacement_valid = (
    "transaction_amount" not in
    ablation_configurations[
        "I_Log_Amount_Replacement"
    ]
    and
    "log_transaction_amount" in
    ablation_configurations[
        "I_Log_Amount_Replacement"
    ]
)


# Verify original training data remains unchanged
ablation_original_preserved = (
    feature_engineering_train[X_train.columns]
    .equals(X_train)
)

# Verify original testing data remains unchanged
ablation_testing_preserved = (
    X_test.equals(
        df.loc[X_test.index, X_test.columns]
    )
)

# Verify full engineered dataset is preserved
ablation_full_dataset_preserved = (
    feature_engineering_train.shape ==
    (len(X_train), 15)
)

# Verify all experiment configurations
all_ablation_configurations_valid = (
    ablation_validation_summary[
        "Validation_Passed"
    ].all()
)


# Perform final validation assertions
assert len(ablation_configurations) == 9
assert dependency_checks_valid
assert log_replacement_valid
assert ablation_original_preserved
assert ablation_testing_preserved
assert ablation_full_dataset_preserved
assert all_ablation_configurations_valid


# Display verification summary
print("\n========== FEATURE ABLATION SUMMARY ==========")

print("\nAblation experiment configurations:")

print(
    ablation_validation_summary
    .to_string(index=False)
)

print("\nFeatures included in each experiment:")

for experiment_name, selected_features in (
    ablation_configurations.items()
):

    print("\n", experiment_name, sep="")

    print("Feature count:", len(selected_features))

    print("Included features:")

    for feature in selected_features:

        print("-", feature)


print("\nValidation results:")

print("Total ablation configurations:",
      len(ablation_configurations))

print("All configurations valid:",
      all_ablation_configurations_valid)

print("Dependency-aware exclusions valid:",
      dependency_checks_valid)

print("Log amount replacement valid:",
      log_replacement_valid)

print("Original training data preserved:",
      ablation_original_preserved)

print("Original testing data preserved:",
      ablation_testing_preserved)

print("Full engineered dataset preserved:",
      ablation_full_dataset_preserved)

print("Original training dimensions:",
      X_train.shape)

print("Full engineered dimensions:",
      feature_engineering_train.shape)

print("\nAblation experiment status:")

print("Experiment configurations prepared: Yes")

print("Model-based ablation performed: No")

print("Final feature subset selected: No")

print("Testing data transformed: No")

print("Records removed: 0")

print("Predictive model trained: No")

print("Dataset provenance verified: No")

print("\nFeature ablation preparation completed successfully!")


# Step 8: Feature engineering pipelines

# Create custom feature engineering transformer
class AMLFeatureEngineer(
    TransformerMixin,
    BaseEstimator
):

    # Initialize configurable parameters
    def __init__(
        self,
        selected_features=None,
        high_value_quantile=0.95
    ):

        self.selected_features = selected_features

        self.high_value_quantile = (
            high_value_quantile
        )


    # Learn parameters from training data
    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):

            raise TypeError(
                "Input must be a Pandas DataFrame."
            )

        if not 0 < self.high_value_quantile < 1:

            raise ValueError(
                "Quantile must be between 0 and 1."
            )

        self.feature_names_in_ = (
            X.columns.to_numpy()
        )

        self.n_features_in_ = X.shape[1]

        # Define available engineered features
        self.engineered_feature_names_ = [
            "log_transaction_amount",
            "amount_risk_interaction",
            "international_amount",
            "amount_frequency_interaction",
            "account_age_years",
            "account_age_group",
            "high_value_transaction"
        ]

        available_features = (
            X.columns.tolist() +
            self.engineered_feature_names_
        )

        # Determine output feature names
        if self.selected_features is None:

            self.output_features_ = (
                available_features
            )

        else:

            self.output_features_ = list(
                self.selected_features
            )

        # Validate requested feature names
        invalid_features = set(
            self.output_features_
        ).difference(
            available_features
        )

        if invalid_features:

            raise ValueError(
                f"Unknown features: {invalid_features}"
            )

        if len(self.output_features_) != len(
            set(self.output_features_)
        ):

            raise ValueError(
                "Duplicate output feature names."
            )

        # Learn high-value threshold only if needed
        self.high_value_threshold_ = None

        if (
            "high_value_transaction"
            in self.output_features_
        ):

            self.high_value_threshold_ = (
                X["transaction_amount"].quantile(
                    self.high_value_quantile
                )
            )

        return self


    # Apply feature transformations
    def transform(self, X):

        check_is_fitted(
            self,
            "output_features_"
        )

        if not isinstance(X, pd.DataFrame):

            raise TypeError(
                "Input must be a Pandas DataFrame."
            )

        if X.columns.tolist() != (
            self.feature_names_in_.tolist()
        ):

            raise ValueError(
                "Input feature columns do not match."
            )

        # Preserve original input data
        transformed_df = X.copy()

        # Log transformation
        if (
            "log_transaction_amount"
            in self.output_features_
        ):

            transformed_df[
                "log_transaction_amount"
            ] = np.log1p(
                X["transaction_amount"]
            )

        # Amount-risk interaction
        if (
            "amount_risk_interaction"
            in self.output_features_
        ):

            transformed_df[
                "amount_risk_interaction"
            ] = (
                X["transaction_amount"] *
                X["location_risk_score"]
            )

        # International amount interaction
        if (
            "international_amount"
            in self.output_features_
        ):

            transformed_df[
                "international_amount"
            ] = (
                X["transaction_amount"] *
                X["is_international"]
            )

        # Amount-frequency interaction
        if (
            "amount_frequency_interaction"
            in self.output_features_
        ):

            transformed_df[
                "amount_frequency_interaction"
            ] = (
                X["transaction_amount"] *
                X["num_transactions_last_24h"]
            )

        # Account age conversion
        if (
            "account_age_years"
            in self.output_features_
        ):

            transformed_df[
                "account_age_years"
            ] = (
                X["account_age_days"] / 365.25
            )

        # Account age grouping
        if (
            "account_age_group"
            in self.output_features_
        ):

            transformed_df[
                "account_age_group"
            ] = pd.cut(
                X["account_age_days"],
                bins=[
                    0, 365, 1095,
                    1825, 3650, np.inf
                ],
                labels=[
                    "0-1 years",
                    "1-3 years",
                    "3-5 years",
                    "5-10 years",
                    "10+ years"
                ],
                include_lowest=True,
                ordered=True
            )

        # High-value transaction indicator
        if (
            "high_value_transaction"
            in self.output_features_
        ):

            transformed_df[
                "high_value_transaction"
            ] = (
                X["transaction_amount"] >
                self.high_value_threshold_
            ).astype(int)

        # Return only requested features
        return transformed_df[
            self.output_features_
        ].copy()


    # Return output feature names
    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(
            self,
            "output_features_"
        )

        return np.asarray(
            self.output_features_,
            dtype=object
        )


# Create full feature engineering transformer
aml_feature_engineer = AMLFeatureEngineer()

# Fit and transform training data
automated_engineered_train = (
    aml_feature_engineer.fit_transform(
        X_train
    )
)

# Compare automated and manual engineering
automated_manual_match = (
    automated_engineered_train.equals(
        feature_engineering_train
    )
)

# Validate learned threshold
automated_threshold_valid = np.isclose(
    aml_feature_engineer.high_value_threshold_,
    high_value_threshold
)

# Validate automated dimensions
automated_dimensions_valid = (
    automated_engineered_train.shape ==
    (len(X_train), 15)
)

# Verify row indices
automated_indices_valid = (
    automated_engineered_train.index.equals(
        X_train.index
    )
)

# Verify output feature names
automated_feature_names_valid = (
    aml_feature_engineer
    .get_feature_names_out()
    .tolist()
    ==
    feature_engineering_train.columns.tolist()
)


# Validate transformer cloning
cloned_feature_engineer = clone(
    aml_feature_engineer
)

cloned_transformer_unfitted = (
    not hasattr(
        cloned_feature_engineer,
        "high_value_threshold_"
    )
)


# Create reusable feature engineering pipeline
def create_aml_feature_pipeline(
    selected_features,
    scaling_method="standard"
):

    # Define available numerical transformers
    available_scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler()
    }

    if scaling_method not in available_scalers:

        raise ValueError(
            f"Unsupported scaler: {scaling_method}"
        )

    # Identify selected numerical features
    selected_numerical = [
        feature
        for feature in engineered_numerical_features
        if feature in selected_features
    ]

    # Identify selected categorical features
    selected_categorical = [
        feature
        for feature in engineered_categorical_features
        if feature in selected_features
    ]

    # Identify selected binary features
    selected_binary = [
        feature
        for feature in engineered_binary_features
        if feature in selected_features
    ]

    # Create preprocessing transformer
    aml_preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                available_scalers[scaling_method],
                selected_numerical
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None
                ),
                selected_categorical
            ),
            (
                "binary",
                "passthrough",
                selected_binary
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # Combine feature engineering and preprocessing
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                AMLFeatureEngineer(
                    selected_features=tuple(
                        selected_features
                    )
                )
            ),
            (
                "preprocessing",
                aml_preprocessor
            )
        ]
    )


# Expected dimensions after categorical encoding
expected_pipeline_feature_counts = {
    "A_Original_Baseline": 15,
    "B_Full_Engineered": 26,
    "C_Selected_Engineered": 25,
    "D_Without_Location_Risk": 23,
    "E_Without_Previous_Activity": 24,
    "F_Without_Risk_And_Previous_Activity": 22,
    "G_Without_Unverified_Features": 20,
    "H_Without_Rule_Driving_Features": 16,
    "I_Log_Amount_Replacement": 15
}


# Store pipeline configurations
aml_feature_pipelines = {}

# Store validation results
feature_pipeline_results = []


# Validate all nine feature configurations
for experiment_name, selected_features in (
    ablation_configurations.items()
):

    # Create independent pipeline
    current_feature_pipeline = (
        create_aml_feature_pipeline(
            selected_features,
            scaling_method="standard"
        )
    )

    # Fit and transform training data only
    current_pipeline_output = (
        current_feature_pipeline.fit_transform(
            X_train
        )
    )

    # Retrieve output feature names
    current_pipeline_names = (
        current_feature_pipeline
        .get_feature_names_out()
    )

    # Validate output dimensions
    pipeline_dimensions_valid = (
        current_pipeline_output.shape ==
        (
            len(X_train),
            expected_pipeline_feature_counts[
                experiment_name
            ]
        )
    )

    # Check missing values
    pipeline_missing_values = (
        pd.isna(current_pipeline_output).sum()
    )

    # Check infinite values
    pipeline_finite_values = np.isfinite(
        current_pipeline_output
    ).all()

    # Check duplicate feature names
    pipeline_duplicate_names = (
        len(current_pipeline_names) -
        len(set(current_pipeline_names))
    )

    # Verify excluded columns
    pipeline_excluded_columns_valid = (
        "is_suspicious" not in current_pipeline_names
        and
        "transaction_id" not in current_pipeline_names
    )

    # Retrieve fitted feature engineering step
    fitted_engineer = (
        current_feature_pipeline.named_steps[
            "feature_engineering"
        ]
    )

    # Verify selected raw features
    pipeline_selected_features_valid = (
        fitted_engineer.output_features_ ==
        selected_features
    )

    # Verify feature engineering output
    pipeline_manual_match = (
        fitted_engineer.transform(X_train)
        .equals(
            feature_engineering_train[
                selected_features
            ]
        )
    )

    # Validate learned threshold
    if "high_value_transaction" in selected_features:

        pipeline_threshold_valid = np.isclose(
            fitted_engineer.high_value_threshold_,
            high_value_threshold
        )

    else:

        pipeline_threshold_valid = (
            fitted_engineer.high_value_threshold_
            is None
        )

    # Combine validation conditions
    pipeline_validation_passed = all([
        pipeline_dimensions_valid,
        pipeline_missing_values == 0,
        pipeline_finite_values,
        pipeline_duplicate_names == 0,
        pipeline_excluded_columns_valid,
        pipeline_selected_features_valid,
        pipeline_manual_match,
        pipeline_threshold_valid
    ])

    assert pipeline_validation_passed, (
        f"Pipeline validation failed: "
        f"{experiment_name}"
    )

    # Store an unfitted pipeline for future training
    aml_feature_pipelines[
        experiment_name
    ] = clone(
        current_feature_pipeline
    )

    # Store experiment validation results
    feature_pipeline_results.append({
        "Experiment": experiment_name,
        "Raw_Features": len(selected_features),
        "Encoded_Features":
            current_pipeline_output.shape[1],
        "Rows": current_pipeline_output.shape[0],
        "Manual_Match": pipeline_manual_match,
        "Missing_Values": pipeline_missing_values,
        "Finite_Values": pipeline_finite_values,
        "Validation_Passed":
            pipeline_validation_passed
    })


# Create validation summary
feature_pipeline_summary = pd.DataFrame(
    feature_pipeline_results
)


# Verify all configurations
all_feature_pipelines_valid = (
    feature_pipeline_summary[
        "Validation_Passed"
    ].all()
)

# Verify stored pipelines are unfitted
stored_feature_pipelines_unfitted = all(
    not hasattr(
        pipeline.named_steps[
            "feature_engineering"
        ],
        "output_features_"
    )
    for pipeline in aml_feature_pipelines.values()
)

# Verify original training data
pipeline_original_training_preserved = (
    X_train.equals(
        df.loc[
            X_train.index,
            X_train.columns
        ]
    )
)

# Verify original testing data
pipeline_original_testing_preserved = (
    X_test.equals(
        df.loc[
            X_test.index,
            X_test.columns
        ]
    )
)


# Perform final assertions
assert automated_manual_match
assert automated_threshold_valid
assert automated_dimensions_valid
assert automated_indices_valid
assert automated_feature_names_valid
assert cloned_transformer_unfitted
assert all_feature_pipelines_valid
assert stored_feature_pipelines_unfitted
assert pipeline_original_training_preserved
assert pipeline_original_testing_preserved
assert len(aml_feature_pipelines) == 9


# Display verification summary
print("\n========== FEATURE ENGINEERING PIPELINE SUMMARY ==========")

print("\nCustom transformer:",
      type(aml_feature_engineer).__name__)

print("Original training dimensions:",
      X_train.shape)

print("Automated engineered dimensions:",
      automated_engineered_train.shape)

print("Manual and automated features match:",
      automated_manual_match)

print("Learned high-value threshold:",
      round(
          aml_feature_engineer.high_value_threshold_,
          6
      ))

print("Learned threshold valid:",
      automated_threshold_valid)

print("Output dimensions valid:",
      automated_dimensions_valid)

print("Output feature names valid:",
      automated_feature_names_valid)

print("Row indices preserved:",
      automated_indices_valid)

print("Cloned transformer unfitted:",
      cloned_transformer_unfitted)

print("\nFeature engineering pipeline configurations:")

print(
    feature_pipeline_summary
    .to_string(index=False)
)

print("\nPipeline validation results:")

print("Total pipelines:",
      len(aml_feature_pipelines))

print("All pipelines valid:",
      all_feature_pipelines_valid)

print("Stored pipelines unfitted:",
      stored_feature_pipelines_unfitted)

print("Original training data preserved:",
      pipeline_original_training_preserved)

print("Original testing data preserved:",
      pipeline_original_testing_preserved)

print("\nAvailable scaling methods:")

print("none")
print("standard")
print("minmax")
print("robust")

print("\nPipeline validation scaler: StandardScaler")

print("Final scaler selected: No")

print("Final feature subset selected: No")

print("Testing data transformed: No")

print("Predictive model trained: No")

print("Records removed: 0")

print("Dataset provenance verified: No")

print("\nFeature engineering pipelines completed successfully!")


# Step 9: Final feature engineering validation

# Create synthetic unseen transactions
synthetic_transactions = pd.DataFrame([
    {
        "account_age_days": 100,
        "transaction_amount": 500.0,
        "transaction_type": "PAYMENT",
        "device_type": "Mobile",
        "location_risk_score": 0.20,
        "num_transactions_last_24h": 3,
        "is_international": 0,
        "previous_suspicious_activity": 0
    },
    {
        "account_age_days": 2000,
        "transaction_amount": 7500.0,
        "transaction_type": "TRANSFER",
        "device_type": "Web",
        "location_risk_score": 0.65,
        "num_transactions_last_24h": 15,
        "is_international": 1,
        "previous_suspicious_activity": 0
    },
    {
        "account_age_days": 6000,
        "transaction_amount": 30000.0,
        "transaction_type": "NEW_TRANSACTION_TYPE",
        "device_type": "NEW_DEVICE_TYPE",
        "location_risk_score": 0.95,
        "num_transactions_last_24h": 60,
        "is_international": 1,
        "previous_suspicious_activity": 1
    }
])

# Match original input column order
synthetic_transactions = (
    synthetic_transactions[
        X_train.columns
    ]
)

# Preserve synthetic input for validation
synthetic_original_copy = (
    synthetic_transactions.copy()
)


# Validate synthetic feature engineering
synthetic_engineered = (
    aml_feature_engineer.transform(
        synthetic_transactions
    )
)

# Verify learned threshold is reused
synthetic_threshold_preserved = np.isclose(
    aml_feature_engineer.high_value_threshold_,
    high_value_threshold
)

# Verify expected high-value indicators
synthetic_high_value_valid = (
    synthetic_engineered[
        "high_value_transaction"
    ].tolist() == [0, 1, 1]
)

# Verify log transformation
synthetic_log_valid = np.allclose(
    synthetic_engineered[
        "log_transaction_amount"
    ],
    np.log1p(
        synthetic_transactions[
            "transaction_amount"
        ]
    )
)

# Verify amount-risk interaction
synthetic_risk_interaction_valid = np.allclose(
    synthetic_engineered[
        "amount_risk_interaction"
    ],
    synthetic_transactions[
        "transaction_amount"
    ] *
    synthetic_transactions[
        "location_risk_score"
    ]
)

# Verify age groups
synthetic_age_groups_valid = (
    synthetic_engineered[
        "account_age_group"
    ].tolist()
    ==
    [
        "0-1 years",
        "5-10 years",
        "10+ years"
    ]
)

# Verify synthetic dimensions
synthetic_dimensions_valid = (
    synthetic_engineered.shape == (3, 15)
)

# Verify original synthetic input is unchanged
synthetic_input_preserved = (
    synthetic_transactions.equals(
        synthetic_original_copy
    )
)

# Perform synthetic feature assertions
assert synthetic_threshold_preserved
assert synthetic_high_value_valid
assert synthetic_log_valid
assert synthetic_risk_interaction_valid
assert synthetic_age_groups_valid
assert synthetic_dimensions_valid
assert synthetic_input_preserved


# Define all available scaling methods
final_scaling_methods = [
    "none",
    "standard",
    "minmax",
    "robust"
]

# Store unfitted pipeline combinations
final_aml_pipelines = {}

# Store final validation results
final_feature_validation_results = []


# Validate all feature and scaler combinations
for experiment_name, selected_features in (
    ablation_configurations.items()
):

    for scaling_method in final_scaling_methods:

        # Create independent pipeline
        validation_pipeline = (
            create_aml_feature_pipeline(
                selected_features,
                scaling_method=scaling_method
            )
        )

        # Fit on training data only
        validation_train_output = (
            validation_pipeline.fit_transform(
                X_train
            )
        )

        # Retrieve fitted feature engineer
        validation_engineer = (
            validation_pipeline.named_steps[
                "feature_engineering"
            ]
        )

        # Record threshold before transformation
        threshold_before = (
            validation_engineer
            .high_value_threshold_
        )

        # Retrieve output feature names
        names_before = (
            validation_pipeline
            .get_feature_names_out()
        )

        # Transform synthetic unseen inputs
        validation_synthetic_output = (
            validation_pipeline.transform(
                synthetic_transactions
            )
        )

        # Retrieve threshold after transformation
        threshold_after = (
            validation_engineer
            .high_value_threshold_
        )

        # Verify threshold has not changed
        if threshold_before is None:

            threshold_unchanged = (
                threshold_after is None
            )

        else:

            threshold_unchanged = np.isclose(
                threshold_before,
                threshold_after
            )

        # Retrieve output feature names again
        names_after = (
            validation_pipeline
            .get_feature_names_out()
        )

        # Verify feature names remain consistent
        output_names_valid = np.array_equal(
            names_before,
            names_after
        )

        # Retrieve expected encoded feature count
        expected_columns = (
            expected_pipeline_feature_counts[
                experiment_name
            ]
        )

        # Verify training dimensions
        final_train_dimensions_valid = (
            validation_train_output.shape ==
            (
                len(X_train),
                expected_columns
            )
        )

        # Verify synthetic dimensions
        final_synthetic_dimensions_valid = (
            validation_synthetic_output.shape ==
            (
                len(synthetic_transactions),
                expected_columns
            )
        )

        # Check missing values
        final_pipeline_missing = (
            pd.isna(
                validation_train_output
            ).sum()
            +
            pd.isna(
                validation_synthetic_output
            ).sum()
        )

        # Check finite numerical values
        final_pipeline_finite = (
            np.isfinite(
                validation_train_output
            ).all()
            and
            np.isfinite(
                validation_synthetic_output
            ).all()
        )

        # Check duplicate feature names
        final_pipeline_duplicates = (
            len(names_after) -
            len(set(names_after))
        )

        # Identify encoded transaction type columns
        transaction_type_indices = [
            i
            for i, name in enumerate(names_after)
            if name.startswith(
                "transaction_type_"
            )
        ]

        # Identify encoded device type columns
        device_type_indices = [
            i
            for i, name in enumerate(names_after)
            if name.startswith(
                "device_type_"
            )
        ]

        # Verify unknown transaction type encoding
        unknown_transaction_valid = (
            len(transaction_type_indices) > 0
            and
            np.allclose(
                validation_synthetic_output[
                    2,
                    transaction_type_indices
                ],
                0
            )
        )

        # Verify unknown device type encoding
        unknown_device_valid = (
            len(device_type_indices) > 0
            and
            np.allclose(
                validation_synthetic_output[
                    2,
                    device_type_indices
                ],
                0
            )
        )

        # Verify repeated transformations
        repeated_synthetic_output = (
            validation_pipeline.transform(
                synthetic_transactions
            )
        )

        repeated_transformation_valid = (
            np.allclose(
                validation_synthetic_output,
                repeated_synthetic_output
            )
        )

        # Combine all validation conditions
        final_combination_valid = all([
            threshold_unchanged,
            output_names_valid,
            final_train_dimensions_valid,
            final_synthetic_dimensions_valid,
            final_pipeline_missing == 0,
            final_pipeline_finite,
            final_pipeline_duplicates == 0,
            unknown_transaction_valid,
            unknown_device_valid,
            repeated_transformation_valid
        ])

        # Stop if validation fails
        assert final_combination_valid, (
            f"Validation failed: "
            f"{experiment_name}, "
            f"{scaling_method}"
        )

        # Store unfitted pipeline configuration
        final_aml_pipelines[
            (experiment_name, scaling_method)
        ] = clone(
            validation_pipeline
        )

        # Store validation results
        final_feature_validation_results.append({
            "Experiment": experiment_name,
            "Scaler": scaling_method,
            "Encoded_Features": expected_columns,
            "Training_Rows":
                validation_train_output.shape[0],
            "Synthetic_Rows":
                validation_synthetic_output.shape[0],
            "Threshold_Unchanged":
                threshold_unchanged,
            "Unknown_Categories_Valid":
                unknown_transaction_valid
                and unknown_device_valid,
            "Missing_Values":
                final_pipeline_missing,
            "Validation_Passed":
                final_combination_valid
        })


# Create final validation summary
final_feature_validation_summary = (
    pd.DataFrame(
        final_feature_validation_results
    )
)


# Verify independent threshold learning
# Use two separate training subsets
lower_amount_subset = X_train.loc[
    X_train["transaction_amount"] <=
    X_train["transaction_amount"].median()
]

higher_amount_subset = X_train.loc[
    X_train["transaction_amount"] >
    X_train["transaction_amount"].median()
]

# Create independent transformers
lower_amount_engineer = AMLFeatureEngineer(
    selected_features=(
        "high_value_transaction",
    )
)

higher_amount_engineer = clone(
    lower_amount_engineer
)

# Fit independently
lower_amount_engineer.fit(
    lower_amount_subset
)

higher_amount_engineer.fit(
    higher_amount_subset
)

# Retrieve independently learned thresholds
lower_subset_threshold = (
    lower_amount_engineer
    .high_value_threshold_
)

higher_subset_threshold = (
    higher_amount_engineer
    .high_value_threshold_
)

# Verify threshold learning is independent
independent_thresholds_valid = (
    np.isclose(
        lower_subset_threshold,
        lower_amount_subset[
            "transaction_amount"
        ].quantile(0.95)
    )
    and
    np.isclose(
        higher_subset_threshold,
        higher_amount_subset[
            "transaction_amount"
        ].quantile(0.95)
    )
    and
    higher_subset_threshold >
    lower_subset_threshold
)


# Verify stored pipelines are unfitted
final_pipelines_unfitted = all(
    not hasattr(
        pipeline.named_steps[
            "feature_engineering"
        ],
        "output_features_"
    )
    for pipeline in final_aml_pipelines.values()
)

# Verify all combinations passed
all_final_combinations_valid = (
    final_feature_validation_summary[
        "Validation_Passed"
    ].all()
)

# Verify original training data
final_training_preserved = (
    X_train.equals(
        df.loc[
            X_train.index,
            X_train.columns
        ]
    )
)

# Verify original testing data
final_testing_preserved = (
    X_test.equals(
        df.loc[
            X_test.index,
            X_test.columns
        ]
    )
)

# Verify original engineered dataset
final_engineered_preserved = (
    automated_engineered_train.equals(
        feature_engineering_train
    )
)

# Verify synthetic inputs
final_synthetic_preserved = (
    synthetic_transactions.equals(
        synthetic_original_copy
    )
)

# Verify train-test separation
final_feature_split_overlap = len(
    X_train.index.intersection(
        X_test.index
    )
)

# Verify original transformer threshold
original_threshold_preserved = np.isclose(
    aml_feature_engineer.high_value_threshold_,
    high_value_threshold
)


# Perform final assertions
assert len(final_aml_pipelines) == 36
assert all_final_combinations_valid
assert independent_thresholds_valid
assert final_pipelines_unfitted
assert final_training_preserved
assert final_testing_preserved
assert final_engineered_preserved
assert final_synthetic_preserved
assert final_feature_split_overlap == 0
assert original_threshold_preserved


# Summarize results by scaler
scaler_validation_summary = (
    final_feature_validation_summary.groupby(
        "Scaler"
    )["Validation_Passed"].agg(
        Total_Configurations="count",
        Passed_Configurations="sum"
    )
)


# Display final verification summary
print("\n========== FINAL FEATURE ENGINEERING SUMMARY ==========")

print("\nSynthetic engineered transactions:")

print(
    synthetic_engineered[
        [
            "transaction_amount",
            "log_transaction_amount",
            "amount_risk_interaction",
            "account_age_group",
            "high_value_transaction"
        ]
    ].round(6).to_string(index=False)
)

print("\nSynthetic input validation:")

print("Synthetic input dimensions:",
      synthetic_transactions.shape)

print("Synthetic engineered dimensions:",
      synthetic_engineered.shape)

print("High-value indicators valid:",
      synthetic_high_value_valid)

print("Log transformation valid:",
      synthetic_log_valid)

print("Amount-risk interaction valid:",
      synthetic_risk_interaction_valid)

print("Account age groups valid:",
      synthetic_age_groups_valid)

print("Learned threshold preserved:",
      synthetic_threshold_preserved)

print("\nPipeline validation by scaler:")

print(
    scaler_validation_summary
    .to_string()
)

print("\nIndependent threshold learning:")

print("Original training threshold:",
      round(high_value_threshold, 6))

print("Lower amount subset threshold:",
      round(lower_subset_threshold, 6))

print("Higher amount subset threshold:",
      round(higher_subset_threshold, 6))

print("Independent thresholds valid:",
      independent_thresholds_valid)

print("\nFinal validation results:")

print("Original features:",
      X_train.shape[1])

print("Engineered features created:",
      feature_engineering_train.shape[1] -
      X_train.shape[1])

print("Full engineered dimensions:",
      feature_engineering_train.shape)

print("Provisional selected dimensions:",
      provisional_feature_train.shape)

print("Feature configurations:",
      len(ablation_configurations))

print("Scaling methods:",
      len(final_scaling_methods))

print("Total pipeline combinations:",
      len(final_aml_pipelines))

print("All pipeline combinations valid:",
      all_final_combinations_valid)

print("Unknown categories handled:",
      final_feature_validation_summary[
          "Unknown_Categories_Valid"
      ].all())

print("All learned thresholds unchanged:",
      final_feature_validation_summary[
          "Threshold_Unchanged"
      ].all())

print("Stored pipelines unfitted:",
      final_pipelines_unfitted)

print("Original training data preserved:",
      final_training_preserved)

print("Original testing data preserved:",
      final_testing_preserved)

print("Full engineered dataset preserved:",
      final_engineered_preserved)

print("Synthetic inputs preserved:",
      final_synthetic_preserved)

print("Overlapping train-test indices:",
      final_feature_split_overlap)

print("Total missing values:",
      final_feature_validation_summary[
          "Missing_Values"
      ].sum())

print("\nFeature engineering status:")

print("Manual feature engineering: Completed")

print("Automated feature engineering: Completed")

print("Feature relevance analysis: Completed")

print("Ablation configurations: Prepared")

print("Model-based ablation performed: No")

print("Final feature subset selected: No")

print("Final scaler selected: No")

print("Testing data transformed: No")

print("Class resampling performed: No")

print("Predictive model trained: No")

print("Records removed: 0")

print("Dataset provenance verified: No")

print("\nPhase 7: Feature Engineering completed successfully!")


# ============================================================
# PHASE 8: CLASS IMBALANCE HANDLING
# STEP 1: CHECK TRAINING DATA CLASS DISTRIBUTION
# ============================================================

print("\n========== PHASE 8: CLASS IMBALANCE HANDLING ==========")

target_column = "is_suspicious"

# Count the records in each class
class_counts = train_df[target_column].value_counts().sort_index()

# Calculate the percentage of each class
class_percentages = train_df[target_column].value_counts(
    normalize=True
).sort_index() * 100

print("\nClass Counts:")
print(class_counts)

print("\nClass Percentages:")
print(class_percentages.round(2))

# Identify majority and minority classes
majority_class = class_counts.idxmax()
minority_class = class_counts.idxmin()

majority_count = class_counts.max()
minority_count = class_counts.min()

# Calculate imbalance ratio
imbalance_ratio = majority_count / minority_count

print("\nMajority Class:", majority_class)
print("Minority Class:", minority_class)
print("Majority Count:", majority_count)
print("Minority Count:", minority_count)
print("Imbalance Ratio:", round(imbalance_ratio, 2))

print("\n========== PHASE 8 STEP 1 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 2: CALCULATE CLASS WEIGHTS
# ============================================================

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

print("\n========== PHASE 8 STEP 2: CLASS WEIGHTS ==========")

# Identify the unique classes in the training target
classes = np.unique(train_df[target_column])

# Calculate balanced class weights using training data only
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df[target_column]
)

# Convert results into a dictionary
class_weight_dict = dict(zip(classes, class_weights))

print("\nCalculated Class Weights:")

for class_label, weight in class_weight_dict.items():
    print(f"Class {class_label}: {weight:.4f}")

print("\nClass Weight Interpretation:")
print("Class 0 (Non-suspicious):", round(class_weight_dict[0], 4))
print("Class 1 (Suspicious):", round(class_weight_dict[1], 4))

print("\n========== PHASE 8 STEP 2 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 3: RANDOM OVERSAMPLING
# ============================================================

from imblearn.over_sampling import RandomOverSampler

print("\n========== PHASE 8 STEP 3: RANDOM OVERSAMPLING ==========")

# Separate training features and target
X_train_original = train_df.drop(columns=[target_column])
y_train_original = train_df[target_column]

# Create the Random Oversampler
random_oversampler = RandomOverSampler(
    sampling_strategy="auto",
    random_state=42
)

# Apply oversampling only to training data
X_train_oversampled, y_train_oversampled = random_oversampler.fit_resample(
    X_train_original,
    y_train_original
)

# Display class distribution before and after oversampling
print("\nBefore Oversampling:")
print(y_train_original.value_counts().sort_index())

print("\nAfter Oversampling:")
print(y_train_oversampled.value_counts().sort_index())

# Display dataset dimensions
print("\nOriginal Training Shape:", X_train_original.shape)
print("Oversampled Training Shape:", X_train_oversampled.shape)

# Validate the results
assert len(X_train_oversampled) == len(y_train_oversampled)
assert y_train_oversampled.value_counts().nunique() == 1
assert len(X_train_oversampled) > len(X_train_original)

print("\nTest dataset was not passed to RandomOverSampler.")

print("\n========== PHASE 8 STEP 3 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 4: RANDOM UNDERSAMPLING
# ============================================================

from imblearn.under_sampling import RandomUnderSampler

print("\n========== PHASE 8 STEP 4: RANDOM UNDERSAMPLING ==========")

# Create the Random Undersampler
random_undersampler = RandomUnderSampler(
    sampling_strategy="auto",
    random_state=42
)

# Apply undersampling only to original training data
X_train_undersampled, y_train_undersampled = random_undersampler.fit_resample(
    X_train_original,
    y_train_original
)

# Display class distribution before and after undersampling
print("\nBefore Undersampling:")
print(y_train_original.value_counts().sort_index())

print("\nAfter Undersampling:")
print(y_train_undersampled.value_counts().sort_index())

# Display dataset dimensions
print("\nOriginal Training Shape:", X_train_original.shape)
print("Undersampled Training Shape:", X_train_undersampled.shape)

# Validate the results
assert len(X_train_undersampled) == len(y_train_undersampled)
assert y_train_undersampled.value_counts().nunique() == 1
assert len(X_train_undersampled) < len(X_train_original)

print("\nTest dataset was not passed to RandomUnderSampler.")

print("\n========== PHASE 8 STEP 4 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 5: COMPARE IMBALANCE HANDLING TECHNIQUES
# ============================================================

print("\n========== PHASE 8 STEP 5: TECHNIQUE COMPARISON ==========")

comparison_data = {
    "Original": y_train_original,
    "Oversampling": y_train_oversampled,
    "Undersampling": y_train_undersampled
}

for technique, target_data in comparison_data.items():

    print(f"\n{technique}")

    print("Total Records:", len(target_data))

    print(
        "Class Distribution:\n",
        target_data.value_counts().sort_index()
    )

    print(
        "Class Percentages:\n",
        (target_data.value_counts(normalize=True).sort_index() * 100).round(2)
    )

print("\nClass Weighting:")
print("Class 0:", round(class_weight_dict[0], 4))
print("Class 1:", round(class_weight_dict[1], 4))
print("Dataset size remains:", len(y_train_original))

print("\n========== PHASE 8 STEP 5 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 6: SMOTENC
# ============================================================

from imblearn.over_sampling import SMOTENC
import pandas as pd
import numpy as np

print("\n========== PHASE 8 STEP 6: SMOTENC ==========")

# Identify categorical columns
categorical_features = [
    "transaction_type",
    "device_type",
    "is_international",
    "previous_suspicious_activity"
]

# Identify categorical column positions
categorical_indices = [
    X_train_original.columns.get_loc(column)
    for column in categorical_features
]

print("\nCategorical Features:")
print(categorical_features)

print("\nCategorical Feature Indices:")
print(categorical_indices)

# Create SMOTENC
smotenc = SMOTENC(
    categorical_features=categorical_indices,
    sampling_strategy="auto",
    random_state=42
)

# Apply SMOTENC only to original training data
X_train_smotenc, y_train_smotenc = smotenc.fit_resample(
    X_train_original,
    y_train_original
)

# Display class distribution
print("\nBefore SMOTENC:")
print(y_train_original.value_counts().sort_index())

print("\nAfter SMOTENC:")
print(y_train_smotenc.value_counts().sort_index())

# Display dimensions
print("\nOriginal Training Shape:", X_train_original.shape)
print("SMOTENC Training Shape:", X_train_smotenc.shape)

# Validate categorical values
print("\nCategorical Feature Validation:")

for column in categorical_features:
    original_values = set(X_train_original[column].unique())
    generated_values = set(X_train_smotenc[column].unique())

    valid = generated_values.issubset(original_values)

    print(f"{column}: {valid}")

    assert valid, f"Unexpected category found in {column}"

# Check numerical values
numeric_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

print("\nNumerical Feature Validation:")

for column in numeric_features:
    values = X_train_smotenc[column]

    print(
        f"{column}: Minimum={values.min():.4f}, "
        f"Maximum={values.max():.4f}, "
        f"Missing={values.isna().sum()}"
    )

    assert np.isfinite(values).all()

# Check integer-valued features
integer_features = [
    "account_age_days",
    "num_transactions_last_24h"
]

print("\nNon-integer Synthetic Values:")

for column in integer_features:
    non_integer_count = (
        ~np.isclose(
            X_train_smotenc[column] % 1,
            0
        )
    ).sum()

    print(f"{column}: {non_integer_count}")

# Final checks
assert len(X_train_smotenc) == len(y_train_smotenc)
assert y_train_smotenc.value_counts().nunique() == 1

print("\nTest dataset was not passed to SMOTENC.")

print("\n========== PHASE 8 STEP 6 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 7: COMPARE RESAMPLING TECHNIQUES
# ============================================================

print("\n========== PHASE 8 STEP 7: RESAMPLING COMPARISON ==========")

resampling_datasets = {
    "Original": (X_train_original, y_train_original),
    "Random Oversampling": (X_train_oversampled, y_train_oversampled),
    "Random Undersampling": (X_train_undersampled, y_train_undersampled),
    "SMOTENC": (X_train_smotenc, y_train_smotenc)
}

comparison_results = []

for technique, (X_data, y_data) in resampling_datasets.items():

    class_counts = y_data.value_counts().sort_index()

    comparison_results.append({
        "Technique": technique,
        "Total Records": len(X_data),
        "Features": X_data.shape[1],
        "Class 0": class_counts.get(0, 0),
        "Class 1": class_counts.get(1, 0),
        "Balanced": class_counts.nunique() == 1
    })

comparison_df = pd.DataFrame(comparison_results)

print("\nResampling Comparison:")
print(comparison_df.to_string(index=False))

# Verify all datasets have the same feature columns
for technique, (X_data, y_data) in resampling_datasets.items():
    assert list(X_data.columns) == list(X_train_original.columns)
    assert len(X_data) == len(y_data)

print("\nAll datasets have consistent feature columns.")
print("Original training dataset remains unchanged.")
print("Test dataset remains untouched.")

print("\n========== PHASE 8 STEP 7 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 8: FINAL TRAINING STRATEGY CONFIGURATION
# ============================================================

print("\n========== PHASE 8 STEP 8: TRAINING STRATEGIES ==========")

training_strategies = {
    "Baseline": {
        "features": X_train_original,
        "target": y_train_original,
        "class_weight": None
    },

    "Class Weighting": {
        "features": X_train_original,
        "target": y_train_original,
        "class_weight": "balanced"
    },

    "Random Oversampling": {
        "features": X_train_oversampled,
        "target": y_train_oversampled,
        "class_weight": None
    },

    "Random Undersampling": {
        "features": X_train_undersampled,
        "target": y_train_undersampled,
        "class_weight": None
    },

    "SMOTENC": {
        "features": X_train_smotenc,
        "target": y_train_smotenc,
        "class_weight": None
    }
}

for strategy_name, strategy in training_strategies.items():

    print(f"\nStrategy: {strategy_name}")
    print("Features Shape:", strategy["features"].shape)
    print("Target Shape:", strategy["target"].shape)
    print("Class Weight:", strategy["class_weight"])

print("\nNumber of Training Strategies:", len(training_strategies))

print("\nOriginal training data preserved:", len(X_train_original) == 40000)
print("Test dataset untouched by resampling.")

print("\n========== PHASE 8 STEP 8 COMPLETED ==========")


# ============================================================
# PHASE 8 - STEP 9: FINAL VALIDATION
# ============================================================

print("\n========== PHASE 8 STEP 9: FINAL VALIDATION ==========")

# 1. Verify original training data size
assert X_train_original.shape == (40000, 8)
assert len(y_train_original) == 40000

# 2. Verify original class distribution
assert y_train_original.value_counts().to_dict() == {
    0: 28438,
    1: 11562
}

# 3. Verify Random Oversampling
assert X_train_oversampled.shape == (56876, 8)
assert y_train_oversampled.value_counts().nunique() == 1

# 4. Verify Random Undersampling
assert X_train_undersampled.shape == (23124, 8)
assert y_train_undersampled.value_counts().nunique() == 1

# 5. Verify SMOTENC
assert X_train_smotenc.shape == (56876, 8)
assert y_train_smotenc.value_counts().nunique() == 1

# 6. Verify feature consistency
for X_data, y_data in [
    (X_train_original, y_train_original),
    (X_train_oversampled, y_train_oversampled),
    (X_train_undersampled, y_train_undersampled),
    (X_train_smotenc, y_train_smotenc)
]:
    assert list(X_data.columns) == list(X_train_original.columns)
    assert len(X_data) == len(y_data)
    assert X_data.isnull().sum().sum() == 0

# 7. Verify class weights
assert class_weight_dict[1] > class_weight_dict[0]

# 8. Verify all five training strategies
assert len(training_strategies) == 5

print("\nOriginal Training Data: PASSED")
print("Random Oversampling: PASSED")
print("Random Undersampling: PASSED")
print("SMOTENC: PASSED")
print("Feature Consistency: PASSED")
print("Class Weights: PASSED")
print("Training Strategies: PASSED")

print("\n========== PHASE 8 FINAL VALIDATION PASSED ==========")

# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 1: VERIFY DATA BEFORE MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - MODEL TRAINING")
print("STEP 1 - DATA VERIFICATION")
print("=" * 60)

print("\nOriginal Training Data:")
print("X_train_original:", X_train_original.shape)
print("y_train_original:", y_train_original.shape)

print("\nTest Data:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train_original.value_counts().sort_index())

print("\nTest Target Distribution:")
print(y_test.value_counts().sort_index())

print("\nFeature Columns:")
print(list(X_train_original.columns))

print("\nMissing Values:")
print("Training:", X_train_original.isnull().sum().sum())
print("Test:", X_test.isnull().sum().sum())

print("\nPhase 9 Step 1 completed.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 2: LOGISTIC REGRESSION - BASELINE MODEL
# ============================================================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

print("\n" + "=" * 60)
print("PHASE 9 - STEP 2: LOGISTIC REGRESSION")
print("=" * 60)

# 1. Separate numerical and categorical features

numerical_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

categorical_features = [
    "transaction_type",
    "device_type",
    "is_international",
    "previous_suspicious_activity"
]

# 2. Create preprocessing steps

numerical_transformer = StandardScaler()

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore"
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 3. Create Logistic Regression pipeline

logistic_regression_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]
)

# 4. Train using original training data only

print("\nTraining Logistic Regression...")

logistic_regression_model.fit(
    X_train_original,
    y_train_original
)

# 5. Verify model training

print("\nLogistic Regression training completed!")

print(
    "\nNumber of transformed features:",
    len(
        logistic_regression_model
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )
)

print(
    "\nModel coefficient shape:",
    logistic_regression_model
    .named_steps["classifier"]
    .coef_.shape
)

print(
    "\nModel intercept:",
    logistic_regression_model
    .named_steps["classifier"]
    .intercept_
)

print("\nStep 2 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 3: GENERATE LOGISTIC REGRESSION PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 3: GENERATING PREDICTIONS")
print("=" * 60)

# Generate predictions on the held-out test set
y_pred_logistic = logistic_regression_model.predict(X_test)

# Generate probability scores
y_probability_logistic = (
    logistic_regression_model.predict_proba(X_test)
)

# Display first 10 predictions
print("\nFirst 10 Predicted Classes:")
print(y_pred_logistic[:10])

print("\nFirst 10 Actual Classes:")
print(y_test.iloc[:10].to_numpy())

print("\nFirst 10 Prediction Probabilities:")
print(y_probability_logistic[:10])

# Count predicted classes
print("\nPredicted Class Distribution:")
print(
    pd.Series(y_pred_logistic)
    .value_counts()
    .sort_index()
)

print("\nStep 3 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 4: STORE PREDICTION RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 4: PREDICTION RESULTS")
print("=" * 60)

logistic_results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred_logistic,
    "probability_not_suspicious": y_probability_logistic[:, 0],
    "probability_suspicious": y_probability_logistic[:, 1]
})

print("\nFirst 10 Prediction Results:")
print(logistic_results.head(10))

print("\nPrediction Results Shape:")
print(logistic_results.shape)

print("\nChecking Missing Values:")
print(logistic_results.isnull().sum())

print("\nStep 4 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 5: RANDOM FOREST MODEL
# ============================================================

from sklearn.ensemble import RandomForestClassifier

print("\n" + "=" * 60)
print("PHASE 9 - STEP 5: RANDOM FOREST")
print("=" * 60)

# Create Random Forest model

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numerical_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"),
                 categorical_features)
            ]
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]
)

# Train Random Forest

print("\nTraining Random Forest...")

random_forest_model.fit(
    X_train_original,
    y_train_original
)

print("\nRandom Forest training completed!")

# Verify model configuration

rf_classifier = random_forest_model.named_steps["classifier"]

print("\nNumber of Decision Trees:", rf_classifier.n_estimators)
print("Class Weight:", rf_classifier.class_weight)
print("Maximum Tree Depth:", rf_classifier.max_depth)

print("\nStep 5 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 6: RANDOM FOREST PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 6: RANDOM FOREST PREDICTIONS")
print("=" * 60)

# Generate predicted classes
y_pred_rf = random_forest_model.predict(X_test)

# Generate prediction probabilities
y_probability_rf = random_forest_model.predict_proba(X_test)

# Display first 10 predictions
print("\nFirst 10 Predicted Classes:")
print(y_pred_rf[:10])

print("\nFirst 10 Actual Classes:")
print(y_test.iloc[:10].to_numpy())

print("\nFirst 10 Prediction Probabilities:")
print(y_probability_rf[:10])

# Count predicted classes
print("\nPredicted Class Distribution:")
print(
    pd.Series(y_pred_rf)
    .value_counts()
    .sort_index()
)

print("\nStep 6 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 7: STORE RANDOM FOREST RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 7: RANDOM FOREST RESULTS")
print("=" * 60)

random_forest_results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred_rf,
    "probability_not_suspicious": y_probability_rf[:, 0],
    "probability_suspicious": y_probability_rf[:, 1]
})

print("\nFirst 10 Random Forest Results:")
print(random_forest_results.head(10))

print("\nResults Shape:")
print(random_forest_results.shape)

print("\nMissing Values:")
print(random_forest_results.isnull().sum())

print("\nStep 7 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 8: CHECK XGBOOST AVAILABILITY
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 8: XGBOOST AVAILABILITY")
print("=" * 60)

import importlib.util
from importlib.metadata import version, PackageNotFoundError

if importlib.util.find_spec("xgboost") is not None:
    print("\nXGBoost is already installed.")

    try:
        print("XGBoost version:", version("xgboost"))
    except PackageNotFoundError:
        print("Version information is unavailable.")

else:
    print("\nXGBoost is not installed.")
    print("We need to install it before training the model.")

print("\nStep 8 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 10: XGBOOST MODEL
# ============================================================

from xgboost import XGBClassifier

print("\n" + "=" * 60)
print("PHASE 9 - STEP 10: XGBOOST")
print("=" * 60)

# Create XGBoost pipeline

xgboost_model = Pipeline(
    steps=[
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numerical_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"),
                 categorical_features)
            ]
        )),
        ("classifier", XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=1,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

# Train XGBoost

print("\nTraining XGBoost...")

xgboost_model.fit(
    X_train_original,
    y_train_original
)

print("\nXGBoost training completed!")

# Verify model configuration

xgb_classifier = xgboost_model.named_steps["classifier"]

print("\nNumber of Boosting Trees:", xgb_classifier.n_estimators)
print("Learning Rate:", xgb_classifier.learning_rate)
print("Maximum Tree Depth:", xgb_classifier.max_depth)
print("Scale Positive Weight:", xgb_classifier.scale_pos_weight)
print("Objective:", xgb_classifier.objective)

print("\nStep 10 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 11: XGBOOST PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 11: XGBOOST PREDICTIONS")
print("=" * 60)

# Generate predicted classes
y_pred_xgb = xgboost_model.predict(X_test)

# Generate probability scores
y_probability_xgb = xgboost_model.predict_proba(X_test)

# Display first 10 predictions
print("\nFirst 10 Predicted Classes:")
print(y_pred_xgb[:10])

print("\nFirst 10 Actual Classes:")
print(y_test.iloc[:10].to_numpy())

print("\nFirst 10 Prediction Probabilities:")
print(y_probability_xgb[:10])

# Count predicted classes
print("\nPredicted Class Distribution:")
print(
    pd.Series(y_pred_xgb)
    .value_counts()
    .sort_index()
)

print("\nStep 11 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 12: STORE XGBOOST RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 12: XGBOOST RESULTS")
print("=" * 60)

xgboost_results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred_xgb,
    "probability_not_suspicious": y_probability_xgb[:, 0],
    "probability_suspicious": y_probability_xgb[:, 1]
})

print("\nFirst 10 XGBoost Results:")
print(xgboost_results.head(10))

print("\nResults Shape:")
print(xgboost_results.shape)

print("\nMissing Values:")
print(xgboost_results.isnull().sum())

print("\nStep 12 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 13: CONSOLIDATE MODEL RESULTS
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 13: MODEL RESULTS COMPARISON")
print("=" * 60)

# Combine predictions from all three models

all_model_results = pd.DataFrame({
    "actual": y_test.to_numpy(),

    "logistic_regression_prediction": y_pred_logistic,
    "logistic_regression_probability": y_probability_logistic[:, 1],

    "random_forest_prediction": y_pred_rf,
    "random_forest_probability": y_probability_rf[:, 1],

    "xgboost_prediction": y_pred_xgb,
    "xgboost_probability": y_probability_xgb[:, 1]
})

# Display first 10 records

print("\nCombined Model Results:")
print(all_model_results.head(10))

# Verify shape

print("\nCombined Results Shape:")
print(all_model_results.shape)

# Check missing values

print("\nMissing Values:")
print(all_model_results.isnull().sum())

# Compare predicted class distributions

print("\nPredicted Class Counts:")

for model_name, column in [
    ("Logistic Regression", "logistic_regression_prediction"),
    ("Random Forest", "random_forest_prediction"),
    ("XGBoost", "xgboost_prediction")
]:
    print(f"\n{model_name}:")
    print(
        all_model_results[column]
        .value_counts()
        .sort_index()
    )

# Verify all models used the same actual labels

assert (
    all_model_results["actual"].to_numpy()
    == y_test.to_numpy()
).all()

print("\nAll models use the same actual test labels.")

print("\nStep 13 completed successfully.")


# ============================================================
# PHASE 9: MODEL TRAINING
# STEP 14: FINAL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("PHASE 9 - STEP 14: FINAL VALIDATION")
print("=" * 60)

# 1. Verify trained models
assert logistic_regression_model is not None
assert random_forest_model is not None
assert xgboost_model is not None

print("\nAll three models are available.")

# 2. Verify prediction lengths
assert len(y_pred_logistic) == len(y_test)
assert len(y_pred_rf) == len(y_test)
assert len(y_pred_xgb) == len(y_test)

print("All prediction lengths are correct.")

# 3. Verify probability shapes
assert y_probability_logistic.shape == (len(y_test), 2)
assert y_probability_rf.shape == (len(y_test), 2)
assert y_probability_xgb.shape == (len(y_test), 2)

print("All probability shapes are correct.")

# 4. Verify probability values
for name, probabilities in [
    ("Logistic Regression", y_probability_logistic),
    ("Random Forest", y_probability_rf),
    ("XGBoost", y_probability_xgb)
]:
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert abs(probabilities.sum(axis=1) - 1).max() < 1e-5

    print(f"{name}: Probability validation passed.")

# 5. Verify combined results
assert all_model_results.shape == (len(y_test), 7)
assert all_model_results.isnull().sum().sum() == 0

print("\nCombined results validation passed.")

# 6. Final summary

print("\nModels trained:")
print("1. Logistic Regression")
print("2. Random Forest")
print("3. XGBoost")

print("\nTest transactions:", len(y_test))
print("Combined result records:", len(all_model_results))

print("\nPHASE 9 MODEL TRAINING COMPLETED SUCCESSFULLY.")


# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 1: BASIC EVALUATION METRICS
# ============================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("\n" + "=" * 60)
print("PHASE 10 - STEP 1: BASIC MODEL EVALUATION")
print("=" * 60)

# Store predictions from all models

model_predictions = {
    "Logistic Regression": y_pred_logistic,
    "Random Forest": y_pred_rf,
    "XGBoost": y_pred_xgb
}

# Store evaluation results

evaluation_data = []

for model_name, predictions in model_predictions.items():

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    evaluation_data.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

# Create comparison DataFrame

evaluation_results = pd.DataFrame(evaluation_data)

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPARISON")
print("=" * 60)

print(
    evaluation_results.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)

print("\nStep 1 completed successfully.")

# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 2: CONFUSION MATRICES
# ============================================================

from sklearn.metrics import confusion_matrix

print("\n" + "=" * 60)
print("PHASE 10 - STEP 2: CONFUSION MATRICES")
print("=" * 60)

model_predictions = {
    "Logistic Regression": y_pred_logistic,
    "Random Forest": y_pred_rf,
    "XGBoost": y_pred_xgb
}

confusion_matrices = {}

for model_name, predictions in model_predictions.items():

    cm = confusion_matrix(y_test, predictions)

    tn, fp, fn, tp = cm.ravel()

    confusion_matrices[model_name] = cm

    print(f"\n{model_name}")
    print("-" * 40)

    print("Confusion Matrix:")
    print(cm)

    print(f"\nTrue Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives  (TP): {tp}")

print("\nStep 2 completed successfully.")

# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 3: ROC-AUC AND PR-AUC
# ============================================================

from sklearn.metrics import roc_auc_score, average_precision_score

print("\n" + "=" * 60)
print("PHASE 10 - STEP 3: ROC-AUC AND PR-AUC")
print("=" * 60)

model_probabilities = {
    "Logistic Regression": y_probability_logistic[:, 1],
    "Random Forest": y_probability_rf[:, 1],
    "XGBoost": y_probability_xgb[:, 1]
}

auc_data = []

for model_name, probabilities in model_probabilities.items():

    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    auc_data.append({
        "Model": model_name,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc
    })

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC : {pr_auc:.4f}")

auc_results = pd.DataFrame(auc_data)

print("\n" + "=" * 60)
print("ROC-AUC AND PR-AUC COMPARISON")
print("=" * 60)

print(
    auc_results.to_string(
        index=False,
        formatters={
            "ROC_AUC": "{:.4f}".format,
            "PR_AUC": "{:.4f}".format
        }
    )
)

print("\nStep 3 completed successfully.")

# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 4: TARGET LEAKAGE INVESTIGATION
# ============================================================

print("\n" + "=" * 60)
print("PHASE 10 - STEP 4: TARGET LEAKAGE INVESTIGATION")
print("=" * 60)

# Combine training features and target for investigation
leakage_check_data = X_train_original.copy()
leakage_check_data["is_suspicious"] = y_train_original

# 1. Examine numerical features against the target
numerical_features = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

print("\n1. NUMERICAL FEATURE ANALYSIS")
print("-" * 60)

for feature in numerical_features:

    print(f"\nFeature: {feature}")

    print(
        leakage_check_data.groupby("is_suspicious")[feature]
        .agg(["mean", "median", "min", "max"])
        .round(4)
    )

# 2. Examine categorical features against the target
categorical_features = [
    "transaction_type",
    "device_type",
    "is_international",
    "previous_suspicious_activity"
]

print("\n\n2. CATEGORICAL FEATURE ANALYSIS")
print("-" * 60)

for feature in categorical_features:

    print(f"\nFeature: {feature}")

    relationship = pd.crosstab(
        leakage_check_data[feature],
        leakage_check_data["is_suspicious"],
        normalize="index"
    ) * 100

    print(relationship.round(2))

# 3. Check numerical correlations with the target
print("\n\n3. NUMERICAL CORRELATION WITH TARGET")
print("-" * 60)

correlations = (
    leakage_check_data[numerical_features + ["is_suspicious"]]
    .corr(numeric_only=True)["is_suspicious"]
    .drop("is_suspicious")
    .sort_values(key=abs, ascending=False)
)

print(correlations.round(4))

print("\nStep 4 completed successfully.")

# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 5: FEATURE ABLATION - REMOVE PREVIOUS SUSPICIOUS ACTIVITY
# ============================================================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("\n" + "=" * 60)
print("PHASE 10 - STEP 5: FEATURE ABLATION")
print("=" * 60)

# Remove the feature under investigation
X_train_ablation = X_train_original.drop(
    columns=["previous_suspicious_activity"]
)

X_test_ablation = X_test.drop(
    columns=["previous_suspicious_activity"]
)

# Define remaining features
numerical_features_ablation = [
    "account_age_days",
    "transaction_amount",
    "location_risk_score",
    "num_transactions_last_24h"
]

categorical_features_ablation = [
    "transaction_type",
    "device_type",
    "is_international"
]

# Preprocessing
preprocessor_ablation = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features_ablation),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features_ablation)
    ]
)

# Models
ablation_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=1,
        random_state=42,
        n_jobs=-1
    )
}

ablation_results = []

for model_name, model in ablation_models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor_ablation),
        ("model", model)
    ])

    pipeline.fit(X_train_ablation, y_train_original)

    predictions = pipeline.predict(X_test_ablation)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    ablation_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

ablation_comparison = pd.DataFrame(ablation_results)

print("\n" + "=" * 60)
print("FEATURE ABLATION COMPARISON")
print("=" * 60)

print(
    ablation_comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)

print("\nStep 5 completed successfully.")

# ============================================================
# PHASE 10: MODEL EVALUATION
# STEP 6: REMOVE BOTH SUSPICIOUS FEATURES
# ============================================================

print("\n" + "=" * 60)
print("PHASE 10 - STEP 6: SECOND FEATURE ABLATION")
print("=" * 60)

# Remove both features
X_train_clean = X_train_original.drop(
    columns=[
        "previous_suspicious_activity",
        "location_risk_score"
    ]
)

X_test_clean = X_test.drop(
    columns=[
        "previous_suspicious_activity",
        "location_risk_score"
    ]
)

# Remaining features
numerical_features_clean = [
    "account_age_days",
    "transaction_amount",
    "num_transactions_last_24h"
]

categorical_features_clean = [
    "transaction_type",
    "device_type",
    "is_international"
]

# Preprocessing
preprocessor_clean = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features_clean),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features_clean)
    ]
)

# Define models
clean_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=1,
        random_state=42,
        n_jobs=-1
    )
}

clean_results = []

for model_name, model in clean_models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor_clean),
        ("model", model)
    ])

    pipeline.fit(X_train_clean, y_train_original)

    predictions = pipeline.predict(X_test_clean)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    clean_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    print(f"\n{model_name}")
    print("-" * 40)
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")

clean_comparison = pd.DataFrame(clean_results)

print("\n" + "=" * 60)
print("SECOND FEATURE ABLATION COMPARISON")
print("=" * 60)

print(
    clean_comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format
        }
    )
)

print("\nStep 6 completed successfully.")