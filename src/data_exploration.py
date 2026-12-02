
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "titanic.csv"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    print("\nLoading Titanic dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    return df


# ============================================================
# 3. BASIC DATASET INFORMATION
# ============================================================

def explore_basic_information(df):

    print("\n" + "=" * 60)
    print("BASIC DATASET INFORMATION")
    print("=" * 60)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nDataset Information:")
    df.info()

    print("\nStatistical Summary:")
    print(df.describe(include="all").T)

    overview = {
        "number_of_rows": int(df.shape[0]),
        "number_of_columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "data_types": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        }
    }

    with open(REPORT_DIR / "dataset_overview.json", "w") as file:
        json.dump(overview, file, indent=4)


# ============================================================
# 4. MISSING VALUE ANALYSIS
# ============================================================

def analyze_missing_values(df):

    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing_count = df.isnull().sum()

    missing_percentage = (
        df.isnull().mean() * 100
    )

    missing_report = pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percentage": missing_percentage
    })

    missing_report = missing_report.sort_values(
        by="Missing_Count",
        ascending=False
    )

    print(missing_report)

    missing_report.to_csv(
        REPORT_DIR / "missing_values_report.csv"
    )

    # Missing value visualization
    plt.figure(figsize=(12, 6))

    sns.heatmap(
        df.isnull(),
        cbar=False,
        yticklabels=False,
        cmap="viridis"
    )

    plt.title("Missing Values in Titanic Dataset")
    plt.xlabel("Dataset Columns")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "missing_values.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 5. DUPLICATE ANALYSIS
# ============================================================

def analyze_duplicates(df):

    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS")
    print("=" * 60)

    duplicate_count = int(df.duplicated().sum())

    print("Total Duplicate Rows:", duplicate_count)

    report = {
        "duplicate_rows": duplicate_count
    }

    with open(REPORT_DIR / "duplicate_report.json", "w") as file:
        json.dump(report, file, indent=4)


# ============================================================
# 6. TARGET VARIABLE ANALYSIS
# ============================================================

def analyze_target(df):

    print("\n" + "=" * 60)
    print("TARGET VARIABLE ANALYSIS")
    print("=" * 60)

    target = "Survived"

    if target not in df.columns:
        print("Target column not found.")
        return

    target_counts = df[target].value_counts().sort_index()

    target_percentage = (
        df[target].value_counts(normalize=True).sort_index() * 100
    )

    target_report = pd.DataFrame({
        "Count": target_counts,
        "Percentage": target_percentage
    })

    print(target_report)

    target_report.to_csv(
        REPORT_DIR / "target_distribution.csv"
    )

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x=target
    )

    plt.title("Passenger Survival Distribution")
    plt.xlabel("Survived (0 = No, 1 = Yes)")
    plt.ylabel("Number of Passengers")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "target_distribution.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 7. NUMERICAL FEATURE ANALYSIS
# ============================================================

def analyze_numerical_features(df):

    print("\n" + "=" * 60)
    print("NUMERICAL FEATURE ANALYSIS")
    print("=" * 60)

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    print("Numerical Columns:")
    print(numerical_columns)

    numerical_summary = df[numerical_columns].describe().T

    print("\nNumerical Summary:")
    print(numerical_summary)

    numerical_summary.to_csv(
        REPORT_DIR / "numerical_summary.csv"
    )

    # Distribution plots
    for column in numerical_columns:

        plt.figure(figsize=(7, 5))

        sns.histplot(
            data=df,
            x=column,
            kde=True
        )

        plt.title(f"Distribution of {column}")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / f"{column}_distribution.png",
            dpi=300
        )

        plt.close()


# ============================================================
# 8. CATEGORICAL FEATURE ANALYSIS
# ============================================================

def analyze_categorical_features(df):

    print("\n" + "=" * 60)
    print("CATEGORICAL FEATURE ANALYSIS")
    print("=" * 60)

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    print("Categorical Columns:")
    print(categorical_columns)

    for column in categorical_columns:

        print(f"\nValue Counts for {column}:")
        print(df[column].value_counts(dropna=False).head(20))

        counts = df[column].value_counts(dropna=False)

        counts.to_csv(
            REPORT_DIR / f"{column.lower()}_value_counts.csv"
        )


# ============================================================
# 9. OUTLIER ANALYSIS USING IQR
# ============================================================

def analyze_outliers(df):

    print("\n" + "=" * 60)
    print("OUTLIER ANALYSIS")
    print("=" * 60)

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    outlier_report = {}

    for column in numerical_columns:

        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        outlier_count = len(outliers)

        outlier_report[column] = {
            "lower_limit": float(lower_limit),
            "upper_limit": float(upper_limit),
            "outlier_count": int(outlier_count)
        }

        print(
            f"{column}: {outlier_count} potential outliers"
        )

    with open(REPORT_DIR / "outlier_report.json", "w") as file:
        json.dump(outlier_report, file, indent=4)


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

def analyze_correlation(df):

    print("\n" + "=" * 60)
    print("CORRELATION ANALYSIS")
    print("=" * 60)

    numerical_df = df.select_dtypes(
        include=np.number
    )

    correlation = numerical_df.corr()

    print(correlation)

    correlation.to_csv(
        REPORT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 11. GENERATE FINAL EDA SUMMARY
# ============================================================

def generate_eda_summary(df):

    summary = {
        "dataset": "Titanic",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": "Survived",
        "survival_distribution": {
            str(key): int(value)
            for key, value in df["Survived"].value_counts().items()
        }
    }

    with open(REPORT_DIR / "eda_summary.json", "w") as file:
        json.dump(summary, file, indent=4)

    print("\nFinal EDA Summary:")
    print(json.dumps(summary, indent=4))


# ============================================================
# 12. MAIN FUNCTION
# ============================================================

def main():

    print("\nStarting Titanic Dataset Exploration")

    df = load_dataset()

    explore_basic_information(df)

    analyze_missing_values(df)

    analyze_duplicates(df)

    analyze_target(df)

    analyze_numerical_features(df)

    analyze_categorical_features(df)

    analyze_outliers(df)

    analyze_correlation(df)

    generate_eda_summary(df)

    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nReports saved in: {REPORT_DIR}")
    print(f"Charts saved in: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
