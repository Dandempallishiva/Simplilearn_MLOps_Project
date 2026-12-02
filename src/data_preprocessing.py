
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT / "data" / "raw" / "titanic.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

TARGET = "Survived"
TEST_SIZE = 0.20
RANDOM_STATE = 42

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading raw dataset...")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully.")
    print("Original shape:", df.shape)

    return df


# ============================================================
# 3. BASIC DATA VALIDATION
# ============================================================

def validate_dataset(df):

    print("\nValidating dataset...")

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing."
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[TARGET].isnull().any():
        raise ValueError(
            "Target column contains missing values."
        )

    unexpected_targets = set(df[TARGET].unique()) - {0, 1}

    if unexpected_targets:
        raise ValueError(
            f"Unexpected target values: {unexpected_targets}"
        )

    print("Dataset validation successful.")


# ============================================================
# 4. REMOVE DUPLICATE RECORDS
# ============================================================

def remove_duplicates(df):

    print("\nChecking duplicate records...")

    before = len(df)

    df = df.drop_duplicates().copy()

    after = len(df)

    removed = before - after

    print("Duplicate records removed:", removed)

    return df, removed


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

def create_features(df):

    print("\nPerforming feature engineering...")

    df = df.copy()

    # Extract passenger title from Name.
    # Example: "Mr.", "Mrs.", "Miss.", "Master."

    df["Title"] = (
        df["Name"]
        .str.extract(r",\s*([^.]*)\.", expand=False)
        .str.strip()
    )

    # Standardize uncommon titles.

    df["Title"] = df["Title"].replace({
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs"
    })

    common_titles = [
        "Mr",
        "Mrs",
        "Miss",
        "Master"
    ]

    df["Title"] = df["Title"].where(
        df["Title"].isin(common_titles),
        "Rare"
    )

    # Create FamilySize.

    df["FamilySize"] = (
        df["SibSp"] + df["Parch"] + 1
    )

    # Create IsAlone.

    df["IsAlone"] = (
        df["FamilySize"] == 1
    ).astype(int)

    print("Created features:")
    print("- Title")
    print("- FamilySize")
    print("- IsAlone")

    return df


# ============================================================
# 6. REMOVE IRRELEVANT COLUMNS
# ============================================================

def remove_irrelevant_columns(df):

    print("\nRemoving irrelevant columns...")

    columns_to_drop = [
        "PassengerId",
        "Name",
        "Ticket",
        "Cabin"
    ]

    existing_columns = [
        column
        for column in columns_to_drop
        if column in df.columns
    ]

    df = df.drop(
        columns=existing_columns
    )

    print("Removed columns:", existing_columns)

    return df


# ============================================================
# 7. SPLIT FEATURES AND TARGET
# ============================================================

def split_features_target(df):

    print("\nSeparating features and target...")

    X = df.drop(columns=[TARGET])

    y = df[TARGET]

    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y


# ============================================================
# 8. TRAIN-TEST SPLIT
# ============================================================

def split_dataset(X, y):

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 9. SAVE PROCESSED DATASETS
# ============================================================

def save_datasets(
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\nSaving processed datasets...")

    train_df = X_train.copy()
    train_df[TARGET] = y_train

    test_df = X_test.copy()
    test_df[TARGET] = y_test

    train_df.to_csv(
        TRAIN_PATH,
        index=False
    )

    test_df.to_csv(
        TEST_PATH,
        index=False
    )

    print("Training dataset saved:", TRAIN_PATH)
    print("Testing dataset saved:", TEST_PATH)


# ============================================================
# 10. GENERATE PREPROCESSING REPORT
# ============================================================

def generate_report(
    original_df,
    processed_df,
    X_train,
    X_test,
    y_train,
    y_test,
    duplicates_removed
):

    report = {

        "project": "Titanic Survival Prediction",

        "original_dataset": {
            "rows": int(original_df.shape[0]),
            "columns": int(original_df.shape[1])
        },

        "duplicates_removed": int(duplicates_removed),

        "feature_engineering": [
            "Title",
            "FamilySize",
            "IsAlone"
        ],

        "removed_columns": [
            "PassengerId",
            "Name",
            "Ticket",
            "Cabin"
        ],

        "final_features": X_train.columns.tolist(),

        "target_column": TARGET,

        "train_test_split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True
        },

        "training_data": {
            "rows": int(len(X_train)),
            "columns": int(X_train.shape[1]),
            "target_distribution": {
                str(k): int(v)
                for k, v in y_train.value_counts().items()
            }
        },

        "testing_data": {
            "rows": int(len(X_test)),
            "columns": int(X_test.shape[1]),
            "target_distribution": {
                str(k): int(v)
                for k, v in y_test.value_counts().items()
            }
        },

        "missing_values_remaining": {
            column: int(count)
            for column, count in processed_df.isnull().sum().items()
            if count > 0
        },

        "note": (
            "Missing-value imputation and categorical encoding "
            "will be performed inside the training pipeline "
            "to prevent data leakage."
        )
    }

    report_path = REPORT_DIR / "preprocessing_report.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nPreprocessing report saved:", report_path)


# ============================================================
# 11. MAIN FUNCTION
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("TITANIC DATA PREPROCESSING STARTED")
    print("=" * 60)

    original_df = load_dataset()

    validate_dataset(original_df)

    df, duplicates_removed = remove_duplicates(
        original_df
    )

    df = create_features(df)

    df = remove_irrelevant_columns(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y
    )

    save_datasets(
        X_train,
        X_test,
        y_train,
        y_test
    )

    generate_report(
        original_df,
        df,
        X_train,
        X_test,
        y_train,
        y_test,
        duplicates_removed
    )

    print("\n" + "=" * 60)
    print("DATA PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
