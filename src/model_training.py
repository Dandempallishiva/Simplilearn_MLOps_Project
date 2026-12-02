
"""
TITANIC SURVIVAL PREDICTION
MLOps Model Training and Hyperparameter Tuning

Models:
1. Logistic Regression
2. Random Forest
3. XGBoost

MLOps:
- MLflow experiment tracking
- Hyperparameter tuning using RandomizedSearchCV
- Stratified 5-fold cross-validation
- Model and metric logging
- Model artifact logging
- Model comparison
- Best model selection
"""

from pathlib import Path
import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MLFLOW_DB = ROOT / "mlflow.db"

TARGET = "Survived"

EXPERIMENT_NAME = "Titanic_Survival_Prediction"

RANDOM_STATE = 42

CV_FOLDS = 5

SEARCH_ITERATIONS = 12

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MLFLOW CONFIGURATION
# ============================================================

def configure_mlflow():

    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nMLflow configured successfully.")

    print("Tracking URI:", mlflow.get_tracking_uri())

    print("Experiment:", EXPERIMENT_NAME)


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\nLoading datasets...")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(TEST_PATH)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    if TARGET not in train_df.columns:
        raise ValueError("Target column missing in training data.")

    if TARGET not in test_df.columns:
        raise ValueError("Target column missing in testing data.")

    if train_df.empty or test_df.empty:
        raise ValueError("Training or testing dataset is empty.")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    X_test = X_test.reindex(columns=X_train.columns)

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("Both target classes must be present.")

    print("\nTraining shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    print("\nTarget distribution:")
    print(y_train.value_counts())

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. IDENTIFY FEATURE TYPES
# ============================================================

def identify_features(X_train):

    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nNumerical features:", numerical_features)
    print("Categorical features:", categorical_features)

    return numerical_features, categorical_features


# ============================================================
# 5. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(
    numerical_features,
    categorical_features
):

    transformers = []

    if numerical_features:

        numerical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            )
        )

    if categorical_features:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# 6. DEFINE MODELS AND SEARCH SPACES
# ============================================================

def get_models_and_parameters():

    models = {

        "Logistic_Regression": {

            "estimator": LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            ),

            "parameters": {

                "classifier__C": [
                    0.01, 0.1, 1, 10, 100
                ],

                "classifier__class_weight": [
                    None, "balanced"
                ],

                "classifier__solver": [
                    "lbfgs", "liblinear"
                ]

            }

        },

        "Random_Forest": {

            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1
            ),

            "parameters": {

                "classifier__n_estimators": [
                    100, 200, 300, 500
                ],

                "classifier__max_depth": [
                    None, 5, 8, 12, 16
                ],

                "classifier__min_samples_split": [
                    2, 5, 10
                ],

                "classifier__min_samples_leaf": [
                    1, 2, 4
                ],

                "classifier__max_features": [
                    "sqrt", "log2", None
                ],

                "classifier__class_weight": [
                    None, "balanced"
                ]

            }

        },

        "XGBoost": {

            "estimator": XGBClassifier(
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0
            ),

            "parameters": {

                "classifier__n_estimators": [
                    100, 200, 300, 500
                ],

                "classifier__max_depth": [
                    2, 3, 4, 5, 6
                ],

                "classifier__learning_rate": [
                    0.01, 0.03, 0.05, 0.1
                ],

                "classifier__subsample": [
                    0.7, 0.8, 0.9, 1.0
                ],

                "classifier__colsample_bytree": [
                    0.7, 0.8, 0.9, 1.0
                ],

                "classifier__min_child_weight": [
                    1, 3, 5
                ],

                "classifier__reg_lambda": [
                    0.5, 1, 5
                ]

            }

        }

    }

    return models


# ============================================================
# 7. HYPERPARAMETER TUNING
# ============================================================

def tune_model(
    model_name,
    estimator,
    parameters,
    preprocessor,
    X_train,
    y_train
):

    print("\nStarting hyperparameter tuning...")

    print("Model:", model_name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator)
        ]
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=SEARCH_ITERATIONS,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_STATE,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    search.fit(
        X_train,
        y_train
    )

    print("\nBest parameters:")

    print(search.best_params_)

    print("\nBest cross-validation ROC-AUC:")

    print(round(search.best_score_, 4))

    return search


# ============================================================
# 8. EVALUATE TUNED MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {

        "accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test,
            probabilities
        )

    }

    return metrics, predictions, probabilities


# ============================================================
# 9. GENERATE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    model_name,
    y_test,
    predictions
):

    cm = confusion_matrix(
        y_test,
        predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Survived", "Survived"]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    plt.title(f"{model_name} - Confusion Matrix")

    plt.tight_layout()

    output_path = (
        FIGURE_DIR /
        f"{model_name.lower()}_confusion_matrix.png"
    )

    plt.savefig(output_path, dpi=300)

    plt.close(fig)

    return output_path


# ============================================================
# 10. GENERATE ROC CURVE
# ============================================================

def save_roc_curve(
    model_name,
    y_test,
    probabilities
):

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_value = roc_auc_score(
        y_test,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {auc_value:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(f"{model_name} - ROC Curve")

    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    output_path = (
        FIGURE_DIR /
        f"{model_name.lower()}_roc_curve.png"
    )

    plt.savefig(output_path, dpi=300)

    plt.close(fig)

    return output_path


# ============================================================
# 11. TRAIN, TUNE AND TRACK ALL MODELS
# ============================================================

def train_models(
    X_train,
    X_test,
    y_train,
    y_test
):

    model_configs = get_models_and_parameters()

    numerical_features, categorical_features = (
        identify_features(X_train)
    )

    results = []
    trained_models = {}

    for model_name, config in model_configs.items():

        print("\n" + "=" * 65)
        print("MODEL:", model_name)
        print("=" * 65)

        preprocessor = build_preprocessor(
            numerical_features,
            categorical_features
        )

        with mlflow.start_run(run_name=model_name):

            # --------------------------------
            # LOG EXPERIMENT CONFIGURATION
            # --------------------------------

            mlflow.log_param(
                "model_name",
                model_name
            )

            mlflow.log_param(
                "random_state",
                RANDOM_STATE
            )

            mlflow.log_param(
                "cv_folds",
                CV_FOLDS
            )

            mlflow.log_param(
                "search_iterations",
                SEARCH_ITERATIONS
            )

            mlflow.log_param(
                "search_method",
                "RandomizedSearchCV"
            )

            mlflow.log_param(
                "cv_scoring",
                "roc_auc"
            )

            mlflow.log_param(
                "training_rows",
                len(X_train)
            )

            mlflow.log_param(
                "testing_rows",
                len(X_test)
            )

            # --------------------------------
            # HYPERPARAMETER TUNING
            # --------------------------------

            search = tune_model(
                model_name=model_name,
                estimator=config["estimator"],
                parameters=config["parameters"],
                preprocessor=preprocessor,
                X_train=X_train,
                y_train=y_train
            )

            best_pipeline = search.best_estimator_

            best_params = search.best_params_

            best_cv_score = float(search.best_score_)

            # --------------------------------
            # LOG BEST PARAMETERS
            # --------------------------------

            mlflow.log_params(best_params)

            mlflow.log_metric(
                "cv_best_roc_auc",
                best_cv_score
            )

            # --------------------------------
            # SAVE CROSS-VALIDATION RESULTS
            # --------------------------------

            cv_results = pd.DataFrame(
                search.cv_results_
            )

            cv_path = (
                REPORT_DIR /
                f"{model_name.lower()}_cv_results.csv"
            )

            cv_results.to_csv(
                cv_path,
                index=False
            )

            mlflow.log_artifact(
                str(cv_path)
            )

            # --------------------------------
            # FINAL TEST EVALUATION
            # --------------------------------

            print("\nEvaluating tuned model on test data...")

            metrics, predictions, probabilities = (
                evaluate_model(
                    best_pipeline,
                    X_test,
                    y_test
                )
            )

            print("\nTest Evaluation Metrics:")

            for metric_name, metric_value in metrics.items():

                print(
                    f"{metric_name}: {metric_value:.4f}"
                )

            mlflow.log_metrics(metrics)

            # --------------------------------
            # CLASSIFICATION REPORT
            # --------------------------------

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            report_path = (
                REPORT_DIR /
                f"{model_name.lower()}_classification_report.json"
            )

            with open(
                report_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    report,
                    file,
                    indent=4
                )

            # --------------------------------
            # VISUALIZATIONS
            # --------------------------------

            confusion_path = save_confusion_matrix(
                model_name,
                y_test,
                predictions
            )

            roc_path = save_roc_curve(
                model_name,
                y_test,
                probabilities
            )

            # --------------------------------
            # LOG ARTIFACTS
            # --------------------------------

            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(confusion_path))
            mlflow.log_artifact(str(roc_path))

            # --------------------------------
            # LOG TUNED MODEL
            # --------------------------------

            mlflow.sklearn.log_model(
                sk_model=best_pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

            print("\nTuned model logged successfully in MLflow.")

            # --------------------------------
            # SAVE RESULTS
            # --------------------------------

            result = {
                "model": model_name,
                "cv_best_roc_auc": best_cv_score,
                **metrics
            }

            results.append(result)

            trained_models[model_name] = best_pipeline

    return results, trained_models


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

def save_model_comparison(results):

    comparison_df = pd.DataFrame(results)

    # Model selection is based on CV score, not test score.
    comparison_df = comparison_df.sort_values(
        by="cv_best_roc_auc",
        ascending=False
    )

    comparison_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(comparison_df.to_string(index=False))

    print("\nSaved:", comparison_path)

    return comparison_df


# ============================================================
# 13. SAVE BEST MODEL
# ============================================================

def save_best_model(
    comparison_df,
    trained_models
):

    best_model_name = comparison_df.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    best_model_path = (
        ARTIFACT_DIR / "best_model.joblib"
    )

    joblib.dump(
        best_model,
        best_model_path
    )

    best_metrics = comparison_df.iloc[0].to_dict()

    metadata = {

        "best_model": best_model_name,

        "selection_metric": "cv_best_roc_auc",

        "cross_validation_folds": CV_FOLDS,

        "search_method": "RandomizedSearchCV",

        "search_iterations": SEARCH_ITERATIONS,

        "metrics": best_metrics,

        "target": TARGET,

        "training_dataset": str(TRAIN_PATH),

        "testing_dataset": str(TEST_PATH),

        "random_state": RANDOM_STATE

    }

    metadata_path = (
        ARTIFACT_DIR / "model_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    print("\n" + "=" * 65)
    print("BEST MODEL SELECTED")
    print("=" * 65)

    print("Model:", best_model_name)

    print(
        "Best CV ROC-AUC:",
        best_metrics["cv_best_roc_auc"]
    )

    print(
        "Test ROC-AUC:",
        best_metrics["roc_auc"]
    )

    print("Saved model:", best_model_path)

    print("Metadata:", metadata_path)

    return best_model, best_model_name


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("TITANIC MLOPS MODEL TRAINING PIPELINE")
    print("=" * 65)

    configure_mlflow()

    X_train, X_test, y_train, y_test = load_data()

    results, trained_models = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    comparison_df = save_model_comparison(
        results
    )

    best_model, best_model_name = save_best_model(
        comparison_df,
        trained_models
    )

    print("\n" + "=" * 65)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nBest model:", best_model_name)

    print("\nGenerated files:")

    print("- MLflow database:", MLFLOW_DB)

    print("- Best model:", ARTIFACT_DIR / "best_model.joblib")

    print("- Metadata:", ARTIFACT_DIR / "model_metadata.json")

    print("- Model comparison:", REPORT_DIR / "model_comparison.csv")

    print("- CV results:", REPORT_DIR)

    print("- Evaluation plots:", FIGURE_DIR)


if __name__ == "__main__":
    main()
