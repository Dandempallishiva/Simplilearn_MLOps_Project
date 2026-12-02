
from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parent.parent


def test_raw_dataset_exists():
    path = ROOT / "data" / "raw" / "titanic.csv"
    assert path.exists()


def test_training_dataset_exists():
    path = ROOT / "data" / "processed" / "train.csv"
    assert path.exists()


def test_testing_dataset_exists():
    path = ROOT / "data" / "processed" / "test.csv"
    assert path.exists()


def test_training_dataset_has_target():
    path = ROOT / "data" / "processed" / "train.csv"
    df = pd.read_csv(path)
    assert "Survived" in df.columns


def test_testing_dataset_has_target():
    path = ROOT / "data" / "processed" / "test.csv"
    df = pd.read_csv(path)
    assert "Survived" in df.columns


def test_target_values_are_valid():
    path = ROOT / "data" / "processed" / "train.csv"
    df = pd.read_csv(path)
    assert set(df["Survived"].dropna().unique()).issubset({0, 1})


def test_best_model_exists():
    path = ROOT / "artifacts" / "best_model.joblib"
    assert path.exists()


def test_best_model_can_be_loaded():
    path = ROOT / "artifacts" / "best_model.joblib"
    model = joblib.load(path)
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
