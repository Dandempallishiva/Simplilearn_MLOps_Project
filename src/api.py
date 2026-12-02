
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "artifacts" / "best_model.joblib"

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict Titanic passenger survival using a trained XGBoost model.",
    version="1.0.0"
)


# --------------------------------------------------
# INPUT SCHEMA
# --------------------------------------------------

class PassengerInput(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: str
    Age: Optional[float] = Field(default=None, ge=0, le=100)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: Optional[float] = Field(default=None, ge=0)
    Embarked: Optional[str] = None
    Title: Optional[str] = None
    FamilySize: int = Field(ge=1)
    IsAlone: int = Field(ge=0, le=1)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Titanic Survival Prediction API",
        "status": "running",
        "model": "XGBoost"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_survival(passenger: PassengerInput):

    try:
        passenger_data = passenger.model_dump()

        # Preserve the exact feature order used during training
        input_df = pd.DataFrame(
            [passenger_data],
            columns=[
                "Pclass",
                "Sex",
                "Age",
                "SibSp",
                "Parch",
                "Fare",
                "Embarked",
                "Title",
                "FamilySize",
                "IsAlone"
            ]
        )

        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]

        survival_probability = float(probabilities[1])

        return {
            "prediction": prediction,
            "result": (
                "Survived" if prediction == 1 else "Did not survive"
            ),
            "survival_probability": round(survival_probability, 4),
            "death_probability": round(float(probabilities[0]), 4)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
