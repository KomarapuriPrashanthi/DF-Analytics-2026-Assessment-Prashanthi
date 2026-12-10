
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained models and feature names
appliances_artifact = joblib.load(MODEL_DIR / "appliances_model.pkl")
lights_artifact = joblib.load(MODEL_DIR / "lights_model.pkl")

appliances_model = appliances_artifact["model"]
lights_model = lights_artifact["model"]

feature_columns = appliances_artifact["features"]

app = FastAPI(
    title="Smart Home Energy Prediction API",
    description="Predicts Appliances and Lights energy consumption.",
    version="1.0.0"
)


class EnergyInput(BaseModel):
    features: Dict[str, float]


@app.get("/")
def home():
    return {
        "message": "Smart Home Energy Prediction API is running"
    }


@app.post("/predict")
def predict_energy(data: EnergyInput):

    missing_features = [
        feature for feature in feature_columns
        if feature not in data.features
    ]

    extra_features = [
        feature for feature in data.features
        if feature not in feature_columns
    ]

    if missing_features or extra_features:
        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": missing_features,
                "extra_features": extra_features
            }
        )

    input_df = pd.DataFrame(
        [[data.features[feature] for feature in feature_columns]],
        columns=feature_columns
    )

    appliances_prediction = appliances_model.predict(input_df)[0]
    lights_prediction = lights_model.predict(input_df)[0]

    return {
        "Appliances_prediction": round(float(appliances_prediction), 2),
        "Lights_prediction": round(float(lights_prediction), 2)
    }
