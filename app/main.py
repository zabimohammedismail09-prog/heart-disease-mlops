from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Heart Disease Prediction API")
model = joblib.load("model.pkl")


class Patient(BaseModel):
    Age: int = Field(gt=0, le=120)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["TA", "ATA", "NAP", "ASY"]
    RestingBP: float = Field(gt=0)
    Cholesterol: float = Field(gt=0)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int = Field(gt=0)
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float
    ST_Slope: Literal["Up", "Flat", "Down"]


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/predict")
def predict(patient: Patient):
    df = pd.DataFrame([patient.model_dump()])
    probability = float(model.predict_proba(df)[0, 1])
    return {
        "heart_disease": int(probability >= 0.5),
        "probability": round(probability, 3),
    }