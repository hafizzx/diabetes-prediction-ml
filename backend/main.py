"""
FastAPI backend that loads the trained Naive Bayes model once at startup
and serves predictions over HTTP.

Run from the project root:
    uvicorn backend.main:app --reload --port 8000
"""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "nb_model.joblib"

# Must match the training script: zeros in these columns mean "not measured".
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. Run `python model/train.py` first."
        )
    artifact = joblib.load(MODEL_PATH)
    state["model"] = artifact["model"]
    state["features"] = artifact["features"]
    yield
    state.clear()


app = FastAPI(
    title="Diabetes Risk API (Naive Bayes)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PatientFeatures(BaseModel):
    Pregnancies: int = Field(..., ge=0, le=20, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, le=300, description="Plasma glucose (mg/dL)")
    BloodPressure: float = Field(..., ge=0, le=200, description="Diastolic BP (mm Hg)")
    SkinThickness: float = Field(..., ge=0, le=100, description="Triceps skin fold (mm)")
    Insulin: float = Field(..., ge=0, le=900, description="2-hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, le=70, description="Body mass index")
    DiabetesPedigreeFunction: float = Field(
        ..., ge=0, le=3, description="Family history score"
    )
    Age: int = Field(..., ge=1, le=120, description="Age in years")


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_diabetic: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientFeatures):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    values = patient.model_dump()
    # Zeros mean "not measured" in these columns, so pass NaN for the imputer.
    for col in ZERO_AS_MISSING:
        if values[col] == 0:
            values[col] = np.nan

    x = np.array([[values[f] for f in state["features"]]], dtype=float)

    model = state["model"]
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)
    p_diabetic = float(proba[classes.index(1)])
    prediction = int(p_diabetic >= 0.5)

    return PredictionResponse(
        prediction=prediction,
        label="Diabetes" if prediction == 1 else "No diabetes",
        probability_diabetic=round(p_diabetic, 4),
    )
