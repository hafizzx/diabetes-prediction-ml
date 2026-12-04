
"""
Streamlit Diabetes Prediction Application.

Loads the trained Gaussian Naive Bayes pipeline directly.
No separate FastAPI backend is required.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "nb_model.joblib"

# Columns where zero represents missing information
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]


# Load trained model
@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    features = artifact["features"]

    return model, features


# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    layout="centered"
)

st.title("Diabetes Risk Predictor")

st.caption(
    "Powered by a Gaussian Naive Bayes Machine Learning model. "
    "Educational demo only. This is not medical advice."
)


# Load model
try:
    model, FEATURES = load_model()
    model_loaded = True

except Exception as exc:
    st.error(f"Unable to load trained model: {exc}")
    st.info("Make sure model/nb_model.joblib exists and is uploaded.")
    st.stop()


# Sidebar
with st.sidebar:
    st.header("Model Status")

    if model_loaded:
        st.success("Machine Learning model loaded successfully.")

    st.markdown(
        "This application uses Gaussian Naive Bayes "
        "to predict diabetes outcomes."
    )


# Patient information form
with st.form("patient_form"):

    st.subheader("Patient Details")

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=1
        )

        glucose = st.number_input(
            "Glucose (mg/dL)",
            min_value=0.0,
            max_value=300.0,
            value=120.0
        )

        blood_pressure = st.number_input(
            "Blood pressure (mm Hg)",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        skin_thickness = st.number_input(
            "Skin thickness (mm)",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

    with col2:

        insulin = st.number_input(
            "Insulin (mu U/ml)",
            min_value=0.0,
            max_value=900.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=28.0
        )

        dpf = st.number_input(
            "Diabetes pedigree function",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            step=0.01
        )

        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=35
        )

    submitted = st.form_submit_button(
        "Predict Risk",
        use_container_width=True
    )


# Prediction
if submitted:

    # Collect input information
    input_data = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }

    # Convert input into DataFrame
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    # Apply the same missing-value preparation as training
    input_df[ZERO_AS_MISSING] = input_df[
        ZERO_AS_MISSING
    ].replace(0, float("nan"))

    # Predict using the trained model
    prediction = model.predict(input_df)[0]

    # Calculate probability of diabetes
    probabilities = model.predict_proba(input_df)[0]

    diabetes_index = list(model.classes_).index(1)

    probability = probabilities[diabetes_index]

    # Display results
    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("Prediction: Diabetes")

    else:

        st.success("Prediction: No Diabetes")

    st.metric(
        "Estimated probability of diabetes",
        f"{probability:.1%}"
    )

    st.progress(float(probability))

    st.caption(
        "This is a model-generated probability, not a clinical "
        "diagnosis or a validated personal risk estimate."
    )
