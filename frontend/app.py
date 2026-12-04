"""
Streamlit frontend. Collects patient data and calls the FastAPI backend.

Run from the project root (in a second terminal):
    streamlit run frontend/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")

st.title("Diabetes Risk Predictor")
st.caption(
    "Powered by a Gaussian Naive Bayes model served through FastAPI. "
    "Educational demo only. This is not medical advice."
)

# Sidebar: backend status
with st.sidebar:
    st.header("Backend")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        if health.get("model_loaded"):
            st.success("Connected. Model loaded.")
        else:
            st.warning("Backend is up, but the model is not loaded.")
    except requests.RequestException:
        st.error(f"Cannot reach the API at {API_URL}. Start the FastAPI server.")
    st.markdown("How it works: the API applies Bayes' theorem to your inputs and returns the probability of diabetes.")

with st.form("patient_form"):
    st.subheader("Patient details")
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input(
            "Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0,
            help="Plasma glucose concentration, 2 hours into an oral glucose test.",
        )
        blood_pressure = st.number_input(
            "Blood pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0,
            help="Diastolic blood pressure.",
        )
        skin_thickness = st.number_input(
            "Skin thickness (mm)", min_value=0.0, max_value=100.0, value=20.0,
            help="Triceps skin fold thickness. Enter 0 if not measured.",
        )

    with col2:
        insulin = st.number_input(
            "Insulin (mu U/ml)", min_value=0.0, max_value=900.0, value=80.0,
            help="2-hour serum insulin. Enter 0 if not measured.",
        )
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=28.0)
        dpf = st.number_input(
            "Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5,
            step=0.01, help="Score for family history of diabetes.",
        )
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=35)

    submitted = st.form_submit_button("Predict risk", use_container_width=True)

if submitted:
    payload = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        prob = result["probability_diabetic"]
        st.divider()
        if result["prediction"] == 1:
            st.error(f"Prediction: {result['label']}")
        else:
            st.success(f"Prediction: {result['label']}")

        st.metric("Estimated probability of diabetes", f"{prob:.1%}")
        st.progress(prob)
        st.caption("Naive Bayes probabilities are often overconfident. Use them for ranking, not as exact risk.")
