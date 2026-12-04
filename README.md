# Diabetes Risk Predictor (Naive Bayes)

A Gaussian Naive Bayes classifier trained on the Pima Indians Diabetes dataset, served by a FastAPI backend and displayed in a Streamlit frontend.

## Project structure

```
naive-bayes-diabetes/
├── model/train.py       # trains the model and saves nb_model.joblib
├── backend/main.py      # FastAPI app that loads the model and serves /predict
├── frontend/app.py      # Streamlit UI that calls the API
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 1. Train the model

```bash
python model/train.py
```

This downloads the dataset on first run, prints evaluation metrics, and saves `model/nb_model.joblib`.

## 2. Start the backend

```bash
uvicorn backend.main:app --reload --port 8000
```

Open http://127.0.0.1:8000/docs to try the API in Swagger UI.

## 3. Start the frontend

In a second terminal (with the same virtual environment active):

```bash
streamlit run frontend/app.py
```

Open the URL Streamlit prints (usually http://localhost:8501).

## Notes

This is an educational project and is not medical advice. Naive Bayes assumes features are independent given the class, which is rarely true for medical data, so its probabilities are best used for ranking rather than as calibrated risk.
