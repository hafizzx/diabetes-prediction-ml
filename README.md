# Diabetes Prediction System 🩺 # Live Demo: https://diabetes-prediction-by-naive-hafiz.streamlit.app/

A Machine Learning-based Diabetes Prediction System that predicts whether a person is likely to have diabetes based on medical information using **Gaussian Naive Bayes**.

The project integrates Machine Learning, FastAPI, and Streamlit to provide an interactive and user-friendly prediction system.

## 🚀 Project Overview

Diabetes is a common health condition that requires early identification and proper medical attention.

This project uses a Machine Learning classification model trained on the **Pima Indians Diabetes Dataset** to predict diabetes outcomes based on medical attributes.

Users can enter their medical information through a Streamlit frontend, which communicates with a FastAPI backend to generate predictions.

**Note:** This project is for educational purposes only and is not a substitute for professional medical diagnosis.

## ✨ Features

- Diabetes prediction using Gaussian Naive Bayes.
- Data preprocessing and missing-value handling.
- Machine Learning model training and evaluation.
- Model evaluation using Accuracy, Precision, Recall, and ROC-AUC.
- FastAPI backend for prediction services.
- Streamlit frontend for user interaction.
- Prediction results with probability scores.
- Health endpoint to check backend status.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Gaussian Naive Bayes | Classification algorithm |
| FastAPI | Backend API |
| Streamlit | Frontend interface |
| Joblib | Model serialization |
| Uvicorn | ASGI server |

## 📂 Project Structure

```text
diabetes-prediction-ml/
│
├── model/
│   └── train.py
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── requirements.txt
├── README.md
└── saved model file (generated after training)
```

## 🧠 Machine Learning Model

This project uses **Gaussian Naive Bayes**, a probabilistic classification algorithm based on Bayes' Theorem.

The model learns patterns from the training dataset and predicts whether a patient is classified as diabetic or non-diabetic.

### Dataset Features

The Pima Indians Diabetes Dataset includes the following medical attributes:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

**Target Variable:**
- 0 = Non-Diabetic
- 1 = Diabetic

### Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- ROC-AUC Score

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-prediction-ml.git
```

### 2. Navigate to the project directory

```bash
cd diabetes-prediction-ml
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows:**

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## 🏋️ Train the Machine Learning Model

Run the training script:

```bash
python model/train.py
```

This script:

1. Downloads the dataset.
2. Preprocesses the medical data.
3. Handles missing values.
4. Trains the Gaussian Naive Bayes model.
5. Evaluates model performance.
6. Saves the trained model for backend use.

## ⚡ Run the FastAPI Backend

Start the backend server:

```bash
uvicorn backend.main:app --reload --port 8000
```



## 🎨 Run the Streamlit Frontend

Open another terminal, activate the virtual environment, and execute:

```bash
streamlit run frontend/app.py
```

The frontend will open in your browser.

Make sure the FastAPI backend is running before using the prediction form.

## 🔄 Project Workflow

1. Dataset collection and preprocessing.
2. Train-test data preparation.
3. Gaussian Naive Bayes model training.
4. Model evaluation.
5. Saving the trained model.
6. Loading the model through FastAPI.
7. Receiving medical information from Streamlit.
8. Generating and displaying predictions.

## 🔮 Future Improvements

- Add more classification algorithms for comparison.
- Improve model performance through hyperparameter tuning.
- Add data visualization and analytics.
- Implement user authentication.
- Deploy the application online.
- Improve the frontend user experience.

## 👨‍💻 Author

**Your Name**

GitHub: [Your GitHub Profile](https://github.com/YOUR_USERNAME)

## 📜 Disclaimer

This project is developed for learning and educational purposes. Predictions are based on a machine learning model and should not be considered professional medical advice or a clinical diagnosis.rather than as calibrated risk.
