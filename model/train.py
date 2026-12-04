"""
Train a Gaussian Naive Bayes model on the Pima Indians Diabetes dataset
and save it to model/nb_model.joblib.

Run from the project root:
    python model/train.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "nb_model.joblib"
DATA_PATH = ROOT / "data" / "pima-indians-diabetes.csv"
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# In this dataset, a value of 0 in these columns means "not measured".
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data() -> pd.DataFrame:
    """Load the dataset from disk, downloading it the first time."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset to {DATA_PATH} ...")
        df = pd.read_csv(DATA_URL, header=None, names=FEATURES + [TARGET])
        df.to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible zeros with NaN so the imputer can fill them."""
    df = df.copy()
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, float("nan"))
    return df


def build_model() -> "Pipeline":
    # The imputer fills missing values using the training-set median only,
    # so no information from the test set leaks into training.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        GaussianNB(),
    )


def main() -> None:
    df = clean(load_data())
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n=== Evaluation on held-out test set ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.3f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.3f}")
    print("\nConfusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\n" + classification_report(y_test, y_pred, target_names=["No diabetes", "Diabetes"]))

    # Refit on all the data for the model we ship.
    final_model = build_model()
    final_model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
