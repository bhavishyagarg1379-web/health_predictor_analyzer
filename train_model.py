"""Train a heart disease risk classifier and save it."""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix
)

DATA_PATH = "data/health_data.csv"
MODEL_PATH = "model/health_model.joblib"

FEATURES = [
    "age", "gender", "bmi", "systolic_bp", "diastolic_bp",
    "cholesterol", "glucose", "heart_rate", "smoker",
    "diabetes", "family_history", "physical_activity", "alcohol",
]
NUMERIC = [
    "age", "bmi", "systolic_bp", "diastolic_bp",
    "cholesterol", "glucose", "heart_rate",
]
CATEGORICAL = ["gender", "physical_activity"]
BINARY = ["smoker", "diabetes", "family_history", "alcohol"]

def load_data(path=DATA_PATH):
    return pd.read_csv(path)

def build_pipeline():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", cat_pipe, CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])
    clf = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1
        )),
    ])
    return clf

def train():
    df = load_data()
    X = df[FEATURES]
    y = df["heart_disease"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print(f"✅ Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"✅ ROC-AUC : {roc_auc_score(y_test, proba):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=["Healthy", "At Risk"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    Path("model").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"\n💾 Model saved → {MODEL_PATH}")

if __name__ == "__main__":
    train()