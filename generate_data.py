"""Generate synthetic patient health data for disease risk prediction."""
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 3000

def generate_health_data(n=N):
    age = np.random.randint(20, 80, n)
    gender = np.random.choice(["Male", "Female"], n)
    bmi = np.round(np.random.normal(26, 5, n).clip(15, 45), 1)
    systolic_bp = np.random.randint(90, 200, n)
    diastolic_bp = np.random.randint(60, 130, n)
    cholesterol = np.random.randint(120, 350, n)
    glucose = np.random.randint(70, 250, n)
    heart_rate = np.random.randint(50, 120, n)
    smoker = np.random.choice([0, 1], n, p=[0.7, 0.3])
    diabetes = np.random.choice([0, 1], n, p=[0.8, 0.2])
    family_history = np.random.choice([0, 1], n, p=[0.65, 0.35])
    physical_activity = np.random.choice(["Low", "Medium", "High"], n)
    alcohol = np.random.choice([0, 1], n, p=[0.75, 0.25])

    # Risk score (hidden logic) → probability of heart disease
    risk = (
        0.03 * (age - 20)
        + 0.02 * (bmi - 20)
        + 0.015 * (systolic_bp - 90)
        + 0.01 * (cholesterol - 120)
        + 0.01 * (glucose - 70)
        + 1.2 * smoker
        + 1.0 * diabetes
        + 0.8 * family_history
        + 0.8 * alcohol
        + np.where(physical_activity == "Low", 0.9, 0)
        - np.where(physical_activity == "High", 0.7, 0)
    )
    prob = 1 / (1 + np.exp(-(risk - 6)))  # sigmoid
    heart_disease = (np.random.rand(n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "bmi": bmi,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "heart_rate": heart_rate,
        "smoker": smoker,
        "diabetes": diabetes,
        "family_history": family_history,
        "physical_activity": physical_activity,
        "alcohol": alcohol,
        "heart_disease": heart_disease,
    })

    # Inject some missing values
    mask = np.random.rand(n) < 0.02
    df.loc[mask, "cholesterol"] = np.nan
    return df

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    df = generate_health_data()
    df.to_csv("data/health_data.csv", index=False)
    print(f"✅ Generated {len(df)} patients → data/health_data.csv")
    print(f"Disease rate: {df['heart_disease'].mean():.2%}")
    print(df.head())