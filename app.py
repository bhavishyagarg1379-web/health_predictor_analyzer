"""Streamlit app: Health Predictor (Heart Disease Risk)."""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = "model/health_model.joblib"
DATA_PATH = "data/health_data.csv"

st.set_page_config(page_title="Health Predictor", page_icon="🩺", layout="wide")
st.title("🩺 Health Predictor — Heart Disease Risk")
st.caption("ML-powered patient risk assessment dashboard")

# --- Loaders ---
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

df = load_data()
bundle = load_model()
model = bundle["model"]
features = bundle["features"]

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Explore Data", "🧠 Model Insights"])

# ================= TAB 1: PREDICT =================
with tab1:
    st.subheader("Enter patient details")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.slider("Age", 20, 90, 45)
        gender = c2.selectbox("Gender", ["Male", "Female"])
        bmi = c3.slider("BMI", 15.0, 45.0, 25.0, 0.5)

        c4, c5, c6 = st.columns(3)
        systolic_bp = c4.number_input("Systolic BP", 90, 220, 120)
        diastolic_bp = c5.number_input("Diastolic BP", 60, 140, 80)
        cholesterol = c6.number_input("Cholesterol", 100, 400, 200)

        c7, c8, c9 = st.columns(3)
        glucose = c7.number_input("Glucose", 50, 300, 100)
        heart_rate = c8.number_input("Heart Rate", 40, 150, 75)
        physical_activity = c9.selectbox("Physical Activity", ["Low", "Medium", "High"])

        c10, c11, c12, c13 = st.columns(4)
        smoker = c10.checkbox("Smoker")
        diabetes = c11.checkbox("Diabetes")
        family_history = c12.checkbox("Family History")
        alcohol = c13.checkbox("Alcohol")

        submitted = st.form_submit_button("🔍 Predict Risk")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age, "gender": gender, "bmi": bmi,
            "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
            "cholesterol": cholesterol, "glucose": glucose,
            "heart_rate": heart_rate,
            "smoker": int(smoker), "diabetes": int(diabetes),
            "family_history": int(family_history),
            "physical_activity": physical_activity,
            "alcohol": int(alcohol),
        }])[features]

        prob = model.predict_proba(input_df)[0, 1]
        label = "⚠️ At Risk" if prob >= 0.5 else "✅ Healthy"

        st.markdown("### Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Prediction", label)
        m2.metric("Risk Probability", f"{prob:.1%}")
        m3.metric("Confidence", f"{abs(prob - 0.5) * 2:.1%}")

        if prob >= 0.5:
            st.error(f"⚠️ High risk ({prob:.1%}). Recommend medical consultation.")
        else:
            st.success(f"✅ Low risk ({prob:.1%}). Maintain healthy habits.")

        # Risk bar
        fig, ax = plt.subplots(figsize=(8, 1.2))
        ax.barh([""], [prob], color="#e74c3c" if prob >= 0.5 else "#2ecc71")
        ax.barh([""], [1 - prob], left=[prob], color="#ecf0f1")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Risk Probability")
        ax.set_yticks([])
        st.pyplot(fig)

# ================= TAB 2: EXPLORE =================
with tab2:
    st.subheader("Dataset overview")
    st.dataframe(df.head(100))

    c1, c2, c3 = st.columns(3)
    c1.metric("Patients", f"{len(df):,}")
    c2.metric("At-Risk Rate", f"{df['heart_disease'].mean():.1%}")
    c3.metric("Avg Age", f"{df['age'].mean():.1f}")

    st.markdown("#### Distribution by target")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(data=df, x="age", hue="heart_disease", kde=True, ax=axes[0])
    axes[0].set_title("Age")
    sns.histplot(data=df, x="cholesterol", hue="heart_disease", kde=True, ax=axes[1])
    axes[1].set_title("Cholesterol")
    sns.histplot(data=df, x="bmi", hue="heart_disease", kde=True, ax=axes[2])
    axes[2].set_title("BMI")
    st.pyplot(fig)

    st.markdown("#### At-risk rate by risk factor")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    for ax, col in zip(axes, ["smoker", "diabetes", "family_history", "alcohol"]):
        rate = df.groupby(col)["heart_disease"].mean()
        sns.barplot(x=rate.index, y=rate.values, ax=ax, palette="Set2")
        ax.set_ylabel("At-risk rate")
        ax.set_title(col.title())
    st.pyplot(fig)

# ================= TAB 3: INSIGHTS =================
with tab3:
    st.subheader("Feature importance")
    # Extract feature names from onehot
    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]
    try:
        cat_names = prep.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(
            ["gender", "physical_activity"]
        ).tolist()
    except Exception:
        cat_names = []
    num_names = ["age", "bmi", "systolic_bp", "diastolic_bp", "cholesterol", "glucose", "heart_rate"]
    bin_names = ["smoker", "diabetes", "family_history", "alcohol"]
    feat_names = num_names + cat_names + bin_names

    importances = clf.feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances}) \
               .sort_values("importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, palette="viridis")
    ax.set_title("Top 15 Feature Importances")
    st.pyplot(fig)

    st.markdown("#### Model summary")
    st.json({
        "model_type": type(clf).__name__,
        "n_estimators": clf.n_estimators,
        "max_depth": clf.max_depth,
        "features": features,
    })