"""Cardiovascular Disease Prediction - classroom demo (Streamlit).

Educational use only. Not medical advice. Entered values are used only to compute
the on-screen prediction: nothing is saved, logged or sent anywhere.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cardiovascular Disease Prediction (demo)", page_icon="🫀", layout="centered")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "cardio_model.joblib")


bundle = load_bundle()
pipeline = bundle["pipeline"]
features = bundle["features"]
metrics = bundle["test_metrics"]

st.title("🫀 Cardiovascular Disease Prediction")
st.warning(
    "**Classroom machine-learning demo only. This is not medical advice, a diagnosis or a screening tool.** "
    "Use invented example values, not a real person's health data. "
    "Nothing you enter is saved, logged or sent anywhere."
)
st.caption(
    f"Model: {bundle['model_name']} ({bundle['model_version'].lower()}) trained on the Kaggle "
    f"Cardiovascular Disease dataset (70,000 records). Test ROC-AUC {metrics['roc_auc']:.3f}, "
    f"accuracy {metrics['accuracy']:.3f}."
)

st.subheader("Example patient (invented values)")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age (years)", 18, 100, 52)
    gender = st.selectbox("Gender code in the dataset", [1, 2], index=0,
                          help="The dataset uses codes 1 and 2 without a verified meaning.")
    height = st.number_input("Height (cm)", 100, 230, 165)
    weight = st.number_input("Weight (kg)", 25.0, 300.0, 70.0, step=0.5)
    ap_hi = st.number_input("Systolic blood pressure (ap_hi)", 60, 300, 120)
    ap_lo = st.number_input("Diastolic blood pressure (ap_lo)", 30, 200, 80)
with col2:
    cholesterol = st.selectbox("Cholesterol level", [1, 2, 3],
                               format_func=lambda v: {1: "1 - normal", 2: "2 - above normal", 3: "3 - well above normal"}[v])
    gluc = st.selectbox("Glucose level", [1, 2, 3],
                        format_func=lambda v: {1: "1 - normal", 2: "2 - above normal", 3: "3 - well above normal"}[v])
    smoke = st.checkbox("Smoker")
    alco = st.checkbox("Drinks alcohol")
    active = st.checkbox("Physically active", value=True)

if st.button("Predict", type="primary"):
    if ap_hi <= ap_lo:
        st.error("Systolic pressure must be higher than diastolic pressure.")
    else:
        row = pd.DataFrame([{
            "age_years": float(age), "height": float(height), "weight": float(weight),
            "ap_hi": float(ap_hi), "ap_lo": float(ap_lo),
            "gender": gender, "cholesterol": cholesterol, "gluc": gluc,
            "smoke": int(smoke), "alco": int(alco), "active": int(active),
        }])
        row["bmi"] = row["weight"] / (row["height"] / 100) ** 2
        row["pulse_pressure"] = row["ap_hi"] - row["ap_lo"]
        probability = float(pipeline.predict_proba(row[features])[:, 1][0])
        st.subheader("Model output")
        st.metric("Probability of the dataset's cardio = 1 label", f"{probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.write(
            "Label predicted at the 0.5 threshold: "
            + ("**cardio = 1**" if probability >= 0.5 else "**cardio = 0**")
            + f" (BMI computed: {row['bmi'].iloc[0]:.1f}, pulse pressure: {row['pulse_pressure'].iloc[0]:.0f})."
        )
        st.info(
            "This number describes what the model learned from one practice dataset. It does not mean a person "
            "has or does not have heart disease. For health questions, talk to a clinician."
        )

with st.expander("About the model"):
    st.write(
        f"Accuracy {metrics['accuracy']:.3f} | precision {metrics['precision']:.3f} | "
        f"recall {metrics['recall']:.3f} | F1 {metrics['f1']:.3f} | ROC-AUC {metrics['roc_auc']:.3f} "
        f"on a held-out 20% test set. Brier score {bundle['brier_score']:.3f}. "
        "Engineered inside the app: BMI and pulse pressure."
    )
