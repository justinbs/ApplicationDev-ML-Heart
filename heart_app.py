import streamlit as st
import numpy as np
from pathlib import Path
import joblib
import json
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

st.set_page_config(page_title="Heart Failure Risk (MLP)", page_icon="❤️", layout="centered")
st.title("Heart Failure Death Event Prediction (MLP)")

MODEL_DIR = Path("models")
model = load_model(MODEL_DIR / "heart_mlp.h5")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
feature_names = [x.strip() for x in (MODEL_DIR / "feature_names.txt").read_text().splitlines()]
hist_path = MODEL_DIR / "training_history.json"

st.markdown("**Enter patient factors:**")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("age", min_value=1.0, max_value=120.0, value=60.0, step=1.0)
    anaemia = st.selectbox("anaemia (1=yes, 0=no)", [0,1], index=0)
    creatinine_phosphokinase = st.number_input("creatinine_phosphokinase", min_value=1.0, value=250.0)
    diabetes = st.selectbox("diabetes (1=yes, 0=no)", [0,1], index=0)
    ejection_fraction = st.number_input("ejection_fraction", min_value=1.0, max_value=100.0, value=35.0)

with col2:
    high_blood_pressure = st.selectbox("high_blood_pressure (1=yes, 0=no)", [0,1], index=0)
    platelets = st.number_input("platelets", min_value=1.0, value=250000.0)
    serum_creatinine = st.number_input("serum_creatinine", min_value=0.0, value=1.2, step=0.1)
    serum_sodium = st.number_input("serum_sodium", min_value=100.0, max_value=200.0, value=137.0, step=1.0)
    sex = st.selectbox("sex (1=male, 0=female)", [0,1], index=1)
    smoking = st.selectbox("smoking (1=yes, 0=no)", [0,1], index=0)
    time = st.number_input("time (follow-up days)", min_value=1, value=120, step=1)

values = {
    "age": age,
    "anaemia": anaemia,
    "creatinine_phosphokinase": creatinine_phosphokinase,
    "diabetes": diabetes,
    "ejection_fraction": ejection_fraction,
    "high_blood_pressure": high_blood_pressure,
    "platelets": platelets,
    "serum_creatinine": serum_creatinine,
    "serum_sodium": serum_sodium,
    "sex": sex,
    "smoking": smoking,
    "time": time
}
x = np.array([[values[name] for name in feature_names]], dtype=float)
x_scaled = scaler.transform(x)

if st.button("Predict"):
    prob = float(model.predict(x_scaled)[0][0])
    st.subheader(f"Predicted probability of **DEATH_EVENT = 1**: {prob:.3f}")
    st.progress(min(1.0, prob))
    st.caption("Class threshold = 0.5 (adjustable in training).")

if hist_path.exists():
    st.markdown("### Training Curves")
    hist = json.loads(hist_path.read_text())
    if "loss" in hist and "val_loss" in hist:
        fig1 = plt.figure()
        plt.plot(hist["loss"], label="train loss")
        plt.plot(hist["val_loss"], label="val loss")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
        st.pyplot(fig1)
    if "accuracy" in hist and "val_accuracy" in hist:
        fig2 = plt.figure()
        plt.plot(hist["accuracy"], label="train acc")
        plt.plot(hist["val_accuracy"], label="val acc")
        plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend()
        st.pyplot(fig2)

st.markdown("---")
st.caption("Model: MLP (Keras). Features standardized with StandardScaler.")
