import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wine Cultivar Prediction", layout="centered")

MODEL_PATH = "model/wine_cultivar_model.pkl"

st.title("Wine Cultivar Origin Prediction System")
st.write("Predict wine cultivar (Cultivar 1, 2, or 3) using 6 chemical properties.")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: {MODEL_PATH}\n\nRun training first (the notebook or a training script).")
    st.stop()

model = joblib.load(MODEL_PATH)
expected = list(getattr(model, "feature_names_in_", []))
st.caption(f"Model expects: {expected}")




# These MUST match the 6 features used in training
st.subheader("Enter Wine Chemical Properties (6 features)")

alcohol = st.number_input("Alcohol", value=13.0, format="%.4f")
malic_acid = st.number_input("Malic Acid", value=2.0, format="%.4f")
ash = st.number_input("Ash", value=2.3, format="%.4f")
magnesium = st.number_input("Magnesium", value=100.0, format="%.4f")
color_intensity = st.number_input("Color Intensity", value=5.0, format="%.4f")
proline = st.number_input("Proline", value=700.0, format="%.4f")

if st.button("Predict Cultivar"):
    input_df = pd.DataFrame([{
        "alcohol": alcohol,
        "malic_acid": malic_acid,
        "ash": ash,
        "magnesium": magnesium,
        "color_intensity": color_intensity,
        "proline": proline
    }])

    pred = model.predict(input_df)[0]  # 0,1,2
    probs = model.predict_proba(input_df)[0]

    st.success(f"Predicted Cultivar: **Cultivar {pred + 1}**")
    st.write(
        f"Probabilities → Cultivar 1: {probs[0]:.2%} | "
        f"Cultivar 2: {probs[1]:.2%} | "
        f"Cultivar 3: {probs[2]:.2%}"
    )
