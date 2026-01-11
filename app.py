import streamlit as st
import numpy as np
import joblib

model = joblib.load("wine_model.pkl")
pca = joblib.load("pca.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Wine Class Prediction")

inputs = []
for i in range(13):
    inputs.append(st.number_input(f"Feature {i+1}", value=0.0))

if st.button("Predict"):
    arr = np.array(inputs).reshape(1, -1)
    arr = scaler.transform(arr)
    arr = pca.transform(arr)
    pred = model.predict(arr)
    st.success(f"Predicted Class: {pred[0]}")
