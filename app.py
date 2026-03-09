import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model
model = joblib.load("insurance_model.pkl")

st.title("Medical Insurance Cost Prediction")

# User inputs
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

# Prepare input
input_df = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "sex_male": [1 if sex=="male" else 0],
    "smoker_yes": [1 if smoker=="yes" else 0],
    "region_northwest": [1 if region=="northwest" else 0],
    "region_southeast": [1 if region=="southeast" else 0],
    "region_southwest": [1 if region=="southwest" else 0],
})

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_df)
    st.success(f"Estimated Insurance Cost: ${prediction[0]:,.2f}")