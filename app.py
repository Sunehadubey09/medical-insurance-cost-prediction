"""
Medical Insurance Cost Predictor - simple Streamlit UI

How to run (in the folder that contains app.py and insurance_model.joblib):
    pip install streamlit scikit-learn pandas joblib
    streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st


def add_features(X):
    """Same feature engineering used when training the model."""
    X = X.copy()
    smoker = (X["smoker"] == "yes").astype(int)
    X["obese_smoker"] = ((X["bmi"] >= 30) & (smoker == 1)).astype(int)
    X["bmi_smoker"] = X["bmi"] * smoker
    return X


@st.cache_resource
def load_model():
    return joblib.load("insurance_model.joblib")


st.set_page_config(page_title="Insurance Cost Predictor", page_icon="💊")
st.title("Medical Insurance Cost Predictor")
st.write("Enter the customer's details to estimate their annual medical insurance charge.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    sex = st.selectbox("Sex", ["female", "male"])
    bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=28.0, step=0.1)
with col2:
    children = st.number_input("Number of children", min_value=0, max_value=10, value=0, step=1)
    smoker = st.selectbox("Smoker", ["no", "yes"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Predict charge", type="primary"):
    row = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children,
                         "smoker": smoker, "region": region}])
    charge = float(load_model().predict(add_features(row))[0])
    st.success(f"Predicted insurance charge: ${charge:,.2f}")
    if smoker == "yes" and bmi >= 30:
        st.warning("Smoking combined with a BMI of 30 or more is the biggest cost driver in this model.")
    elif smoker == "yes":
        st.info("Smoking roughly triples expected charges compared with a similar non-smoker.")

st.caption("Model: Linear Regression with engineered smoker × BMI features (test R² ≈ 0.91).")
