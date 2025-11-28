import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and feature columns
model = joblib.load('churn_model.pkl')
feature_columns = joblib.load('feature_columns.pkl')

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📞 Customer Churn Prediction App By MMG_Myanmar Girls")
st.write("Predict whether a telecom customer will churn.")

# -----------------------------------------------
# User Inputs
def user_input_features():
    gender = st.selectbox('Gender', ('Male', 'Female'))
    SeniorCitizen = st.selectbox('Senior Citizen', (0, 1))
    Partner = st.selectbox('Has Partner', ('Yes', 'No'))
    Dependents = st.selectbox('Has Dependents', ('Yes', 'No'))
    tenure = st.slider('Tenure (Months)', 0, 72, 12)
    MonthlyCharges = st.number_input('Monthly Charges', 0, 200, 50)
    TotalCharges = st.number_input('Total Charges', 0, 9000, 1000)
    
    InternetService = st.selectbox('Internet Service', ('DSL', 'Fiber optic', 'No'))
    Contract = st.selectbox('Contract Type', ('Month-to-month', 'One year', 'Two year'))
    PaymentMethod = st.selectbox('Payment Method', (
        'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
    ))

    data = {
        'gender_Male': 1 if gender == 'Male' else 0,
        'SeniorCitizen': SeniorCitizen,
        'Partner_Yes': 1 if Partner == 'Yes' else 0,
        'Dependents_Yes': 1 if Dependents == 'Yes' else 0,
        'tenure': tenure,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges,
        'InternetService_Fiber optic': 1 if InternetService == 'Fiber optic' else 0,
        'InternetService_No': 1 if InternetService == 'No' else 0,
        'Contract_One year': 1 if Contract == 'One year' else 0,
        'Contract_Two year': 1 if Contract == 'Two year' else 0,
        'PaymentMethod_Credit card (automatic)': 1 if PaymentMethod == 'Credit card (automatic)' else 0,
        'PaymentMethod_Electronic check': 1 if PaymentMethod == 'Electronic check' else 0,
        'PaymentMethod_Mailed check': 1 if PaymentMethod == 'Mailed check' else 0
    }
    
    input_df = pd.DataFrame([data], columns=feature_columns).fillna(0)
    return input_df

# -----------------------------------------------
input_df = user_input_features()

if st.button('Predict Churn'):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    if prediction == 1:
        st.error(f"❗ This customer is likely to churn. (Probability: {probability:.2f})")
    else:
        st.success(f"✅ This customer is not likely to churn. (Probability: {probability:.2f})")
