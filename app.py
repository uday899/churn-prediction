# gender -> 1 female 0 male
# churn ->  1 Yes    0 No
# order: 'Age', 'Gender', 'Tenure', 'MonthlyCharges'

import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scalar.pkl")
model = joblib.load("model.pkl")

st.title("Churn Prediction App")
st.divider()

st.write("Please enter the values and hit the Predict button")

st.divider()

age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
tenure = st.number_input("Enter Tenure", min_value=0, max_value=130, value=10)
monthlycharge = st.number_input("Enter Monthly Charge", min_value=30, max_value=150)
gender = st.selectbox("Enter Gender", ["male", "female"])

st.divider()

predictbutton = st.button("Predict")

if predictbutton:
    
    # Correct gender encoding
    gender_selected = 1 if gender == "female" else 0
    
    # Correct feature order
    X = [age, gender_selected, tenure, monthlycharge]
    
    # Convert to 2D array
    X_array = np.array([X])
    
    # Scale input
    X_scaled = scaler.transform(X_array)
    
    # Predict
    prediction = model.predict(X_scaled)[0]
    
    predicted = "Yes (Churn)" if prediction == 1 else "No (Not Churn)"
    
    st.success(f"Prediction: {predicted}")

else:
    st.info("Please enter values and click Predict")