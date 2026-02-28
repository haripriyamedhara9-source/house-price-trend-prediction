import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load('house_model.pkl')

st.title("🏠 House Price Prediction App")

st.write("Enter house details below:")

# User Inputs
area = st.number_input("Area (in sq ft)", min_value=500, max_value=5000)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10)

if st.button("Predict Price"):
    input_data = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(input_data)
    
    st.success(f"Estimated House Price: ₹ {int(prediction[0]):,}")