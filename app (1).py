import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the saved model
@st.cache_resource
def load_model():
    with open('adaboost_model.sav', 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

st.title("🚌 APSRTC Bus Revenue Category Predictor")
st.write("Enter the bus trip details below to predict if the revenue will be **High** (above median) or **Low** (below median).")

# Input fields based on dataset features
capacity = st.number_input("Bus Capacity", min_value=10, max_value=100, value=50)
passengers = st.number_input("Passengers Count", min_value=0, max_value=100, value=30)
occupancy_rate = st.number_input("Occupancy Rate (%)", min_value=0.0, max_value=100.0, value=60.0)
distance_km = st.number_input("Distance (km)", min_value=1.0, max_value=1000.0, value=300.0)
fare_per_passenger = st.number_input("Fare per Passenger", min_value=1.0, max_value=5000.0, value=500.0)
fuel_consumed_liters = st.number_input("Fuel Consumed (Liters)", min_value=1.0, max_value=500.0, value=75.0)
month = st.slider("Month", min_value=1, max_value=12, value=6)
day_of_week = st.slider("Day of the Week (1=Monday, 7=Sunday)", min_value=1, max_value=7, value=3)

# Create input DataFrame
input_data = pd.DataFrame([{
    'capacity': capacity,
    'passengers': passengers,
    'occupancy_rate': occupancy_rate,
    'distance_km': distance_km,
    'fare_per_passenger': fare_per_passenger,
    'fuel_consumed_liters': fuel_consumed_liters,
    'month': month,
    'day_of_week': day_of_week
}])

# Predict
if st.button("Predict Revenue Class"):
    prediction = model.predict(input_data)[0]
    
    if prediction == 1:
        st.success("📈 Prediction: **High Revenue** (Above Median)")
    else:
        st.warning("📉 Prediction: **Low Revenue** (Below/Equal to Median)")
