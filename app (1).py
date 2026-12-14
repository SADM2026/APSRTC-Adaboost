import streamlit as st
import joblib
import pandas as pd
import numpy as np

st.title("APSRTC Passenger Volume Category Classifier")
st.write("This app predicts whether the passenger volume category is Above or Below the median threshold (37 passengers) based on route and bus details.")

# Load the saved model
@st.cache_resource
def load_model():
    return joblib.load('adaboost_classifier.sav')

model = load_model()

# User inputs for features (excluding 'passengers')
st.header("Input Features")

capacity = st.number_input("Bus Capacity", min_value=10, max_value=100, value=50)
occupancy_rate = st.number_input("Occupancy Rate (%)", min_value=0.0, max_value=100.0, value=65.0)
distance_km = st.number_input("Distance (km)", min_value=1.0, max_value=1000.0, value=300.0)
fare_per_passenger = st.number_input("Fare per Passenger", min_value=1.0, max_value=2000.0, value=500.0)
revenue = st.number_input("Revenue Generated", min_value=0.0, max_value=100000.0, value=25000.0)
fuel_consumed_liters = st.number_input("Fuel Consumed (Liters)", min_value=1.0, max_value=500.0, value=75.0)
month = st.slider("Month of the Year", min_value=1, max_value=12, value=6)
day_of_week = st.slider("Day of the Week (0=Monday, 6=Sunday)", min_value=0, max_value=6, value=2)

# Build the prediction vector
input_data = pd.DataFrame([[capacity, occupancy_rate, distance_km, fare_per_passenger, revenue, fuel_consumed_liters, month, day_of_week]], 
                          columns=['capacity', 'occupancy_rate', 'distance_km', 'fare_per_passenger', 'revenue', 'fuel_consumed_liters', 'month', 'day_of_week'])

if st.button("Classify Volume"):
    prediction = model.predict(input_data)[0]
    
    if prediction == 1:
        st.success("The passenger volume is predicted to be **Above Median** (> 37 passengers).")
    else:
        st.warning("The passenger volume is predicted to be **At or Below Median** (<= 37 passengers).")
