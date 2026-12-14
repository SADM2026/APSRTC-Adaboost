import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="APSRTC Bus Revenue Predictor",
    page_icon="🚌",
    layout="centered"
)

st.title("🚌 APSRTC Bus Revenue Category Predictor")
st.write(
    "Enter the bus trip details below to predict whether the trip "
    "will fall into the High or Low revenue category."
)

# Keep the model in the same folder as this app.py file.
MODEL_PATH = Path(__file__).resolve().parent / "adaboost_model.sav"


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


# Load the trained model and show a useful error if it is unavailable.
if not MODEL_PATH.is_file():
    st.error(
        "Model file not found. Ensure 'adaboost_model.sav' is uploaded "
        "to the same GitHub repository folder as app.py."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

st.success("Trained AdaBoost model loaded successfully.")

st.subheader("Bus trip details")

capacity = st.number_input("Bus Capacity", min_value=10, max_value=100, value=50)
passengers = st.number_input("Passengers Count", min_value=0, max_value=100, value=30)
occupancy_rate = st.number_input(
    "Occupancy Rate (%)", min_value=0.0, max_value=100.0, value=60.0
)
distance_km = st.number_input(
    "Distance (km)", min_value=1.0, max_value=1000.0, value=300.0
)
fare_per_passenger = st.number_input(
    "Fare per Passenger", min_value=1.0, max_value=5000.0, value=500.0
)
fuel_consumed_liters = st.number_input(
    "Fuel Consumed (Liters)", min_value=1.0, max_value=500.0, value=75.0
)
month = st.slider("Month", min_value=1, max_value=12, value=6)
day_of_week = st.slider(
    "Day of the Week (1=Monday, 7=Sunday)",
    min_value=1,
    max_value=7,
    value=3
)

if st.button("Predict Revenue Class", type="primary"):
    input_data = pd.DataFrame([{
        "capacity": capacity,
        "passengers": passengers,
        "occupancy_rate": occupancy_rate,
        "distance_km": distance_km,
        "fare_per_passenger": fare_per_passenger,
        "fuel_consumed_liters": fuel_consumed_liters,
        "month": month,
        "day_of_week": day_of_week
    }])

    # Keep feature order consistent with the model where available.
    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        input_data = input_data.loc[:, list(expected_features)]

    try:
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.success("📈 Prediction: HIGH REVENUE (above median)")
        else:
            st.warning("📉 Prediction: LOW REVENUE (below or equal to median)")

        st.caption(
            "This is a model prediction based on the supplied trip details, "
            "not a guaranteed actual revenue outcome."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
