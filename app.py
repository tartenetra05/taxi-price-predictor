
import streamlit as st
import joblib
import pandas as pd

# Page settings
st.set_page_config(
    page_title="FareCast | Taxi Fare Estimator",
    page_icon="🚕",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("random_forest_taxi_model.pkl")

model = load_model()

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #F7F5EF;
    color: #252923;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #252923;
}

.hero {
    background: #E8EDE3;
    padding: 32px;
    border-radius: 24px;
    margin-bottom: 28px;
}

.hero-label {
    color: #64745F;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-size: 42px;
    font-weight: 700;
    margin: 8px 0;
    color: #252923;
}

.hero-subtitle {
    color: #62685F;
    font-size: 17px;
}

div.stButton > button {
    background-color: #344A36;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px 24px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #49634A;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #E6E4DC;
}
</style>
""", unsafe_allow_html=True)

# Website header
st.markdown("""
<div class="hero">
    <div class="hero-label">FARECAST · SMART TRAVEL</div>
    <div class="hero-title">Your journey,<br>priced thoughtfully.</div>
    <div class="hero-subtitle">
        Estimate your taxi fare before you travel.
        Simple, quick, and transparent.
    </div>
</div>
""", unsafe_allow_html=True)

st.subheader("Plan your trip")
st.write("Enter your trip details to get an estimated fare.")

# Input form
with st.form("fare_form"):
    col1, col2 = st.columns(2)

    with col1:
        distance = st.number_input(
            "Trip distance (km)",
            min_value=0.1,
            value=5.0,
            step=0.5
        )

        duration = st.number_input(
            "Trip duration (minutes)",
            min_value=1.0,
            value=15.0,
            step=1.0
        )

        passengers = st.selectbox(
            "Passengers",
            [1, 2, 3, 4, 5, 6]
        )

        time_of_day = st.selectbox(
            "Time of day",
            ["Morning", "Afternoon", "Evening", "Night"]
        )

    with col2:
        day_of_week = st.selectbox(
            "Day",
            ["Weekday", "Weekend"]
        )

        traffic = st.selectbox(
            "Traffic conditions",
            ["Low", "Medium", "High"]
        )

        weather = st.selectbox(
            "Weather",
            ["Clear", "Rain", "Snow"]
        )

    st.markdown("#### Fare rates")

    rate_col1, rate_col2, rate_col3 = st.columns(3)

    with rate_col1:
        base_fare = st.number_input(
            "Base fare (₹)",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

    with rate_col2:
        per_km_rate = st.number_input(
            "Per km rate (₹)",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

    with rate_col3:
        per_minute_rate = st.number_input(
            "Per minute rate (₹)",
            min_value=0.0,
            value=0.5,
            step=0.1
        )

    submitted = st.form_submit_button("Estimate my fare")

# Prediction

# Prediction
if submitted:
    input_data = pd.DataFrame([{
        "Trip_Distance_km": distance,
        "Time_of_Day": time_of_day,
        "Day_of_Week": day_of_week,
        "Passenger_Count": passengers,
        "Traffic_Conditions": traffic,
        "Weather": weather,
        "Base_Fare": base_fare,
        "Per_Km_Rate": per_km_rate,
        "Per_Minute_Rate": per_minute_rate,
        "Trip_Duration_Minutes": duration
    }])

    prediction = model.predict(input_data)[0]

    st.markdown("---")

    st.markdown("""
    <div style="
        background: #FFFFFF;
        border: 1px solid #E6E4DC;
        border-radius: 24px;
        padding: 30px;
        margin-top: 20px;
    ">
        <div style="
            color: #78816F;
            font-size: 13px;
            letter-spacing: 2px;
            font-weight: 600;
        ">
            YOUR FARE ESTIMATE
        </div>
        <div style="
            color: #263528;
            font-size: 42px;
            font-weight: 700;
            margin: 8px 0;
        ">
            ₹""" + f"{prediction:,.2f}" + """
        </div>
        <div style="color: #777D73; font-size: 15px;">
            Estimated price for your journey
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Your trip")

    summary1, summary2, summary3 = st.columns(3)

    with summary1:
        st.metric("Distance", f"{distance:g} km")

    with summary2:
        st.metric("Duration", f"{duration:g} min")

    with summary3:
        st.metric("Passengers", passengers)

    st.markdown("""
    <div style="
        background: #E8EDE3;
        border-radius: 16px;
        padding: 18px 22px;
        color: #596653;
        font-size: 14px;
        margin-top: 18px;
    ">
        This estimate is generated by a machine learning model.
        Actual taxi fares may vary depending on the service provider
        and real-world conditions.
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="
    text-align: center;
    color: #8A8D82;
    font-size: 13px;
    padding: 35px 0 10px 0;
">
    FARECAST · Smart travel, clearer estimates
</div>
""", unsafe_allow_html=True)
