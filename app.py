
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Cab Flow | Demand Prediction",
    page_icon="🚕",
    layout="wide"
)

# Load trained model and historical data
@st.cache_resource
def load_model():
    return joblib.load("cab_flow_model.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("Cab_Flow_Cleaned_Data.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df

try:
    model = load_model()
    data = load_data()
    locations = sorted(data["Pickup Location"].unique())

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# Website heading
st.title("🚕 Cab Flow")
st.subheader("Smart Cab Demand Prediction System")

st.write(
    "Predict hourly cab demand using historical booking "
    "patterns across Delhi NCR pickup locations."
)

st.divider()

# Sidebar
st.sidebar.title("Cab Flow Controls")

selected_location = st.sidebar.selectbox(
    "Select Pickup Location",
    locations
)

st.sidebar.info(
    "This prototype predicts demand for the next hour "
    "using the latest available historical booking data."
)

# Filter selected location
location_data = (
    data[data["Pickup Location"] == selected_location]
    .sort_values("datetime")
    .reset_index(drop=True)
)

if len(location_data) < 24:
    st.error("Not enough historical data for this location.")
    st.stop()

# Latest available historical record
latest = location_data.iloc[-1]
latest_time = latest["datetime"]
target_time = latest_time + pd.Timedelta(hours=1)

# Historical demand series
demand_series = location_data.set_index("datetime")["demand"]

# Previous hour demand
lag_1 = float(latest["demand"])

# Previous day and previous week demand
lag_24_time = target_time - pd.Timedelta(hours=24)
lag_168_time = target_time - pd.Timedelta(hours=168)

lag_24 = float(
    demand_series.get(lag_24_time, location_data["demand"].tail(24).mean())
)

lag_168 = float(
    demand_series.get(lag_168_time, location_data["demand"].tail(168).mean())
)

# Average of the previous 24 available hours
rolling_mean_24 = float(location_data["demand"].tail(24).mean())

# Create model input
input_data = pd.DataFrame([{
    "Pickup Location": selected_location,
    "hour": target_time.hour,
    "dayofweek": target_time.dayofweek,
    "month": target_time.month,
    "is_weekend": int(target_time.dayofweek >= 5),
    "lag_1": lag_1,
    "lag_24": lag_24,
    "lag_168": lag_168,
    "rolling_mean_24": rolling_mean_24
}])

# Generate prediction
prediction = max(0, float(model.predict(input_data)[0]))
predicted_demand = int(round(prediction))

# Dashboard metrics
st.subheader("Demand Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted Cab Demand",
        f"{predicted_demand} bookings"
    )

with col2:
    st.metric(
        "Pickup Location",
        selected_location
    )

with col3:
    st.metric(
        "Prediction Hour",
        target_time.strftime("%d %b, %I %p")
    )

st.caption(
    f"Prediction is for the hour beginning "
    f"{target_time.strftime('%d %B %Y, %I:%M %p')}."
)

st.divider()

# Historical statistics
st.subheader("Historical Demand Analysis")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Recorded Pickups",
        f"{int(location_data['demand'].sum()):,}"
    )

with col2:
    st.metric(
        "Average Hourly Demand",
        f"{location_data['demand'].mean():.2f}"
    )

with col3:
    st.metric(
        "Highest Recorded Hourly Demand",
        f"{int(location_data['demand'].max())}"
    )

# Hourly demand graph
st.subheader("Average Demand by Hour")

hourly_pattern = (
    location_data.groupby("hour")["demand"].mean()
    .reindex(range(24), fill_value=0)
)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(
    hourly_pattern.index,
    hourly_pattern.values,
    marker="o"
)
ax.set_xlabel("Hour of the Day")
ax.set_ylabel("Average Bookings")
ax.set_title(f"Hourly Demand - {selected_location}")
ax.set_xticks(range(24))
ax.grid(True, alpha=0.3)

st.pyplot(fig)
plt.close(fig)

# Top pickup locations
st.subheader("Top 10 Pickup Locations")

top_locations = (
    data.groupby("Pickup Location")["demand"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

fig2, ax2 = plt.subplots(figsize=(12, 5))
top_locations.sort_values().plot(kind="barh", ax=ax2)
ax2.set_xlabel("Total Completed Pickups")
ax2.set_ylabel("Pickup Location")
ax2.set_title("Top 10 Locations by Recorded Demand")

st.pyplot(fig2)
plt.close(fig2)

# Historical records
with st.expander("View historical demand records"):
    st.dataframe(
        location_data[
            ["datetime", "demand", "hour", "dayofweek"]
        ].tail(50),
        use_container_width=True
    )

st.divider()

st.caption(
    "Cab Flow | Machine Learning Based Cab Demand Prediction "
    "| Academic Project Prototype"
)
