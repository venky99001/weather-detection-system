st.write("NEW VERSION RUNNING")
from streamlit_autorefresh import st_autorefresh
import streamlit as st
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os
import requests
from datetime import datetime
import pandas as pd
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="INSAT Weather Monitoring System",
    layout="wide"
)

# ==========================================
# SESSION STATE
# ==========================================

if "cloud_history" not in st.session_state:
    st.session_state.cloud_history = []

if "intensity_history" not in st.session_state:
    st.session_state.intensity_history = []

if "time_history" not in st.session_state:
    st.session_state.time_history = []

# ==========================================
# CREATE FOLDERS
# ==========================================

os.makedirs(
    "outputs",
    exist_ok=True
)

os.makedirs(
    "data/raw",
    exist_ok=True
)

# ==========================================
# LIVE WEATHER IMAGE URL
# ==========================================

IMAGE_URL = "https://mausam.imd.gov.in/Satellite/3Dglobe_ir1.jpg"

# ==========================================
# DOWNLOAD WEATHER IMAGE
# ==========================================

try:

    response = requests.get(
        IMAGE_URL,
        timeout=10
    )

    if response.status_code == 200:

        with open(
            "data/raw/live_weather.jpg",
            "wb"
        ) as file:

            file.write(response.content)

except:

    st.error(
        "Unable to download weather image"
    )

# ==========================================
# TITLE
# ==========================================

st.title(
    "Real-Time INSAT Weather Visualization System"
)

st.markdown(
    "### Satellite-Based Weather Monitoring and Analytics Dashboard"
)

# ==========================================
# CITY WEATHER SEARCH
# ==========================================

st.subheader("City Weather Forecast")

city = st.text_input(
    "Enter City Name"
)

# ------------------------------------------
# ADD YOUR API KEY HERE
# ------------------------------------------

"API_KEY = "e6cf89e883aa36fc13190f4416054dc4""

if city:

    weather_url = (
        f"https://api.openweathermap.org/data/2.5/weather?"
        f"q={city}&appid={API_KEY}&units=metric"
    )

    response = requests.get(weather_url)

    if response.status_code == 200:

        data = response.json()

        temperature = data["main"]["temp"]

        humidity = data["main"]["humidity"]

        wind_speed = data["wind"]["speed"]

        condition = data["weather"][0]["main"]

        description = data["weather"][0]["description"]

        pressure = data["main"]["pressure"]

        visibility = data["visibility"] / 1000

        st.success(
            f"Current Weather in {city}: {condition}"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Temperature",
            f"{temperature} °C"
        )

        col2.metric(
            "Humidity",
            f"{humidity}%"
        )

        col3.metric(
            "Wind Speed",
            f"{wind_speed} m/s"
        )

        col4.metric(
            "Pressure",
            f"{pressure} hPa"
        )

        st.info(
            f"Description: {description}"
        )

        st.info(
            f"Visibility: {visibility} km"
        )

    else:

        st.error(
            "City not found or invalid API key"
        )

# ==========================================
# AUTO REFRESH
# ==========================================

st_autorefresh(
    interval=60000,
    key="weather_refresh"
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header(
    "Dashboard Controls"
)

threshold_value = st.sidebar.slider(
    "Threshold Value",
    0,
    255,
    100
)

# ==========================================
# READ IMAGE
# ==========================================

image = cv2.imread(
    "data/raw/live_weather.jpg",
    cv2.IMREAD_GRAYSCALE
)

# ==========================================
# PROCESS IMAGE
# ==========================================

if image is not None:

    # --------------------------------------
    # NORMALIZATION
    # --------------------------------------

    normalized = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    normalized = normalized.astype(
        np.uint8
    )

    # --------------------------------------
    # BLUR IMAGE
    # --------------------------------------

    blurred = cv2.GaussianBlur(
        normalized,
        (5,5),
        0
    )

    # --------------------------------------
    # THRESHOLDING
    # --------------------------------------

    _, threshold = cv2.threshold(
        blurred,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )

    # --------------------------------------
    # FIND CONTOURS
    # --------------------------------------

    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # --------------------------------------
    # DRAW CONTOURS
    # --------------------------------------

    output = cv2.cvtColor(
        normalized,
        cv2.COLOR_GRAY2BGR
    )

    cv2.drawContours(
        output,
        contours,
        -1,
        (0,255,0),
        2
    )

    # ======================================
    # WEATHER ANALYTICS
    # ======================================

    cloud_pixels = np.sum(
        threshold == 255
    )

    total_pixels = threshold.size

    cloud_percentage = (
        cloud_pixels / total_pixels
    ) * 100

    average_intensity = np.mean(
        normalized
    )

    max_intensity = np.max(
        normalized
    )

    # ======================================
    # WEATHER STATUS
    # ======================================

    if cloud_percentage < 20:

        weather_status = "Sunny"

    elif cloud_percentage < 50:

        weather_status = "Partly Cloudy"

    elif cloud_percentage < 80:

        weather_status = "Cloudy"

    else:

        weather_status = "Rainy / Stormy"

    # ======================================
    # STORE HISTORY
    # ======================================

    st.session_state.cloud_history.append(
        cloud_percentage
    )

    st.session_state.intensity_history.append(
        average_intensity
    )

    st.session_state.time_history.append(
        datetime.now().strftime("%H:%M:%S")
    )

    # ======================================
    # WEATHER ANALYTICS
    # ======================================

    st.subheader(
        "Weather Analytics"
    )

    st.success(
        f"Detected Weather Condition: {weather_status}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Cloud Coverage",
        f"{cloud_percentage:.2f}%"
    )

    col2.metric(
        "Detected Regions",
        len(contours)
    )

    col3.metric(
        "Average Intensity",
        round(average_intensity,2)
    )

    col4.metric(
        "Maximum Intensity",
        max_intensity
    )

    # ======================================
    # IMAGE VISUALIZATION
    # ======================================

    st.subheader(
        "Satellite Image Analysis"
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20,5)
    )

    # --------------------------------------
    # ORIGINAL
    # --------------------------------------

    axes[0].imshow(
        normalized,
        cmap='gray'
    )

    axes[0].set_title(
        "Original"
    )

    # --------------------------------------
    # THRESHOLD
    # --------------------------------------

    axes[1].imshow(
        threshold,
        cmap='gray'
    )

    axes[1].set_title(
        "Threshold"
    )

    # --------------------------------------
    # CONTOURS
    # --------------------------------------

    axes[2].imshow(
        output
    )

    axes[2].set_title(
        "Contours"
    )

    # --------------------------------------
    # HEATMAP
    # --------------------------------------

    heat = axes[3].imshow(
        normalized,
        cmap='jet'
    )

    axes[3].set_title(
        "Heatmap"
    )

    plt.colorbar(
        heat,
        ax=axes[3]
    )

    for ax in axes:
        ax.axis("off")

    st.pyplot(fig)

    # ======================================
    # HISTOGRAM
    # ======================================

    st.subheader(
        "Pixel Intensity Histogram"
    )

    fig2, ax2 = plt.subplots(
        figsize=(10,4)
    )

    ax2.hist(
        normalized.ravel(),
        bins=50,
        color='blue'
    )

    ax2.set_title(
        "Pixel Intensity Distribution"
    )

    ax2.set_xlabel(
        "Intensity"
    )

    ax2.set_ylabel(
        "Frequency"
    )

    st.pyplot(fig2)

    # ======================================
    # TREND DATAFRAME
    # ======================================

    trend_df = pd.DataFrame({

        "Time":
        st.session_state.time_history,

        "Cloud Coverage":
        st.session_state.cloud_history,

        "Intensity":
        st.session_state.intensity_history

    })

    # ======================================
    # TREND CHART
    # ======================================

    st.subheader(
        "Weather Trends"
    )

    chart = px.line(
        trend_df,
        x="Time",
        y=[
            "Cloud Coverage",
            "Intensity"
        ],
        markers=True
    )

    st.plotly_chart(
        chart,
        use_container_width=True
    )

    # ======================================
    # DATA TABLE
    # ======================================

    st.subheader(
        "Weather Data Table"
    )

    st.dataframe(
        trend_df,
        use_container_width=True
    )

else:

    st.error(
        "Weather image not found"
    )