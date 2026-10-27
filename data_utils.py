"""Utilities for collecting and preparing weather data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from scipy.stats import zscore


CITIES = {
    "Marrakech": {"lat": 31.63, "lon": -8.00},
    "Casablanca": {"lat": 33.59, "lon": -7.62},
    "Rabat": {"lat": 34.01, "lon": -6.83},
    "Fes": {"lat": 34.04, "lon": -5.00},
    "Agadir": {"lat": 30.42, "lon": -9.60},
    "Tangier": {"lat": 35.77, "lon": -5.80},
    "Oujda": {"lat": 34.68, "lon": -1.91},
    "Meknes": {"lat": 33.89, "lon": -5.56},
    "Laayoune": {"lat": 27.15, "lon": -13.20},
}

FEATURES = [
    "temperature",
    "humidity",
    "wind_speed",
    "surface_pressure",
    "cloud_cover",
    "hour",
    "month",
]


def fetch_weather_data() -> pd.DataFrame:
    """Fetch hourly weather data for the configured cities."""
    data_list = []

    for city, coords in CITIES.items():
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={coords['lat']}&longitude={coords['lon']}"
            "&hourly=temperature_2m,relativehumidity_2m,windspeed_10m,"
            "surface_pressure,cloudcover,weathercode&past_days=30"
        )

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            hourly = response.json()["hourly"]
        except (requests.RequestException, ValueError, KeyError) as error:
            print(f"Could not fetch data for {city}: {error}")
            continue

        for index, timestamp in enumerate(hourly["time"]):
            data_list.append(
                {
                    "city": city,
                    "datetime": timestamp,
                    "temperature": hourly["temperature_2m"][index],
                    "humidity": hourly["relativehumidity_2m"][index],
                    "wind_speed": hourly["windspeed_10m"][index],
                    "surface_pressure": hourly["surface_pressure"][index],
                    "cloud_cover": hourly["cloudcover"][index],
                    "weathercode": hourly["weathercode"][index],
                }
            )

    if not data_list:
        raise RuntimeError("No weather data was collected from the Open-Meteo API.")

    return pd.DataFrame(data_list)


def clean_weather_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values and remove invalid weather observations."""
    cleaned = df.copy()
    cleaned = cleaned.bfill().ffill().drop_duplicates()
    cleaned["datetime"] = pd.to_datetime(cleaned["datetime"])

    cleaned = cleaned[
        (cleaned["humidity"] >= 0)
        & (cleaned["humidity"] <= 100)
        & (cleaned["temperature"] > -30)
        & (cleaned["temperature"] < 55)
        & (cleaned["wind_speed"] >= 0)
        & (cleaned["cloud_cover"] >= 0)
        & (cleaned["cloud_cover"] <= 100)
        & (cleaned["surface_pressure"] > 800)
        & (cleaned["surface_pressure"] < 1100)
    ]

    numeric_columns = [
        "temperature",
        "humidity",
        "wind_speed",
        "surface_pressure",
        "cloud_cover",
    ]
    z_scores = np.abs(zscore(cleaned[numeric_columns]))
    return cleaned[(z_scores < 3).all(axis=1)]


def classify_weather(code: int) -> int:
    """Map an Open-Meteo weather code to one of three classes."""
    if code <= 2:
        return 0
    if code <= 49:
        return 1
    return 2


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Create the target and model features from cleaned weather data."""
    engineered = df.copy()
    engineered["target"] = engineered["weathercode"].apply(classify_weather)
    engineered["hour"] = engineered["datetime"].dt.hour
    engineered["month"] = engineered["datetime"].dt.month
    return engineered, engineered[FEATURES], engineered["target"]


def save_eda_plots(
    df: pd.DataFrame, features: list[str], plots_dir: Path
) -> None:
    """Save the exploratory data analysis plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    sns.histplot(df["temperature"], kde=True)
    plt.title("Temperature Distribution")
    plt.savefig(plots_dir / "temperature_distribution.png", bbox_inches="tight")
    plt.close()

    sns.heatmap(df[features].corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap with New Features")
    plt.savefig(plots_dir / "correlation_heatmap.png", bbox_inches="tight")
    plt.close()
