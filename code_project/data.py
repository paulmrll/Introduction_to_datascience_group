"""Loads, cleans, and featurizes station weather data for icing-risk modeling."""


import pandas as pd

def load_and_clean_data():
    rain_raw_df = pd.read_csv("data/data_rain.csv", sep=";", decimal=",")
    temperature_raw_df = pd.read_csv("data/data_temperature.csv", sep=";", decimal=",")

    merge_keys = [
        "jaam_nimi - Station name, local (est)",
        "aasta - Year of measurement, UTC time",
        "kuu - Month of measurement, UTC time",
        "paev - Day of measurement, UTC time",
    ]

    merged_weather_df = pd.merge(temperature_raw_df, rain_raw_df, on=merge_keys, how="inner")

    renamed_weather_df = merged_weather_df.rename(columns={
        "jaam_nimi - Station name, local (est)": "station",
        "aasta - Year of measurement, UTC time": "year",
        "kuu - Month of measurement, UTC time": "month",
        "paev - Day of measurement, UTC time": "day",
        "vaartus - The measured value_x": "temperature",
        "vaartus - The measured value_y": "precipitation",
    })

    clean_weather_df = renamed_weather_df[
        ["station", "year", "month", "day", "temperature", "precipitation"]
    ].copy()

    clean_weather_df = clean_weather_df.drop_duplicates(subset=["station", "year", "month", "day"])
    clean_weather_df = clean_weather_df.dropna(subset=["temperature", "precipitation"])

    clean_weather_df["date"] = pd.to_datetime(clean_weather_df[["year", "month", "day"]])
    clean_weather_df = clean_weather_df.sort_values(["station", "date"]).reset_index(drop=True)

    clean_weather_df["freezing_risk"] = (
        (clean_weather_df["temperature"] <= 0) & (clean_weather_df["precipitation"] > 0)
    ).astype(int)

    print("Clean dataset shape:", clean_weather_df.shape)
    print("Columns:", list(clean_weather_df.columns))
    print(clean_weather_df.head())

    return clean_weather_df


def create_features(clean_weather_df):
    featured_weather_df = clean_weather_df.sort_values(["station", "date"]).copy()
    station_groups = featured_weather_df.groupby("station")

    for lag_days in (1, 2, 3):
        featured_weather_df[f"temperature_days_-{lag_days}"] = station_groups["temperature"].shift(lag_days)
        featured_weather_df[f"precip_days_-{lag_days}"] = station_groups["precipitation"].shift(lag_days)

    featured_weather_df["temp_mean7"] = station_groups["temperature"].shift(1).rolling(7).mean()
    featured_weather_df["precip_sum7"] = station_groups["precipitation"].shift(1).rolling(7).sum()
    featured_weather_df["temp_change"] = (
        featured_weather_df["temperature_days_-1"] - featured_weather_df["temperature_days_-2"]
    )

    featured_weather_df = pd.get_dummies(featured_weather_df, columns=["station"], prefix="st", dtype=int)
    return featured_weather_df


def get_feature_columns(featured_weather_df):
    station_dummy_cols = []
    for col in featured_weather_df.columns:
        if (col.startswith("st_")):
            station_dummy_cols.append(col)

    feature_cols = [
        "temperature_days_-1", "precip_days_-1",
        "temperature_days_-2", "precip_days_-2",
        "temperature_days_-3", "precip_days_-3",
        "temp_mean7", "precip_sum7", "temp_change",
    ] + station_dummy_cols
    return feature_cols, station_dummy_cols