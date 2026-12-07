"""Predicts next-day weather risk and probabilities per station from recent observations."""


import pandas as pd
import numpy as np

def predict_next_day(model, latest_data, feature_cols, threshold=0.5):
    df = latest_data.sort_values(["station", "date"]).copy()
    groups = df.groupby("station")

    for lag in (1, 2, 3):
        df[f"temperature_days_-{lag}"] = groups["temperature"].shift(lag)
        df[f"precip_days_-{lag}"] = groups["precipitation"].shift(lag)

    df["temp_mean7"] = groups["temperature"].shift(1).rolling(7).mean()
    df["precip_sum7"] = groups["precipitation"].shift(1).rolling(7).sum()
    df["temp_change"] = df["temperature_days_-1"] - df["temperature_days_-2"]

    df["station_name"] = df["station"]

    df = pd.get_dummies(df, columns=["station"], prefix="st", dtype=int)

    last_rows = df.groupby("station_name", group_keys=False).tail(1)

    for col in feature_cols:
        if col not in last_rows.columns:
            last_rows[col] = 0

    X = last_rows[feature_cols]

    proba = model.predict_proba(X)[:, 1]
    prediction = (proba >= threshold).astype(int)

    results = pd.DataFrame({
        "station": last_rows["station_name"].values,
        "date": last_rows["date"].values,
        "predicted_risk_next_day": prediction,
        "probability": proba
    })

    return results.reset_index(drop=True)