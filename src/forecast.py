import numpy as np
import pandas as pd


def generate_forecast(df, feature_cols, model, scaler, days=30):
    future_rows = df.sample(n=days, replace=True, random_state=99).reset_index(drop=True)

    X_future = future_rows[feature_cols]

    try:
        X_future_scaled = scaler.transform(X_future)
        probs = model.predict_proba(X_future_scaled)[:, 1]
    except:
        probs = model.predict_proba(X_future)[:, 1]

    preds = (probs > 0.5).astype(int)

    forecast_table = pd.DataFrame({
        "Day": np.arange(1, days + 1),
        "Location": future_rows["location"],
        "Rain_Probability": probs,
        "Predicted_Rain": preds
    })

    return forecast_table