import pandas as pd


def load_and_clean_data(filepath):
    raw = pd.read_excel(filepath, sheet_name="Collated Dataset", header=None)

    # Fix headers
    raw.columns = raw.iloc[1]
    df = raw.drop(index=[0, 1, 2]).reset_index(drop=True)
    df.columns = df.columns.astype(str).str.strip()

    # Rename
    df = df.rename(columns={
        "Location": "location",
        "Date": "date",
        "Time": "time",
        "Temperature": "temperature",
        "Humidity": "humidity",
        "Rain": "rain"
    })

    # Type cleaning
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["time"] = df["time"].astype(str).str.strip()

    df["datetime"] = pd.to_datetime(
        df["date"].dt.strftime("%Y-%m-%d") + " " + df["time"],
        errors="coerce"
    )

    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce")
    df["rain"] = pd.to_numeric(df["rain"], errors="coerce")

    df.dropna(subset=["datetime", "temperature", "humidity", "rain", "location"], inplace=True)

    return df


def feature_engineering(df):
    df["hour"] = df["datetime"].dt.hour
    df["is_day"] = df["hour"].apply(lambda x: 1 if 6 <= x < 18 else 0)
    df["location_code"] = df["location"].astype("category").cat.codes

    feature_cols = ["temperature", "humidity", "hour", "is_day", "location_code"]

    X = df[feature_cols]
    y = df["rain"].astype(int)

    return X, y, df, feature_cols