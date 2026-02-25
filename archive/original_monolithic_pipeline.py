# =====================================
# IMPORT LIBRARIES
# =====================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# =====================================
# LOAD AND FIX EXCEL FORMAT
# =====================================
raw = pd.read_excel("dataPrediction.xlsx", sheet_name="Collated Dataset", header=None)

# Row 1 contains headers: Location, Date, Time, Temperature, Humidity, Rain
raw.columns = raw.iloc[1]

# Drop title row (0), header row (1), legend row (2)
df = raw.drop(index=[0, 1, 2]).reset_index(drop=True)

# Clean column names
df.columns = df.columns.astype(str).str.strip()

print("Fixed columns:", df.columns)
print(df.head())

# =====================================
# RENAME COLUMNS
# =====================================
df = df.rename(columns={
    "Location": "location",
    "Date": "date",
    "Time": "time",
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Rain": "rain"
})

# =====================================
# DATA TYPE CLEANING
# =====================================
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Time is like "10:04:00"
df["time"] = df["time"].astype(str).str.strip()

# Create datetime safely (vectorized)
df["datetime"] = pd.to_datetime(
    df["date"].dt.strftime("%Y-%m-%d") + " " + df["time"],
    errors="coerce"
)

# Convert numeric columns
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce")
df["rain"] = pd.to_numeric(df["rain"], errors="coerce")

# Drop missing essential values
df.dropna(subset=["datetime", "temperature", "humidity", "rain", "location"], inplace=True)

# =====================================
# FEATURE ENGINEERING: TIME + LOCATION
# =====================================
df["hour"] = df["datetime"].dt.hour

# Day/Night feature
df["is_day"] = df["hour"].apply(lambda x: 1 if 6 <= x < 18 else 0)

# Encode location
df["location_code"] = df["location"].astype("category").cat.codes

# =====================================
# FEATURES & TARGET
# =====================================
feature_cols = ["temperature", "humidity", "hour", "is_day", "location_code"]
X = df[feature_cols]
y = df["rain"].astype(int)

# =====================================
# TRAIN TEST SPLIT
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# SCALING
# =====================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================
# MODELS
# =====================================
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
}

# =====================================
# MODEL COMPARISON
# =====================================
results = []
THRESHOLD = 0.5

for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob > THRESHOLD).astype(int)

    roc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)


    results.append({
    "Model": name,
    "Accuracy": acc,
    "Precision": prec,
    "Recall": rec,
    "F1-Score": f1,
    "ROC-AUC": roc
})


results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)

print("\nMODEL COMPARISON:\n")
results_df = results_df.round(4)
print(results_df)

# =====================================
# SELECT BEST MODEL
# =====================================
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nSelected Best Model:", best_model_name)

# =====================================
# VISUALIZATION 1: MODEL COMPARISON
# =====================================
plt.figure()
plt.bar(results_df["Model"], results_df["ROC-AUC"])
plt.xlabel("Model")
plt.ylabel("ROC-AUC Score")
plt.title("Model Comparison (ROC-AUC)")
plt.show()

# =====================================
# NEXT 30 DAYS FORECAST - SPECIFIC DAYS
# =====================================
NUM_DAYS = 30


# Simulate future days (sample historical conditions)
future_rows = df.sample(n=NUM_DAYS, replace=True, random_state=99).reset_index(drop=True)

# Feature matrix for simulated days
X_future = future_rows[feature_cols]
X_future_scaled = scaler.transform(X_future)

# Predict probability per day
future_prob = best_model.predict_proba(X_future_scaled)[:, 1]
future_pred = (future_prob > THRESHOLD).astype(int)

# Create forecast table
forecast_table = pd.DataFrame({
    "Day": np.arange(1, NUM_DAYS + 1),
    "Location": future_rows["location"].values,
    "DateTimeSampledFromData": future_rows["datetime"].values,
    "Temperature": future_rows["temperature"].values,
    "Humidity": future_rows["humidity"].values,
    "Hour": future_rows["hour"].values,
    "Rain_Probability": future_prob,
    "Predicted_Rain": future_pred
})

print("\n--- NEXT 30 DAYS FORECAST TABLE (first 15 rows) ---")
print(forecast_table[["Day", "Location", "Hour", "Rain_Probability", "Predicted_Rain"]].head(15))

# Show rainy days list
rainy_days = forecast_table[forecast_table["Predicted_Rain"] == 1]

print("\nDays predicted to have rain:")
if len(rainy_days) == 0:
    print("No rainy days predicted in the next 30 days.")
else:
    print(list(rainy_days["Day"]))

print("\nTotal predicted rainy days in next 30 days:", len(rainy_days))

# =====================================
# VISUALIZATION 2: DAILY PROBABILITY TREND
# =====================================
plt.figure()
plt.plot(forecast_table["Day"], forecast_table["Rain_Probability"], marker="o")
plt.axhline(THRESHOLD, linestyle="--", label=f"Threshold = {THRESHOLD}")
plt.xlabel("Day")
plt.ylabel("Rain Probability")
plt.title(f"Rain Probability Forecast (Next {NUM_DAYS} Days) - {best_model_name}")
plt.legend()
plt.show()

# =====================================
#  PRINT ONLY RAINY DAY DETAILS
# =====================================
print("\n--- RAINY DAYS DETAILS ---")
if len(rainy_days) == 0:
    print("No rainy days predicted.")
else:
    print(rainy_days[["Day", "Location", "Hour", "Temperature", "Humidity", "Rain_Probability"]])