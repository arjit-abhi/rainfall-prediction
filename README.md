🌧️ Rain Prediction & Forecasting System

A machine learning pipeline that predicts rainfall based on weather data and generates a 30-day forecast using trained models.

🚀 Overview

This project builds an end-to-end workflow for:

Data preprocessing and cleaning

Feature engineering

Training multiple ML models

Evaluating performance

Selecting the best model

Generating future rainfall forecasts

The system compares multiple models and automatically selects the best-performing one based on evaluation metrics.

📂 Project Structure
.
├── main.py
├── requirements.txt
├── data/
│   └── dataPrediction.xlsx
├── src/
│   ├── preprocess.py
│   ├── train_models.py
│   └── forecast.py
├── models/
│   ├── best_model.pkl
│   └── scaler.pkl
⚙️ How It Works
1. Data Loading & Cleaning

Handled in preprocess.py

Reads Excel dataset

Fixes headers and column names

Converts data types

Combines date & time into datetime

Removes invalid/missing rows

👉 See implementation

2. Feature Engineering

Creates meaningful features:

hour → extracted from datetime

is_day → day/night indicator

location_code → encoded categorical feature

Features used:

temperature, humidity, hour, is_day, location_code
3. Model Training & Evaluation

Handled in train_models.py

Models used:

Logistic Regression

Random Forest

XGBoost

Evaluation metrics:

Accuracy

Precision

Recall

F1 Score

ROC-AUC

✔ Automatically selects the best model based on ROC-AUC

✔ Saves:

Best model (best_model.pkl)

Scaler (scaler.pkl)

👉 See implementation

4. Forecast Generation

Handled in forecast.py

Generates future samples from dataset

Predicts rain probability

Outputs:

Day

Location

Rain Probability

Predicted Rain (0/1)

👉 See implementation

5. Main Pipeline

The entire workflow is orchestrated in main.py:

python main.py

Steps executed:

Load data

Feature engineering

Train models

Compare performance

Generate 30-day forecast

👉 Entry point

📦 Installation
1. Clone the repository
git clone https://github.com/arjit-abhi/rainfall-prediction.git
cd rain-prediction
2. Install dependencies
pip install -r requirements.txt

👉 Dependencies list

📊 Example Output
Model Comparison
Model                Accuracy   F1   ROC-AUC
-------------------------------------------
XGBoost              0.91       0.88  0.95
Random Forest        0.89       0.85  0.93
Logistic Regression  0.82       0.80  0.87
Forecast Preview
Day  Location   Rain_Probability   Predicted_Rain
1    Delhi      0.72               1
2    Mumbai     0.34               0
...
🧠 Key Highlights

End-to-end ML pipeline

Clean modular structure

Multiple model comparison

Automatic best model selection

Forecasting capability

Model persistence (joblib)

🔮 Future Improvements

Add time-series models (LSTM, ARIMA)

Use real-time weather APIs

Improve forecasting logic (instead of random sampling)

Build a web dashboard (Streamlit / Next.js)

Deploy as an API

👨‍💻 Author

Abhikalp Arjit Singh
Computer Science Student | Data Science | ML | Gen-AI
