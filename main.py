from src.preprocess import load_and_clean_data, feature_engineering
from src.train_models import train_and_evaluate
from src.forecast import generate_forecast

DATA_PATH = "data/dataPrediction.xlsx"


def main():
    print("Loading data...")
    df = load_and_clean_data(DATA_PATH)

    print("Engineering features...")
    X, y, df, feature_cols = feature_engineering(df)

    print("Training models...")
    results_df, best_name, best_model, scaler = train_and_evaluate(X, y)

    print("\nMODEL COMPARISON:")
    print(results_df.round(4))

    print(f"\nBest Model: {best_name}")

    print("\nGenerating 30-day forecast...")
    forecast = generate_forecast(df, feature_cols, best_model, scaler)

    print("\nForecast preview:")
    print(forecast.head())


if __name__ == "__main__":
    main()