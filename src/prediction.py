"""Load the saved Random Forest model and predict a house value.

Usage:
    python src/prediction.py
"""
import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "house_price_model.pkl")

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]


def predict_price(house: dict) -> float:
    """Return the predicted median house value in dollars."""
    missing = [f for f in FEATURES if f not in house]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    model = joblib.load(MODEL_PATH)
    row = pd.DataFrame([house])[FEATURES]
    return float(model.predict(row)[0] * 100_000)


if __name__ == "__main__":
    sample = {
        "MedInc": 5.0, "HouseAge": 20.0, "AveRooms": 6.0, "AveBedrms": 1.0,
        "Population": 1000.0, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0,
    }
    print(f"Predicted House Value: ${predict_price(sample):,.2f}")
