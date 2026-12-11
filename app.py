from fastapi import FastAPI
from pydantic import BaseModel
from src.prediction import predict_price

app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using Machine Learning",
    version="1.0"
)


class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running!",
        "status": "success"
    }


@app.post("/predict")
def predict(house: HouseFeatures):
    price = predict_price(house.model_dump())

    return {
        "predicted_price": round(price, 2),
        "currency": "USD"
    }