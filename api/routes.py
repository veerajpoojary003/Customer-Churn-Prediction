from fastapi import APIRouter

from api.schemas import CustomerData
from api.prediction_service import PredictionService

router = APIRouter()

service = PredictionService()


@router.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is Running"
    }


@router.post("/predict")
def predict(customer: CustomerData):

    prediction, probability = service.predict(
        customer.model_dump()
    )

    return {

        "Prediction": "Yes" if prediction == 1 else "No",

        "Probability": round(
            float(probability),
            4
        )

    }