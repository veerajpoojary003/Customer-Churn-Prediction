from fastapi import FastAPI

from api.routes import router

app = FastAPI(
    title="Customer Churn Prediction API"
)

app.include_router(router)