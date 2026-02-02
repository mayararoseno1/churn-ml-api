from fastapi import FastAPI
from app.schemas import CustomerData
from app.model import predict_proba

app = FastAPI()

@app.post("/predict")
def predict_churn(data: CustomerData):
    probability = predict_proba(data.dict())
    return {"churn_probability": probability}