import joblib
import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model", "model.joblib")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Warning: Model not found at {MODEL_PATH}. Did you run model/train.py?")

# Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="A Machine Learning API that predicts whether a customer will churn based on user metrics.",
    version="1.0.0"
)

# Define the Input Schema using Pydantic
class CustomerData(BaseModel):
    age: int = Field(..., example=30, description="Age of the customer")
    tenure: int = Field(..., example=24, description="Months the customer has been with the company")
    monthly_charge: float = Field(..., example=60.0, description="Monthly subscription charge")
    support_tickets: int = Field(..., example=1, description="Number of support tickets opened")

class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    message: str

@app.get("/")
def read_root():
    """Health check endpoint."""
    return {"status": "ok", "message": "Churn Prediction API is running!"}

@app.post("/predict", response_model=PredictionResponse)
def predict_churn(data: CustomerData):
    """
    Predicts customer churn.
    Returns 1 if the customer is likely to churn, 0 otherwise.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Make prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    message = "Customer is likely to leave! 🚨" if prediction == 1 else "Customer is likely to stay. ✅"
    
    return {
        "churn_prediction": int(prediction),
        "churn_probability": float(probability),
        "message": message
    }
