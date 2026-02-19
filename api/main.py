from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
import os

# ── Load model and scaler once at startup ──────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE, "..", "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE, "..", "models", "scaler.pkl")

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ── FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer will churn",
    version="1.0.0"
)

# ── Input schema — matches all 29 features exactly ────────────────────────
class CustomerData(BaseModel):
    SeniorCitizen: int                              # 0 or 1
    tenure: float                                   # months
    MonthlyCharges: float                           # dollars
    gender_Male: int                                # 0 or 1
    Partner_Yes: int                                # 0 or 1
    Dependents_Yes: int                             # 0 or 1
    PhoneService_Yes: int                           # 0 or 1
    MultipleLines_No_phone_service: int             # 0 or 1
    MultipleLines_Yes: int                          # 0 or 1
    InternetService_Fiber_optic: int                # 0 or 1
    InternetService_No: int                         # 0 or 1
    OnlineSecurity_No_internet_service: int         # 0 or 1
    OnlineSecurity_Yes: int                         # 0 or 1
    OnlineBackup_No_internet_service: int           # 0 or 1
    OnlineBackup_Yes: int                           # 0 or 1
    DeviceProtection_No_internet_service: int       # 0 or 1
    DeviceProtection_Yes: int                       # 0 or 1
    TechSupport_No_internet_service: int            # 0 or 1
    TechSupport_Yes: int                            # 0 or 1
    StreamingTV_No_internet_service: int            # 0 or 1
    StreamingTV_Yes: int                            # 0 or 1
    StreamingMovies_No_internet_service: int        # 0 or 1
    StreamingMovies_Yes: int                        # 0 or 1
    Contract_One_year: int                          # 0 or 1
    Contract_Two_year: int                          # 0 or 1
    PaperlessBilling_Yes: int                       # 0 or 1
    PaymentMethod_Credit_card_automatic: int        # 0 or 1
    PaymentMethod_Electronic_check: int             # 0 or 1
    PaymentMethod_Mailed_check: int                 # 0 or 1

# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API is running ✅",
        "docs": "Go to /docs to test the API"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "XGBoost",
        "version": "1.0.0"
    }

@app.post("/predict")
def predict(customer: CustomerData):

    # Put features in exact same order as training
    features = np.array([[
        customer.SeniorCitizen,
        customer.tenure,
        customer.MonthlyCharges,
        customer.gender_Male,
        customer.Partner_Yes,
        customer.Dependents_Yes,
        customer.PhoneService_Yes,
        customer.MultipleLines_No_phone_service,
        customer.MultipleLines_Yes,
        customer.InternetService_Fiber_optic,
        customer.InternetService_No,
        customer.OnlineSecurity_No_internet_service,
        customer.OnlineSecurity_Yes,
        customer.OnlineBackup_No_internet_service,
        customer.OnlineBackup_Yes,
        customer.DeviceProtection_No_internet_service,
        customer.DeviceProtection_Yes,
        customer.TechSupport_No_internet_service,
        customer.TechSupport_Yes,
        customer.StreamingTV_No_internet_service,
        customer.StreamingTV_Yes,
        customer.StreamingMovies_No_internet_service,
        customer.StreamingMovies_Yes,
        customer.Contract_One_year,
        customer.Contract_Two_year,
        customer.PaperlessBilling_Yes,
        customer.PaymentMethod_Credit_card_automatic,
        customer.PaymentMethod_Electronic_check,
        customer.PaymentMethod_Mailed_check,
    ]])

    # Scale exactly like we did in preprocessing
    features_scaled = scaler.transform(features)

    # Predict
    prediction     = model.predict(features_scaled)[0]
    probability    = model.predict_proba(features_scaled)[0][1]

    return {
        "prediction": "Will Churn" if prediction == 1 else "Will Stay",
        "churn_probability": round(float(probability) * 100, 2),
        "risk_level": (
            "High Risk"   if probability >= 0.7 else
            "Medium Risk" if probability >= 0.4 else
            "Low Risk"
        ),
        "recommendation": (
            "Urgent: Call customer immediately and offer retention deal"
            if probability >= 0.7 else
            "Monitor: Check in with customer next month"
            if probability >= 0.4 else
            "Safe: No action needed"
        )
    }