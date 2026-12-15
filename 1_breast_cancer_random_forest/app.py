from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model = joblib.load("breast_cancer_rf.joblib")

class CancerInput(BaseModel):
    # harus tepat 30 angka, kalau tidak otomatis ditolak (422)
    features: list[float] = Field(min_length=30, max_length=30, examples=[[17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]])

@app.get("/")
def home():
    return {"message": "Breast Cancer Random Forest API is running"}

@app.post("/predict")
def predict(data: CancerInput):
    prediction = int(model.predict([data.features])[0])
    names = ["malignant", "benign"]
    return {"prediction": prediction, "class_name": names[prediction]}
