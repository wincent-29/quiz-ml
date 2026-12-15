from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model = joblib.load("wine_logreg.joblib")

class WineInput(BaseModel):
    # harus tepat 13 angka, kalau tidak otomatis ditolak (422)
    features: list[float] = Field(min_length=13, max_length=13, examples=[[14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]])

@app.get("/")
def home():
    return {"message": "Wine Logistic Regression API is running"}

@app.post("/predict")
def predict(data: WineInput):
    prediction = int(model.predict([data.features])[0])
    names = ["class_0", "class_1", "class_2"]
    return {"prediction": prediction, "class_name": names[prediction]}
