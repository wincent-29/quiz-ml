from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model = joblib.load("digits_knn.joblib")

class DigitsInput(BaseModel):
    # harus tepat 64 angka, kalau tidak otomatis ditolak (422)
    # isinya gambar angka 8x8 yang diratakan, tiap pixel 0-16
    features: list[float] = Field(min_length=64, max_length=64, examples=[[0, 0, 5, 13, 9, 1, 0, 0, 0, 0, 13, 15, 10, 15, 5, 0, 0, 3, 15, 2, 0, 11, 8, 0, 0, 4, 12, 0, 0, 8, 8, 0, 0, 5, 8, 0, 0, 9, 8, 0, 0, 4, 11, 0, 1, 12, 7, 0, 0, 2, 14, 5, 10, 12, 0, 0, 0, 0, 6, 13, 10, 0, 0, 0]])

@app.get("/")
def home():
    return {"message": "Digits KNN API is running"}

@app.post("/predict")
def predict(data: DigitsInput):
    prediction = int(model.predict([data.features])[0])
    names = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
    return {"prediction": prediction, "class_name": names[prediction]}
