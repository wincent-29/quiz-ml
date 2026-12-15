from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib

app = FastAPI()
model = joblib.load("iris_rf.joblib")

class IrisInput(BaseModel):
    # harus tepat 4 angka, kalau tidak otomatis ditolak (422)
    features: list[float] = Field(min_length=4, max_length=4, examples=[[5.1, 3.5, 1.4, 0.2]])

@app.get("/")
def home():
    return {"message": "Iris Random Forest API is running"}

@app.post("/predict")
def predict(data: IrisInput):
    prediction = int(model.predict([data.features])[0])
    names = ["setosa", "versicolor", "virginica"]
    return {"prediction": prediction, "class_name": names[prediction]}
