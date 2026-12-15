from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
import numpy as np
import torch
import torch.nn as nn

# state_dict hanya berisi bobot, jadi bentuk modelnya harus ditulis lagi di sini
class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                # 28 -> 14

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)                 # 14 -> 7
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)               # 10 kelas
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

app = FastAPI()
model = FashionCNN()
model.load_state_dict(torch.load("fashion_cnn.pt", map_location="cpu"))
model.eval()

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

@app.get("/")
def home():
    return {"message": "Fashion-MNIST CNN API is running"}

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    # perlakuan gambar harus sama dengan saat training
    image = Image.open(io.BytesIO(file.file.read())).convert("L").resize((28, 28))
    x = np.array(image).astype("float32") / 255.0
    x = (x - 0.5) / 0.5
    x = torch.tensor(x)[None, None, :, :]      # (1, 1, 28, 28)

    with torch.no_grad():
        prediction = int(model(x).argmax(dim=1)[0])
    return {"prediction": prediction, "class_name": class_names[prediction]}
