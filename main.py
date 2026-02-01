from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io

# ============================
# INITIALIZATION
# ============================
app = FastAPI(
    title="Potato Leaf Disease Detection API",
    description="CNN MobileNetV2 (.keras) with FastAPI",
    version="1.0"
)

# Allow React Native access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# LOAD MODEL & CLASSES
# ============================
MODEL_PATH = "final_model.keras"
CLASS_PATH = "class_names.json"
IMG_SIZE = (224, 224)   # 👈 konsisten sebagai tuple

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# ============================
# IMAGE PREPROCESSING
# ============================
def preprocess_image(image_bytes):
    """
    Preprocessing DISESUAIKAN dengan pipeline training.
    Tidak ada normalisasi / preprocess_input di sini
    karena sudah terintegrasi di dalam model.
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)

    # Convert ke numpy float32 (tanpa /255)
    img_array = np.asarray(img, dtype=np.float32)

    # Tambahkan batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# ============================
# ROOT ENDPOINT
# ============================
@app.get("/")
def root():
    return {"message": "Potato Leaf Disease Detection API is running"}

# ============================
# PREDICTION ENDPOINT
# ============================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = preprocess_image(image_bytes)

    preds = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(preds))

    return {
        "predicted_class": class_names[idx],
        "confidence": float(preds[idx]),
        "all_probabilities": {
            class_names[i]: float(preds[i])
            for i in range(len(class_names))
        }
    }
