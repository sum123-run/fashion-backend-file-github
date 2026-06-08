import gdown
import os
from flask import Flask
from tensorflow.keras.models import load_model
app = Flask(__name__)
MODEL_PATH = "final_fabric_model_v2.keras"

if not os.path.exists(MODEL_PATH):
    print("Downloading model from Google Drive...")

    url = "https://drive.google.com/uc?id=1PgHQOnqVtESMeiqo5VR7N0Foe7eDJWc0"
    gdown.download(url, MODEL_PATH, quiet=False)

# STEP 2: LOAD MODEL
# =========================
model = load_model("final_fabric_model_v2.keras")
print("Model loaded successfully")

# =========================
# STEP 3: API ROUTES
# =========================
@app.route("/")
def home():
    return "API is running"

@app.route("/predict", methods=["POST"])
def predict():
    return jsonify({"message": "working"})

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import json


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = "final_fabric_model_v2.keras"
model = tf.keras.models.load_model(MODEL_PATH)
print("MODEL OUTPUT SHAPE:", model.output_shape)
# Image size (MATCH TRAINING)
IMG_SIZE = (224, 224)

# =========================
# IMPORTANT FIX (CLASS ORDER)
# =========================
#  MUST save class_names from training 
with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)
    print("CLASS COUNT:", len(CLASS_NAMES))
print("CLASS NAMES:", CLASS_NAMES)

# MobileNetV2 preprocessing (IMPORTANT)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Resize
        image = image.resize(IMG_SIZE)

        # Convert to array
        img_array = np.array(image)

        # IMPORTANT: MobileNetV2 preprocessing
        img_array = preprocess_input(img_array)

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        prediction = model.predict(img_array)

        predicted_class = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        # SAFE CHECK
        if predicted_class >= len(CLASS_NAMES):
            return {
                "success": False,
                "error": f"Invalid class index {predicted_class}",
                "prediction": None,
                "confidence": None
            }

        label = CLASS_NAMES[predicted_class]

        return {
            "success": True,
            "prediction": label,
            "confidence": confidence
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "prediction": None,
            "confidence": None
        }