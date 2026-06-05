import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import numpy as np
from PIL import Image

MODEL_PATH = "derm_ai_model.keras"
CLASS_NAMES_PATH = "class_names.txt"
IMG_SIZE = 224

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found. Please run train_model.py first.")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError("class_names.txt not found. Please run train_model.py first.")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = [line.strip() for line in file.readlines()]


def predict_skin_condition(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError("Image file not found.")

    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array)

    predicted_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    predicted_class = class_names[predicted_index]

    return predicted_class, confidence


if __name__ == "__main__":
    image_path = "sample_skin.jpg"

    predicted_class, confidence = predict_skin_condition(image_path)

    print("Predicted Skin Condition:", predicted_class)
    print("Confidence:", round(confidence, 2), "%")