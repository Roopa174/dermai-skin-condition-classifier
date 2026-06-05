import os
import csv
from datetime import datetime
from io import BytesIO

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="DermAI Skin Classifier",
    page_icon="🧬",
    layout="wide"
)


# =========================
# Constants
# =========================

MODEL_PATH = "derm_ai_model.keras"
CLASS_NAMES_PATH = "class_names.txt"
HISTORY_FILE = "prediction_history.csv"
IMG_SIZE = 224

USERNAME = "admin"
PASSWORD = "12345"


# =========================
# Custom CSS
# =========================

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #4a148c, #7b1fa2);
        padding: 35px;
        border-radius: 22px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.18);
    }

    .hero-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .hero-subtitle {
        font-size: 18px;
    }

    .metric-box {
        background-color: white;
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0px 3px 10px rgba(0,0,0,0.10);
        margin-bottom: 10px;
    }

    .metric-title {
        font-size: 15px;
        color: #555;
    }

    .metric-value {
        font-size: 26px;
        color: #4a148c;
        font-weight: 800;
    }

    .card {
        background-color: white;
        padding: 22px;
        border-radius: 18px;
        box-shadow: 0px 3px 12px rgba(0,0,0,0.08);
        border-left: 6px solid #7b1fa2;
        margin-bottom: 18px;
    }

    .result-card {
        background-color: #ffffff;
        padding: 25px;
        border-radius: 20px;
        box-shadow: 0px 3px 15px rgba(0,0,0,0.12);
        border-top: 6px solid #7b1fa2;
        margin-top: 15px;
    }

    .warning-card {
        background-color: #fff3e0;
        padding: 18px;
        border-radius: 15px;
        border-left: 6px solid #ef6c00;
        margin-top: 15px;
    }

    .danger-card {
        background-color: #ffebee;
        padding: 18px;
        border-radius: 15px;
        border-left: 6px solid #c62828;
        margin-top: 15px;
    }

    .footer {
        text-align: center;
        padding: 20px;
        color: #555;
        font-size: 14px;
        margin-top: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# Login
# =========================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🧬 DermAI</div>
            <div class="hero-subtitle">Login to access the skin condition classification system</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns([1, 1.2, 1])

    with c2:
        st.subheader("Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
            if username == USERNAME and password == PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password")

        st.info("Demo Login: admin / 12345")

    st.stop()


# =========================
# Load Model
# =========================

@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Please run train_model.py first.")
        st.stop()

    return tf.keras.models.load_model(MODEL_PATH)


model = load_trained_model()

if not os.path.exists(CLASS_NAMES_PATH):
    st.error("class_names.txt not found. Please run train_model.py first.")
    st.stop()

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = [line.strip() for line in file.readlines()]


# =========================
# Helper Functions
# =========================

def clean_class_name(class_name):
    return class_name.replace("_", " ").title()


def get_guidance(condition_name):
    condition = condition_name.lower()

    guidance = {
        "status": "Possible skin condition detected by AI model.",
        "description": "The system has classified the uploaded image into one of the trained skin condition categories.",
        "next_step": "This result is only for educational purposes. Please consult a qualified dermatologist for medical advice."
    }

    if "melanoma" in condition:
        guidance["status"] = "Possible Melanoma-related Pattern"
        guidance["description"] = "Melanoma can be serious and requires professional medical evaluation."
        guidance["next_step"] = "Please consult a dermatologist immediately for proper diagnosis."

    elif "acne" in condition:
        guidance["status"] = "Possible Acne-related Pattern"
        guidance["description"] = "Acne is a common skin condition involving pimples or clogged pores."
        guidance["next_step"] = "Consult a dermatologist if acne is severe, painful, or persistent."

    elif "eczema" in condition:
        guidance["status"] = "Possible Eczema-related Pattern"
        guidance["description"] = "Eczema may involve dry, itchy, or inflamed skin."
        guidance["next_step"] = "Avoid irritants and consult a dermatologist for proper treatment."

    elif "psoriasis" in condition:
        guidance["status"] = "Possible Psoriasis-related Pattern"
        guidance["description"] = "Psoriasis may cause scaly or inflamed skin patches."
        guidance["next_step"] = "Consult a dermatologist for long-term care and treatment options."

    elif "healthy" in condition or "normal" in condition:
        guidance["status"] = "No obvious disease pattern detected"
        guidance["description"] = "The uploaded image appears close to the healthy/normal category based on training data."
        guidance["next_step"] = "Continue normal skin care. Consult a doctor if there are symptoms or changes."

    return guidance


def predict_image(image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(image)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array)

    predicted_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    predicted_class = class_names[predicted_index]

    top_indices = predictions[0].argsort()[-3:][::-1]
    top_predictions = [
        (class_names[i], predictions[0][i] * 100)
        for i in top_indices
    ]

    return predicted_class, confidence, top_predictions


def save_prediction_history(predicted_class, confidence):
    file_exists = os.path.exists(HISTORY_FILE)

    with open(HISTORY_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Date Time", "Predicted Class", "Confidence"])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            clean_class_name(predicted_class),
            f"{confidence:.2f}%"
        ])


def create_pdf_report(predicted_class, confidence, guidance):
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4
    y = height - 50

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, y, "DermAI Skin Classification Report")

    y -= 30
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    y -= 40
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Prediction Result")

    y -= 25
    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, y, f"Predicted Class: {clean_class_name(predicted_class)}")
    y -= 18
    pdf.drawString(50, y, f"Confidence Score: {confidence:.2f}%")

    y -= 35
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(50, y, "Guidance")

    y -= 25
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, f"Status: {guidance['status'][:90]}")

    y -= 18
    pdf.drawString(50, y, f"Description: {guidance['description'][:90]}")

    y -= 18
    pdf.drawString(50, y, f"Next Step: {guidance['next_step'][:90]}")

    y -= 40
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(50, y, "Disclaimer")

    y -= 20
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, "This project is for educational and research purposes only.")
    y -= 15
    pdf.drawString(50, y, "It is not a medical diagnosis tool.")
    y -= 15
    pdf.drawString(50, y, "Please consult a qualified dermatologist for medical advice.")

    pdf.save()
    buffer.seek(0)

    return buffer


# =========================
# Sidebar
# =========================

with st.sidebar:
    st.title("🧬 DermAI")
    st.success("Logged in")

    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    st.markdown("---")

    st.subheader("Project Details")
    st.write("**Model:** EfficientNetB0")
    st.write("**Framework:** TensorFlow/Keras")
    st.write("**Frontend:** Streamlit")
    st.write(f"**Classes:** {len(class_names)}")
    st.write("**Input Size:** 224 x 224")

    st.markdown("---")

    st.subheader("Available Classes")
    for cls in class_names:
        st.write("•", clean_class_name(cls))

    st.markdown("---")

    st.warning(
        "Educational project only. Not for medical diagnosis."
    )


# =========================
# Hero
# =========================

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🧬 DermAI — Skin Condition Classifier</div>
        <div class="hero-subtitle">
            EfficientNetB0-based skin image classification system for educational AI research
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# Metrics
# =========================

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(
        """
        <div class="metric-box">
            <div class="metric-title">Model</div>
            <div class="metric-value">EfficientNetB0</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m2:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-title">Classes</div>
            <div class="metric-value">{len(class_names)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m3:
    st.markdown(
        """
        <div class="metric-box">
            <div class="metric-title">Report</div>
            <div class="metric-value">PDF</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown("<br>", unsafe_allow_html=True)


# =========================
# Image Input
# =========================

st.markdown(
    """
    <div class="card">
        <h3>Upload Skin Image</h3>
        <p>
        Upload a clear skin image. The system will classify it into one of the trained classes.
        This is only for educational and AI portfolio demonstration purposes.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

input_method = st.radio(
    "Choose input method",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

image = None

if input_method == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload skin image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

else:
    camera_file = st.camera_input("Capture skin image")

    if camera_file is not None:
        image = Image.open(camera_file)


if image is not None:
    c1, c2 = st.columns([1, 1])

    with c1:
        st.image(image, caption="Selected Image", use_container_width=True)

    with c2:
        st.markdown(
            """
            <div class="card">
                <h3>Image Ready</h3>
                <p>Click the button below to classify the uploaded skin image.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        detect_button = st.button("🔍 Classify Skin Condition", use_container_width=True)

    if detect_button:
        with st.spinner("Analyzing image..."):
            predicted_class, confidence, top_predictions = predict_image(image)
            guidance = get_guidance(predicted_class)

        save_prediction_history(predicted_class, confidence)

        st.markdown("---")

        st.markdown(
            f"""
            <div class="result-card">
                <h2>Prediction Result</h2>
                <h3>{clean_class_name(predicted_class)}</h3>
                <h3>Confidence Score: {confidence:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(int(confidence))

        if confidence >= 80:
            st.success("High confidence prediction.")
        elif confidence >= 60:
            st.warning("Medium confidence prediction. Please verify with medical expert.")
        else:
            st.error("Low confidence prediction. Upload a clearer image and consult a medical expert.")

        st.markdown("## Guidance")

        g1, g2 = st.columns(2)

        with g1:
            st.subheader("Status")
            st.info(guidance["status"])

            st.subheader("Description")
            st.write(guidance["description"])

        with g2:
            st.subheader("Recommended Next Step")
            st.warning(guidance["next_step"])

        st.markdown("## Top 3 Predictions")

        for cls, score in top_predictions:
            st.write(f"**{clean_class_name(cls)}** — {score:.2f}%")
            st.progress(int(score))

        pdf_report = create_pdf_report(predicted_class, confidence, guidance)

        st.download_button(
            label="📄 Download Prediction Report",
            data=pdf_report,
            file_name="dermai_prediction_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.markdown(
            """
            <div class="danger-card">
                <b>Medical Disclaimer:</b> This project is for educational and research purposes only.
                It is not a medical diagnosis tool. Please consult a qualified dermatologist for medical advice.
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================
# History
# =========================

st.markdown("---")
st.markdown("## Prediction History")

if os.path.exists(HISTORY_FILE):
    history_data = []

    with open(HISTORY_FILE, "r") as file:
        reader = csv.reader(file)
        for row in reader:
            history_data.append(row)

    st.dataframe(history_data, use_container_width=True)

    with open(HISTORY_FILE, "r") as file:
        csv_data = file.read()

    st.download_button(
        label="Download Prediction History CSV",
        data=csv_data,
        file_name="dermai_prediction_history.csv",
        mime="text/csv"
    )
else:
    st.info("No prediction history yet.")


# =========================
# Training Performance
# =========================

st.markdown("---")
st.markdown("## Model Training Performance")

p1, p2 = st.columns(2)

with p1:
    if os.path.exists("accuracy_chart.png"):
        st.image("accuracy_chart.png", caption="Training Accuracy", use_container_width=True)
    else:
        st.info("Accuracy chart not found. Run train_model.py first.")

with p2:
    if os.path.exists("loss_chart.png"):
        st.image("loss_chart.png", caption="Training Loss", use_container_width=True)
    else:
        st.info("Loss chart not found. Run train_model.py first.")


# =========================
# About
# =========================

st.markdown("---")
st.markdown("## About This Project")

st.markdown(
    """
    DermAI is a skin condition classification system built using EfficientNetB0 transfer learning.
    The project classifies uploaded skin images into trained categories and displays prediction confidence,
    top predictions, model performance charts, prediction history, and downloadable reports.

    This project demonstrates:

    - Computer Vision
    - Medical image classification
    - EfficientNetB0 transfer learning
    - TensorFlow/Keras model training
    - Streamlit web app development
    - Confidence-based prediction
    - PDF report generation

    **Disclaimer:** This is an educational AI project and not a medical diagnosis system.
    """
)

st.markdown(
    """
    <div class="footer">
        Developed as an AI/ML Portfolio Project | DermAI Skin Condition Classification System
    </div>
    """,
    unsafe_allow_html=True
)