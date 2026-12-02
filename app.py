"""
Aerial Object Classification - Bird vs Drone
Streamlit app that loads the best trained model and classifies an uploaded aerial image.

Run with:  streamlit run app.py
"""

import os
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# ---------------- Settings ----------------
#MODEL_PATH = "best_model.keras"      # trained model file (same folder as app.py)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.keras")
IMG_SIZE = (224, 224)                # must match the size used in training
CLASS_NAMES = ["Bird", "Drone"]      # bird = 0, drone = 1 (alphabetical, as in training)

st.set_page_config(page_title="Bird vs Drone Classifier", page_icon="🦅", layout="centered")


# ---------------- Load model (only once) ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(img: Image.Image) -> np.ndarray:
    """Resize to 224x224, scale pixels to [0, 1], add batch dimension."""
    img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    x = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(x, axis=0)          # shape: (1, 224, 224, 3)


# ---------------- Sidebar ----------------
st.sidebar.title("About")
st.sidebar.write(
    "This app uses a deep learning model trained on aerial images "
    "to classify objects as **Bird** or **Drone**."
)
st.sidebar.write("**Use cases:** airspace security, airport bird-strike prevention, wildlife monitoring.")
threshold = st.sidebar.slider("Decision threshold (Drone)", 0.1, 0.9, 0.5, 0.05)

# ---------------- Main page ----------------
st.title("🦅 Aerial Object Classifier")
st.write("Upload an aerial image and the model will predict whether it shows a **Bird** or a **Drone**.")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file '{MODEL_PATH}' not found. Put it in the same folder as app.py.")
    st.stop()

model = load_model()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image")

    with st.spinner("Classifying..."):
        prob_drone = float(model.predict(preprocess(image), verbose=0)[0][0])
    prob_bird = 1.0 - prob_drone

    if prob_drone >= threshold:
        label, confidence, icon = "Drone", prob_drone, "🚁"
    else:
        label, confidence, icon = "Bird", prob_bird, "🐦"

    st.subheader(f"Prediction: {icon} {label}")
    st.metric("Confidence", f"{confidence * 100:.2f}%")

    st.write("**Class probabilities**")
    st.write(f"🐦 Bird: {prob_bird * 100:.2f}%")
    st.progress(prob_bird)
    st.write(f"🚁 Drone: {prob_drone * 100:.2f}%")
    st.progress(prob_drone)

    if label == "Drone":
        st.warning("⚠️ Drone detected. Possible airspace intrusion.")
    else:
        st.success("✅ Bird detected. No drone threat.")
else:
    st.info("👆 Upload a JPG or PNG image to get started.")
