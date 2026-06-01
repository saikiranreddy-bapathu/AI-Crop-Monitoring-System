from pathlib import Path
from urllib.parse import quote
import requests
import streamlit as st
import torch
from PIL import Image
from transformers import MobileNetV2ImageProcessor, MobileNetV2ForImageClassification

st.set_page_config(page_title="Crop Health + Blynk", page_icon="🌿", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "tflite_model"

BLYNK_TOKEN = "IcAdvo7lY2hpoDOuih8ssgN4_WpR1Jxr"
BLYNK_BASE = "https://blynk.cloud"

@st.cache_resource
def load_model():
    processor = MobileNetV2ImageProcessor.from_pretrained(MODEL_PATH)
    model = MobileNetV2ForImageClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return processor, model

def blynk_get(pin):
    url = f"{BLYNK_BASE}/external/api/get?token={BLYNK_TOKEN}&{pin}"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return r.text.strip()

def blynk_update(pin, value):
    value = quote(str(value))
    url = f"{BLYNK_BASE}/external/api/update?token={BLYNK_TOKEN}&{pin}={value}"
    r = requests.get(url, timeout=10)
    r.raise_for_status()

def predict_image(image, processor, model):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        idx = probs.argmax(dim=1).item()
        confidence = probs[0][idx].item() * 100

    predicted_class = model.config.id2label[idx]

    if "healthy" in predicted_class.lower():
        status = "Healthy"
    else:
        status = "Diseased"

    return predicted_class, status, confidence

def combine_recommendation(status, confidence, moisture):
    try:
        moisture = float(moisture)
    except:
        moisture = None

    if confidence < 50:
        return "Uncertain image result. Upload a clearer leaf image."

    if status == "Healthy":
        if moisture is not None and moisture < 30:
            return "Leaf looks healthy, but soil moisture is low. Irrigation recommended."
        return "Leaf looks healthy. Continue regular monitoring."
    else:
        if moisture is not None and moisture < 30:
            return "Disease detected and soil moisture is low. Irrigate and inspect disease treatment."
        return "Disease detected. Inspect nearby leaves and apply suitable treatment."

st.title("🌿 AI-Based Crop Monitoring System")

processor, model = load_model()

st.subheader("Live IoT values from Blynk")

col1, col2 = st.columns(2)

try:
    moisture = blynk_get("v0")
    temperature = blynk_get("v1")
    with col1:
        st.metric("Soil Moisture (%)", moisture)
    with col2:
        st.metric("Soil Temperature (°C)", temperature)
except Exception as e:
    st.warning(f"Could not fetch Blynk data: {e}")
    moisture = None
    temperature = None

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        predicted_class, status, confidence = predict_image(image, processor, model)
        recommendation = combine_recommendation(status, confidence, moisture)

    st.subheader("AI Result")
    st.write(f"**Predicted Disease Class:** {predicted_class}")
    st.write(f"**Final Crop Status:** {status}")
    st.write(f"**Confidence:** {confidence:.2f}%")
    st.progress(min(int(confidence), 100))

    if status == "Healthy":
        st.success(recommendation)
    else:
        st.error(recommendation)

    if st.button("Send AI Result to Blynk"):
        try:
            blynk_update("v10", predicted_class)
            blynk_update("v11", status)
            blynk_update("v12", f"{confidence:.2f}")
            blynk_update("v13", recommendation)
            st.success("AI result sent to Blynk.")
        except Exception as e:
            st.error(f"Blynk update failed: {e}")