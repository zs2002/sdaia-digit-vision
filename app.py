import json
from pathlib import Path

import streamlit as st
from PIL import Image

from model import MNIST_STD, MNIST_MEAN, load_model, predict_digit, preprocess_image

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="SDAIA Digit Vision", layout="centered")
st.title("SDAIA Digit Vision")
st.write("A small computer-vision application that classifies handwritten digits from 0 to 9.")

model_path = ARTIFACTS / "model.pt"
if not model_path.exists():
    st.error("Model artifact is missing. Run `python train.py` to create it.")
    st.stop()


@st.cache_resource
def get_model():
    return load_model(model_path)


model = get_model()
metrics_path = ARTIFACTS / "metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    st.sidebar.metric("MNIST test accuracy", f"{metrics['accuracy']:.2%}")

uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg", "bmp"])
example_choice = st.selectbox(
    "Or try a bundled MNIST example",
    ["None", "Successful prediction", "Failure case"],
)

image = None
invert = False
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    invert = st.checkbox("Invert colors for a dark digit on white paper", value=True)
elif example_choice != "None":
    filename = "success.png" if example_choice == "Successful prediction" else "failure.png"
    image = Image.open(ARTIFACTS / filename)

if image is None:
    st.info("Upload an image or select a bundled example to run a prediction.")
    st.stop()

inputs = preprocess_image(image, invert=invert)
prediction, probabilities = predict_digit(model, inputs)
processed = inputs.squeeze().numpy() * MNIST_STD + MNIST_MEAN

original_column, processed_column = st.columns(2)
with original_column:
    st.caption("Input")
    st.image(image.convert("L"), width=180)
with processed_column:
    st.caption("Model input: grayscale, centered, 28 × 28")
    st.image(processed, clamp=True, width=180)

st.header(f"Prediction: {prediction}")
st.write(f"Confidence: **{probabilities[prediction]:.2%}**")
st.bar_chart(probabilities)
st.caption("Educational prototype trained on MNIST. Results on photographs depend on image quality and preprocessing.")
st.markdown("[SDAIA Academy on GitHub](https://github.com/SDAIAAcademy)")
