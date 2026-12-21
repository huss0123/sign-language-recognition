import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

BASE = Path(__file__).parent

st.set_page_config(page_title="Sign Language Recognition", page_icon="🤟")


@st.cache_resource
def load_assets():
    model = keras.models.load_model(BASE / "sign_model.keras")
    info = json.loads((BASE / "label_map.json").read_text())
    letters = {int(i): letter for i, letter in info["index_to_letter"].items()}
    return model, letters, info["img_size"]


def preprocess(img, size, autocontrast):
    """Grayscale -> centered square crop -> resize -> scale to 0-1."""
    img = ImageOps.exif_transpose(img).convert("L")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if autocontrast:
        img = ImageOps.autocontrast(img)
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype="float32") / 255.0
    return arr.reshape(1, size, size, 1)


model, letters, size = load_assets()

st.title("🤟 Sign Language Recognition")
st.write("Recognizes static ASL alphabet letters (J and Z need motion, so they are not included).")

source = st.radio("Image source", ["Sample image", "Upload", "Camera"], horizontal=True)
file = None
if source == "Sample image":
    samples = sorted((BASE / "sample_images").glob("*.png"))
    file = st.selectbox("Choose a sample", samples, format_func=lambda p: p.stem)
elif source == "Upload":
    file = st.file_uploader("Upload a hand photo", type=["png", "jpg", "jpeg"])
else:
    file = st.camera_input("Take a photo of your hand")

if file is not None:
    image = Image.open(file)
    # Samples already look like the training data, so they need no contrast fix.
    autocontrast = source != "Sample image" and st.checkbox("Improve contrast", value=True)
    x = preprocess(image, size, autocontrast)
    probs = model.predict(x, verbose=0)[0]
    top = probs.argsort()[::-1][:3]

    left, right = st.columns(2)
    left.image(image, caption="Your image", width=250)
    right.image(x[0, :, :, 0], caption="What the model sees (28 x 28)", width=250, clamp=True)

    st.success(f"Prediction: **{letters[int(top[0])]}** ({probs[top[0]]:.1%})")
    st.subheader("Top 3")
    for i in top:
        st.progress(float(probs[i]), text=f"{letters[int(i)]}: {probs[i]:.1%}")

st.caption("For best results, use one hand centered on a plain, light background.")
