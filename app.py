"""
Sign Language Recognition - Streamlit app
Epsilon AI Deep Learning final project

Run locally:   streamlit run app.py
Needs (same folder):  sign_cnn.keras, label_map.json, sample_images/  (all produced by the notebook)
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "sign_cnn.keras"
LABEL_PATH = BASE_DIR / "label_map.json"
SAMPLES_DIR = BASE_DIR / "sample_images"

st.set_page_config(page_title="Sign Language Recognition", page_icon="🤟", layout="centered")


# ---------------------------------------------------------------------------
# Loading (cached so the model is loaded once, not on every click)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf  # imported here so the page header appears quickly
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_label_map():
    with open(LABEL_PATH) as f:
        data = json.load(f)
    index_to_letter = {int(k): v for k, v in data["index_to_letter"].items()}
    return index_to_letter, int(data["img_size"])


# ---------------------------------------------------------------------------
# Preprocessing - MUST be identical to the notebook (Section 8.1)
# ---------------------------------------------------------------------------
def preprocess_pil_image(img, img_size, autocontrast=True):
    """PIL image -> float array of shape (1, 28, 28, 1) with values in 0-1."""
    img = img.convert("L")                                     # 1. grayscale
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))       # 2. centered square crop
    if autocontrast:
        img = ImageOps.autocontrast(img)                       # 3. stretch brightness
    img = img.resize((img_size, img_size), Image.LANCZOS)      # 4. resize to 28 x 28
    arr = np.asarray(img, dtype="float32") / 255.0             # 5. normalize to 0-1
    return arr.reshape(1, img_size, img_size, 1), img


def predict(model, img, index_to_letter, img_size, autocontrast, top_k=3):
    batch, model_view = preprocess_pil_image(img, img_size, autocontrast)
    probs = model.predict(batch, verbose=0)[0]
    best = probs.argsort()[::-1][:top_k]
    return [(index_to_letter[int(i)], float(probs[i])) for i in best], model_view


def show_result(model, img, index_to_letter, img_size, autocontrast):
    top3, model_view = predict(model, img, index_to_letter, img_size, autocontrast)
    letter, prob = top3[0]

    col_img, col_res = st.columns(2)
    with col_img:
        st.image(img, caption="Your image", width="stretch")
        st.image(model_view.resize((140, 140), Image.NEAREST),
                 caption="What the model sees (28x28 grayscale)")
    with col_res:
        st.markdown("### Prediction")
        st.markdown(f"<h1 style='font-size:90px;margin:0'>{letter}</h1>", unsafe_allow_html=True)
        st.metric("Confidence", f"{prob:.1%}")
        if prob < 0.5:
            st.warning("The model is not sure. Try a clearer photo: hand centered, "
                       "plain background, good light.")
        st.markdown("**Top 3 guesses**")
        st.bar_chart({"Probability": {l: p for l, p in top3}})


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🤟 Sign Language Recognition")
st.write("Upload or capture a photo of a hand making an **ASL alphabet sign** and the model "
         "will predict the letter. Supported letters: **A-Y without J** (J and Z need motion).")

if not MODEL_PATH.exists() or not LABEL_PATH.exists():
    st.error("Model files not found. Put `sign_cnn.keras` and `label_map.json` next to `app.py`.")
    st.stop()

model = load_model()
index_to_letter, img_size = load_label_map()

with st.sidebar:
    st.header("Settings")
    autocontrast = st.checkbox("Auto-adjust contrast", value=True,
                               help="Stretches the image brightness. Helps with dim photos.")
    st.markdown("---")
    st.markdown("**Tips for best results**")
    st.markdown("- Hand fills most of the picture and is centered\n"
                "- Plain background and good lighting\n"
                "- One hand only\n"
                "- Square photos work best")
    st.markdown("---")
    st.caption("Model: CNN trained on Sign Language MNIST (28x28 grayscale). "
               "Real photos can be harder than the training images.")

tab_upload, tab_camera, tab_sample = st.tabs(["📁 Upload", "📷 Camera", "🖼️ Try a sample"])

with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if uploaded is not None:
        show_result(model, Image.open(uploaded), index_to_letter, img_size, autocontrast)

with tab_camera:
    photo = st.camera_input("Take a picture of your hand sign")
    if photo is not None:
        show_result(model, Image.open(photo), index_to_letter, img_size, autocontrast)

with tab_sample:
    sample_files = sorted(SAMPLES_DIR.glob("*.png")) if SAMPLES_DIR.exists() else []
    if not sample_files:
        st.info("No sample images found in the `sample_images` folder.")
    else:
        letters = [p.stem for p in sample_files]
        choice = st.selectbox("Pick a letter (image taken from the test set)", letters)
        show_result(model, Image.open(SAMPLES_DIR / f"{choice}.png"),
                    index_to_letter, img_size, autocontrast)
        st.caption(f"True letter of this sample: **{choice}**")
