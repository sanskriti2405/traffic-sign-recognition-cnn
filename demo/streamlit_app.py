"""
Traffic Sign Recognition live demo (Streamlit).

    pip install -r demo/requirements.txt
    streamlit run demo/streamlit_app.py

Needs traffic_sign_model.h5 (made by train.py) in the repo root.
Deploy for free on Streamlit Community Cloud: main file path `demo/streamlit_app.py`.
"""
import json
import os

import numpy as np
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "traffic_sign_model.h5")
EXAMPLES_DIR = os.path.join(ROOT, "demo", "examples")
IMG_SIZE = 30

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")


@st.cache_resource(show_spinner="Loading the model…")
def load():
    from tensorflow.keras.models import load_model
    with open(os.path.join(ROOT, "label_map.json")) as f:
        labels = json.load(f)
    return load_model(MODEL_PATH, compile=False), labels


def predict(model, labels, image, k=3):
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(img)[:, :, ::-1] / 255.0          # RGB -> BGR, the channel order used in training (OpenCV)
    p = model.predict(np.expand_dims(x, axis=0), verbose=0)[0]
    top = np.argsort(p)[::-1][:k]
    return [(labels[str(i)], float(p[i])) for i in top]


st.title("🚦 Traffic Sign Recognition")
st.markdown("A lightweight CNN (231K parameters) that classifies **43 types of German traffic signs** "
            "with **99.3% hold-out accuracy** on GTSRB.")
st.caption("[GitHub](https://github.com/sanskriti2405/traffic-sign-recognition-cnn)")

if not os.path.exists(MODEL_PATH):
    st.error("Model file `traffic_sign_model.h5` is missing. Run `python train.py` and commit the file "
             "to the repo root.")
    st.stop()
model, labels = load()

examples = sorted(f for f in os.listdir(EXAMPLES_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".ppm")))
options = (["Try an example"] if examples else []) + ["Upload my own"]
source = st.radio("Image", options, horizontal=True)
image = None
if source == "Try an example":
    name = st.selectbox("Example", examples)
    image = Image.open(os.path.join(EXAMPLES_DIR, name))
else:
    up = st.file_uploader("Photo of a traffic sign, cropped close to the sign", type=["png", "jpg", "jpeg", "ppm"])
    if up is not None:
        image = Image.open(up)

if image is not None:
    c1, c2 = st.columns([1, 2])
    c1.image(image, caption="Input", width="stretch")
    with c2:
        results = predict(model, labels, image)
        st.subheader(results[0][0])
        for name, prob in results:
            st.progress(prob, text=f"{name}: {prob:.1%}")
    st.caption("The model was trained on tightly cropped signs, so crop close to the sign for best results. "
               "It only knows the 43 German (GTSRB) sign classes.")
