"""
Gradio demo: upload a traffic-sign image and get the predicted sign.

    python app.py            (needs traffic_sign_model.h5 from train.py)
"""
import json

import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("traffic_sign_model.h5")
with open("label_map.json") as f:
    label_map = json.load(f)


def classify_image(image):
    img = image.convert("RGB").resize((30, 30))
    img_array = np.array(img)[:, :, ::-1] / 255.0      # RGB -> BGR, the channel order used in training (OpenCV)
    predictions = model.predict(np.expand_dims(img_array, axis=0), verbose=0)[0]
    top = np.argsort(predictions)[::-1][:3]
    return {label_map[str(i)]: float(predictions[i]) for i in top}


demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="🚦 Traffic Sign Classifier",
    description="Upload a traffic sign image to see the predicted class (43 GTSRB classes).",
)

if __name__ == "__main__":
    demo.launch()
