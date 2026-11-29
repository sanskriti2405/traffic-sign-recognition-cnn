<h1 align="center">🚦 Traffic Sign Recognition (CNN)</h1>
<p align="center"><b>A lightweight CNN that classifies 43 types of German traffic signs</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-preprocessing-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Gradio-demo-F97316?logo=gradio&logoColor=white" />
</p>

<p align="center">
  <b>99.3% hold-out accuracy</b> · <b>43 classes</b> · <b>231K parameters (0.9 MB)</b>
</p>

<p align="center">
  <a href="https://traffic-signs-sanskriti.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live demo"/></a><br/>
  <b><a href="https://traffic-signs-sanskriti.streamlit.app">▶ Try the live demo</a></b>: upload a photo of a sign and get the top-3 predictions
</p>

---

## Overview

Traffic-sign recognition is a core perception task for driver-assistance systems. This project trains a small custom CNN from scratch on the **German Traffic Sign Recognition Benchmark (GTSRB)** and wraps it in a **Gradio** web demo. You upload a photo of a sign and get the top-3 predictions.

## Dataset

**GTSRB** ([Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)) has 39,209 training images across 43 classes, resized to 30×30.
The classes are imbalanced, ranging from 210 to 2,250 images per class:

<p align="center"><img src="results/class_distribution.png" width="760" alt="Images per class"/></p>

The images were split 80/20 at random into **31,367 training** and **7,842 hold-out** images.

## Model

```
Input 30×30×3
→ Conv2D(32, 5×5, ReLU) → MaxPool 2×2
→ Conv2D(64, 3×3, ReLU) → MaxPool 2×2
→ Flatten → Dense(128, ReLU) → Dropout(0.5)
→ Dense(43, softmax)
```

| Setting | Value |
|---|---|
| Parameters | 231,403 |
| Optimizer / loss | Adam / categorical cross-entropy |
| Augmentation | rotation ±10°, zoom 10%, width/height shift 10% |
| Training | 15 epochs, batch size 32, early stopping on validation accuracy (patience 3) |

## 📊 Results

| Metric | Value |
|---|---|
| **Hold-out accuracy** | **99.30%** (7,842 images) |
| Hold-out loss | 0.025 |
| Training time | ~55 s per epoch on Google Colab |

<p align="center"><img src="results/training_curves.png" width="820" alt="Training curves"/></p>

Training accuracy stays below hold-out accuracy because augmentation and dropout are only active during training. The model is not underfitting. Per-epoch numbers are in [`results/metrics.json`](results/metrics.json).

## 🚀 Usage

```bash
pip install -r requirements.txt

# download GTSRB (needs your own Kaggle API token in ~/.kaggle/kaggle.json)
kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
unzip -q gtsrb-german-traffic-sign.zip -d traffic_sign_data

python train.py --data traffic_sign_data/Train     # trains and saves traffic_sign_model.h5
python app.py                                      # launches the Gradio demo
streamlit run demo/streamlit_app.py                # or the Streamlit demo (the live version)
```

The live demo runs `demo/streamlit_app.py` on Streamlit Community Cloud with the trained `traffic_sign_model.h5` from the repo root. Any images placed in `demo/examples/` appear as one-click examples.

## ⚠️ Limitations and next steps

- **Optimistic hold-out score:** GTSRB's training folder contains roughly 30 consecutive frames of each physical sign, and a random split puts near-identical frames on both sides. The same split was also used for early stopping. The official GTSRB test set (12,630 images) would give a stricter number.
- **Class imbalance:** rare classes like "Speed limit 20 km/h" have only 210 images, so per-class accuracy should be checked with a confusion matrix.
- **Next steps:** evaluate on the official test set, add a per-class report, and try class weighting or a small pretrained backbone.

## 🛠️ Tech stack

Python · TensorFlow/Keras · OpenCV · scikit-learn · Gradio · Google Colab

## 📁 Structure

```
traffic-sign-recognition-cnn/
├── train.py            data loading, CNN, training, evaluation
├── app.py              Gradio demo (top-3 predictions)
├── label_map.json      class id → sign name
├── results/            training curves, class distribution, metrics.json
└── requirements.txt
```
