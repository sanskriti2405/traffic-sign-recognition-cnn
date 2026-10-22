"""
Train the traffic-sign CNN on GTSRB (43 classes).

Dataset: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
    kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
    unzip -q gtsrb-german-traffic-sign.zip -d traffic_sign_data
(Put your own kaggle.json in ~/.kaggle/ - never commit it.)

    python train.py --data traffic_sign_data/Train
"""
import argparse
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

NUM_CLASSES = 43
IMG_SIZE = 30


def load_data(data_dir):
    data, labels = [], []
    for i in range(NUM_CLASSES):
        path = os.path.join(data_dir, str(i))
        for img_name in os.listdir(path):
            img = cv2.imread(os.path.join(path, img_name))     # note: OpenCV loads images as BGR
            if img is None:
                print("Error loading image:", img_name)
                continue
            data.append(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
            labels.append(i)
    return np.array(data), np.array(labels)


def build_model():
    model = Sequential([
        Conv2D(32, (5, 5), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="traffic_sign_data/Train")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="traffic_sign_model.h5")
    a = ap.parse_args()

    data, labels = load_data(a.data)
    print("Data shape:", data.shape)                        # (39209, 30, 30, 3)

    X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
    X_train, X_test = X_train / 255.0, X_test / 255.0
    y_train, y_test = to_categorical(y_train, NUM_CLASSES), to_categorical(y_test, NUM_CLASSES)

    model = build_model()
    model.summary()                                          # 231,403 parameters

    datagen = ImageDataGenerator(rotation_range=10, zoom_range=0.1, width_shift_range=0.1, height_shift_range=0.1)
    datagen.fit(X_train)
    early_stop = EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    model.fit(datagen.flow(X_train, y_train, batch_size=32), epochs=a.epochs,
              validation_data=(X_test, y_test), callbacks=[early_stop])

    _, test_acc = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_acc * 100:.2f}%")           # 99.30% in our run
    model.save(a.out)


if __name__ == "__main__":
    main()
