from pathlib import Path
import base64
import io
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from tensorflow import keras

app = Flask(__name__)
MODEL_PATH = Path("digit_cnn.keras")
model = None
model_lock = threading.Lock()

def train_model():
    """Train a small CNN using Keras' built-in MNIST dataset (not a CSV file)."""
    global model
    print("First launch: downloading the built-in MNIST dataset and training the CNN...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    network = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, 3, activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(10, activation="softmax"),
    ])
    network.compile(optimizer="adam",
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"])
    network.fit(x_train, y_train, epochs=3, batch_size=128,
                validation_split=0.1, verbose=1)
    loss, accuracy = network.evaluate(x_test, y_test, verbose=0)
    network.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}; test accuracy: {accuracy:.4f}")
    model = network

def get_model():
    global model
    with model_lock:
        if model is None:
            if MODEL_PATH.exists():
                model = keras.models.load_model(MODEL_PATH)
            else:
                train_model()
    return model

def prepare_image(data_url):
    # Browser sends a PNG data URL: white background and black drawing.
    encoded = data_url.split(",", 1)[1]
    image = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("L")
    image = ImageOps.invert(image)       # MNIST: black background, white digit
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array.reshape(1, 28, 28, 1)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    if not data_url.startswith("data:image/"):
        return jsonify({"error": "Please send a valid canvas image."}), 400
    try:
        batch = prepare_image(data_url)
        probabilities = get_model().predict(batch, verbose=0)[0]
        return jsonify({
            "digit": int(np.argmax(probabilities)),
            "probabilities": [round(float(x) * 100, 2) for x in probabilities]
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    # Train/load before serving so the first prediction is not unexpectedly delayed.
    get_model()
    app.run(host="127.0.0.1", port=5000, debug=False)
