# Digit Sketchpad Recognizer (CNN)

A local browser-based digit drawing app. Draw digits 0–9 and see the CNN's
probability for every class. **No CSV file is used.** On first launch, the app
uses `tensorflow.keras.datasets.mnist`, which downloads the standard MNIST
dataset in its native image/label format, trains a small CNN, and saves
`digit_cnn.keras`. Later launches reuse the saved model.

## Requirements
- Python 3.10–3.12 (recommended)
- Internet connection for the first MNIST download and package installation
- VS Code (optional)

## Run in VS Code / terminal

1. Extract the ZIP file.
2. Open the extracted `digit_sketchpad_website` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   Windows:
   ```bash
   py -3.11 -m venv .venv
   .venv\\Scripts\\activate
   ```

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. Start the website:
   ```bash
   python app.py
   ```
7. On the first run, wait while MNIST downloads and the CNN trains. This may
   take several minutes. The trained model is saved as `digit_cnn.keras`.
8. Open this address in your browser:
   `http://127.0.0.1:5000`
9. Draw a digit. The predicted digit and all ten class probabilities update
   automatically. Press **Clear canvas** to try another digit.

## Project structure

```text
digit_sketchpad_website/
├── app.py
├── requirements.txt
├── README.md
├── templates/
│   └── index.html
└── static/
    ├── app.js
    └── style.css
```

## How it works

1. The HTML canvas captures mouse, touchpad, or touchscreen pointer strokes.
2. JavaScript sends the canvas image to the Flask `/predict` endpoint.
3. Python converts it to grayscale, inverts it to MNIST-style colors, resizes
   it to 28×28 pixels, and normalizes pixel values.
4. The CNN returns ten softmax scores (one per digit).
5. The page displays the highest-scoring digit and all class probabilities.

## Notes
- This is a local development server, not a public production deployment.
- First-run training requires internet access. The app does not read any CSV.
- If TensorFlow installation fails, use a supported 64-bit Python version
  (Python 3.10–3.12) and install the matching TensorFlow release.
- If you want to retrain the network, stop the server and delete
  `digit_cnn.keras`; the next launch trains it again.
