"""The website: upload a photo and the CNN says fire, smoke or normal.

python app.py            uses the ONNX copy of the model, like the live website
python app.py --mlflow   uses the PyTorch model loaded from MLflow
"""
import json
import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "fire_cnn.onnx"
RESULTS_FILE = ROOT / "reports" / "metrics.json"
if not MODEL_FILE.exists() or not RESULTS_FILE.exists():
    sys.exit("No trained model yet. Run this first: python src/train.py")

results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
use_mlflow = "--mlflow" in sys.argv

if use_mlflow:
    sys.path.append(str(ROOT / "src"))
    import mlflow
    import torch
    from tracking import MODEL_URI, setup_mlflow

    setup_mlflow()
    model = mlflow.pytorch.load_model(MODEL_URI)
    model.eval()
else:
    import onnxruntime
    model = onnxruntime.InferenceSession(str(MODEL_FILE), providers=["CPUExecutionProvider"])


def get_scores(batch):
    """Run the model on a batch of shape (1, 3, 64, 64) and return its 3 scores."""
    if use_mlflow:
        with torch.no_grad():
            return model(torch.from_numpy(batch)).numpy()[0]
    return model.run(None, {"photo": batch})[0][0]


app = Flask(__name__, static_folder="public", static_url_path="")


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/results")
def get_results():
    return jsonify(results)


@app.post("/api/predict")
def predict():
    try:
        photo = Image.open(request.files["photo"]).convert("RGB")
    except (KeyError, OSError, Image.DecompressionBombError):
        return jsonify(error="That file is not a photo I can read. Try a JPG or PNG."), 400

    # Same steps as in training: 64 x 64 pixels, values 0..1, colours first.
    photo = photo.resize((64, 64), Image.Resampling.LANCZOS)
    pixels = np.array(photo, dtype=np.float32) / 255
    batch = pixels.transpose(2, 0, 1)[np.newaxis]

    scores = get_scores(batch)
    chances = np.exp(scores - scores.max())
    chances = chances / chances.sum()   # softmax: three chances that add up to 1
    return jsonify({name: float(chance) for name, chance in zip(results["classes"], chances)})


if __name__ == "__main__":
    print("Model loaded from", "MLflow" if use_mlflow else "the ONNX file")
    app.run(port=5001)   # project 2 uses 5000, so both can run together
