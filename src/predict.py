"""Loads the final model from MLflow and tries it on photos.

python src/predict.py                 5 random test photos
python src/predict.py path/photo.jpg  your own photo
"""
import random
import sys

import mlflow
import numpy as np
import torch
from PIL import Image

from data import CLASSES, ROOT
from tracking import MODEL_URI, setup_mlflow

setup_mlflow()
model = mlflow.pytorch.load_model(MODEL_URI)
model.eval()
print("Loaded from MLflow:", MODEL_URI)

paths = sys.argv[1:] or random.sample(sorted((ROOT / "data" / "test").glob("*/*.jpg")), 5)
for path in paths:
    photo = Image.open(path).convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    image = torch.from_numpy(np.array(photo)).float() / 255
    image = image.permute(2, 0, 1).unsqueeze(0)   # a batch with one photo: (1, 3, 64, 64)
    with torch.no_grad():
        chances = torch.softmax(model(image), dim=1)[0]
    best = chances.argmax().item()
    print(f"{path}\n   answer: {CLASSES[best]} ({chances[best]:.0%})")
    print("   all chances:", ", ".join(
        f"{name} {chance:.1%}" for name, chance in zip(CLASSES, chances.tolist())))
