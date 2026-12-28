# Fire Photo Detector

Upload a photo and a small neural network says whether it shows **fire**, **smoke** or a **normal** scene.
The model is a CNN written in PyTorch, tuned with Optuna, and every experiment is tracked in MLflow.

## How it works

1. **Data:** 2,927 photos from the [Fire-Smoke-Dataset by DeepQuestAI](https://github.com/DeepQuestAI/Fire-Smoke-Dataset), shrunk to 64 × 64 pixels. Repeated photos are removed. 70% are used for training, 15% for validation and 15% for the final test.
2. **Model:** three convolution layers, then two linear layers that give one score per class.
3. **Baseline:** a first model with no protection against overfitting.
4. **Tuning:** Optuna tries 12 combinations of learning rate, batch size, number of filters and dropout.
5. **Final model:** the best settings with dropout, augmentation and early stopping, tested once on the test photos.
6. **Website:** a Flask app that runs an ONNX copy of the final model, so the server doesn't need PyTorch.

## Files

| File | Job |
|---|---|
| `src/prepare_data.py` | Shrinks the original photos and splits them |
| `src/data.py` | Dataset and DataLoader |
| `src/model.py` | The CNN |
| `src/tracking.py` | MLflow settings |
| `src/train.py` | Baseline, tuning, final training and test |
| `src/charts.py` | Loss curves and confusion matrix |
| `src/predict.py` | Loads the model from MLflow and predicts |
| `app.py` | The website |

## Run it

```bash
pip install -r requirements-dev.txt
python src/prepare_data.py PATH_TO_UNZIPPED_DATASET
python src/train.py
python -m mlflow ui
python src/predict.py
python app.py
```

The photos are not in this repository. Download `FIRE-SMOKE-DATASET.zip` from the dataset's Releases page and unzip it before running `prepare_data.py`.

The MLflow page opens at http://localhost:5000 and the website at http://localhost:5001.

## Results

The scores of the final model are in `reports/metrics.json`, and the website shows them too.

![Loss curves](reports/loss_curves.png)

![Confusion matrix](reports/confusion_matrix.png)

## Limits

The model learned from about 2,000 small photos. It can mix up smoke with fog, clouds and grey scenes, so it is not a replacement for a real fire alarm.
