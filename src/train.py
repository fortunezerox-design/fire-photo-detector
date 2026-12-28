"""Trains and tunes the model, and records everything in MLflow.

1. Baseline: no protection against overfitting, to see the problem.
2. Tuning:   Optuna tries 12 combinations of settings.
3. Final:    the best settings, trained longer, then tested once.

Run:  python src/train.py
"""
import copy
import json
import sys

import mlflow
import optuna
import torch
from mlflow.models import infer_signature
from torch import nn

from charts import save_confusion_matrix, save_loss_curves
from data import CLASSES, ROOT, make_loader
from model import FireCNN
from tracking import MODEL_NAME, setup_mlflow

REPORTS = ROOT / "reports"
ONNX_FILE = ROOT / "models" / "fire_cnn.onnx"
TRIALS = 12


def train_one_epoch(model, loader, loss_function, optimizer):
    """Show the model every training photo once, and update it after each batch."""
    model.train()                                # training mode: dropout is on
    total_loss = 0
    for images, labels in loader:
        optimizer.zero_grad()                    # 1. forget the old gradients
        scores = model(images)                   # 2. forward: photos in, scores out
        loss = loss_function(scores, labels)     # 3. how wrong were the scores?
        loss.backward()                          # 4. backward: find each weight's gradient
        optimizer.step()                         # 5. change the weights a little
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, loss_function):
    """Measure loss and accuracy without changing the model."""
    model.eval()                                 # evaluation mode: dropout is off
    total_loss = 0
    correct = 0
    matrix = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]   # rows: real class, columns: answer
    with torch.no_grad():                        # no gradients needed, saves time and memory
        for images, labels in loader:
            scores = model(images)
            total_loss += loss_function(scores, labels).item() * len(labels)
            answers = scores.argmax(dim=1)       # the class with the highest score
            correct += (answers == labels).sum().item()
            for real, answer in zip(labels.tolist(), answers.tolist()):
                matrix[real][answer] += 1
    count = len(loader.dataset)
    return total_loss / count, correct / count, matrix


def train_model(settings, epochs, augment, patience=None):
    """Train one model and log every epoch to MLflow.

    With patience, stop when the validation loss has not improved for that many epochs.
    Returns the model as it was at its best epoch.
    """
    torch.manual_seed(42)
    train_loader = make_loader("train", settings["batch_size"], augment)
    val_loader = make_loader("val")
    model = FireCNN(settings["filters"], settings["dropout"])
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    mlflow.log_params(settings)
    mlflow.log_params({"epochs": epochs, "augment": augment})

    history = []
    best = None
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_function, optimizer)
        val_loss, val_accuracy, _ = evaluate(model, val_loader, loss_function)
        row = {"train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_accuracy}
        mlflow.log_metrics(row, step=epoch)
        history.append({"epoch": epoch, **row})
        print(f"  epoch {epoch:2}  train loss {train_loss:.3f}  "
              f"val loss {val_loss:.3f}  val accuracy {val_accuracy:.3f}")

        if best is None or val_loss < best["val_loss"]:
            best = {"epoch": epoch, **row}
            best_weights = copy.deepcopy(model.state_dict())
        elif patience and epoch - best["epoch"] >= patience:
            print("  stopping early, best epoch was", best["epoch"])
            break

    model.load_state_dict(best_weights)
    mlflow.log_metrics({
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"],
        "best_val_accuracy": best["val_accuracy"],
    })
    return model, history, best


def tuning_trial(trial):
    """Optuna calls this once per trial and tries to make the returned loss small."""
    settings = {
        "learning_rate": trial.suggest_float("learning_rate", 0.0003, 0.003, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
        "filters": trial.suggest_categorical("filters", [16, 24, 32]),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
    }
    print(f"trial {trial.number + 1} of {TRIALS}:", settings)
    with mlflow.start_run(run_name=f"trial-{trial.number + 1:02}", nested=True):
        _, _, best = train_model(settings, epochs=8, augment=True)
    trial.set_user_attr("val_accuracy", best["val_accuracy"])
    return best["val_loss"]


def save_for_website(model):
    """Save a copy in ONNX format, so the website can run it without PyTorch."""
    example = torch.zeros(1, 3, 64, 64)
    torch.onnx.export(model, (example,), str(ONNX_FILE), input_names=["photo"],
                      output_names=["scores"], external_data=False, verbose=False)


def save_to_mlflow(model):
    """Log the PyTorch model in the current run and mark this version as "best"."""
    example = torch.zeros(1, 3, 64, 64)
    with torch.no_grad():
        output = model(example)
    info = mlflow.pytorch.log_model(
        model, name="model", registered_model_name=MODEL_NAME, serialization_format="pickle",
        signature=infer_signature(example.numpy(), output.numpy()),
    )
    mlflow.MlflowClient().set_registered_model_alias(
        MODEL_NAME, "best", info.registered_model_version)


def main():
    sys.stdout.reconfigure(errors="replace")   # avoids crashes on symbols Windows can't print
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    setup_mlflow()

    print("1. Baseline")
    with mlflow.start_run(run_name="baseline"):
        settings = {"learning_rate": 0.001, "batch_size": 32, "filters": 24, "dropout": 0.0}
        _, baseline_history, _ = train_model(settings, epochs=20, augment=False)

    print("2. Tuning")
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    with mlflow.start_run(run_name="tuning"):
        study.optimize(tuning_trial, n_trials=TRIALS)
        mlflow.log_metric("best_val_loss", study.best_value)
        mlflow.log_params(study.best_params)
    print("best settings:", study.best_params)

    print("3. Final model")
    with mlflow.start_run(run_name="final-model"):
        model, history, best = train_model(study.best_params, epochs=40, augment=True, patience=6)

        # The test photos are used here for the first and only time.
        test_loss, test_accuracy, matrix = evaluate(
            model, make_loader("test"), nn.CrossEntropyLoss())
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_accuracy})

        save_loss_curves(baseline_history, history, REPORTS / "loss_curves.png")
        save_confusion_matrix(matrix, REPORTS / "confusion_matrix.png")
        save_for_website(model)
        results = {
            "classes": CLASSES,
            "photos": {split: len(make_loader(split).dataset) for split in ("train", "val", "test")},
            "best_settings": study.best_params,
            "trials": [{**trial.params, "val_loss": trial.value, **trial.user_attrs}
                       for trial in study.trials],
            "best_epoch": best["epoch"],
            "val_accuracy": best["val_accuracy"],
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "confusion_matrix": matrix,
            "baseline_history": baseline_history,
            "final_history": history,
        }
        (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        mlflow.log_artifacts(str(REPORTS), artifact_path="reports")
        mlflow.log_artifact(str(ONNX_FILE), artifact_path="website_model")
        save_to_mlflow(model)

    print(f"Test accuracy: {test_accuracy:.3f}   Test loss: {test_loss:.3f}")
    print("Done. To see the runs:  python -m mlflow ui")


if __name__ == "__main__":
    main()
