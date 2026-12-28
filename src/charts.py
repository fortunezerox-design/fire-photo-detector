"""Draws the two charts that are saved in reports/."""
import json

import matplotlib
matplotlib.use("Agg")   # save charts as files, without opening a window
import matplotlib.pyplot as plt

from data import CLASSES, ROOT


def save_loss_curves(baseline, final, path):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, history, title in [
        (axes[0], baseline, "Baseline: no protection against overfitting"),
        (axes[1], final, "Final: dropout, augmentation, early stopping"),
    ]:
        epochs = [row["epoch"] for row in history]
        axis.plot(epochs, [row["train_loss"] for row in history], label="train loss")
        axis.plot(epochs, [row["val_loss"] for row in history], label="validation loss")
        best = min(history, key=lambda row: row["val_loss"])
        axis.axvline(best["epoch"], color="gray", linestyle="--", label=f"best epoch: {best['epoch']}")
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
        axis.legend()
    axes[0].set_ylabel("loss")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_confusion_matrix(matrix, path):
    figure, axis = plt.subplots(figsize=(5, 4.5))
    axis.imshow(matrix, cmap="Oranges")
    axis.set_xticks(range(3), CLASSES)
    axis.set_yticks(range(3), CLASSES)
    axis.set_xlabel("model's answer")
    axis.set_ylabel("real class")
    for row in range(3):
        for column in range(3):
            axis.text(column, row, matrix[row][column], ha="center", va="center")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    # Redraw both charts from the saved results, without training again.
    reports = ROOT / "reports"
    results = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    save_loss_curves(results["baseline_history"], results["final_history"], reports / "loss_curves.png")
    save_confusion_matrix(results["confusion_matrix"], reports / "confusion_matrix.png")
    print("Charts saved in", reports)
