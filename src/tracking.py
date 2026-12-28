"""MLflow settings, shared by train.py, predict.py and app.py."""
import mlflow

from data import ROOT

EXPERIMENT = "fire-photo-detector"
MODEL_NAME = "fire-cnn"
MODEL_URI = f"models:/{MODEL_NAME}@best"   # the saved model version marked "best"


def setup_mlflow():
    """Runs, parameters and metrics go in mlflow.db. Charts and models go in mlruns/."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


if __name__ == "__main__":
    # Run this file to compare all runs without opening the MLflow page.
    setup_mlflow()
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time ASC"])
    if runs.empty:
        raise SystemExit("No runs yet. Run this first: python src/train.py")
    table = runs.reindex(columns=["tags.mlflow.runName", "metrics.best_val_loss", "metrics.test_accuracy"])
    table.columns = ["run", "best val loss", "test accuracy"]
    print(table.round(3).to_string(index=False, na_rep="-"))
