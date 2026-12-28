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
