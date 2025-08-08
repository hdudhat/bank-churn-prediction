import os
import json
import joblib
from datetime import datetime

def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("metrics", exist_ok=True)

def save_model(clf, feature_columns, model_name="churn_model"):
    ensure_dirs()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"models/{model_name}_{ts}.pkl"
    joblib.dump({"model": clf, "columns": feature_columns}, path)
    return path

def save_metrics(metrics: dict, filename: str | None = None):
    ensure_dirs()
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"metrics/metrics_{ts}.json"
    with open(filename, "w") as f:
        json.dump(metrics, f, indent=2)
    return filename

def load_baseline(path: str = "metrics/baseline.json"):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)
