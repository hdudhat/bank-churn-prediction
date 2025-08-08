from data.loader import load_csv
from model.features import split_xy
from model.trainer import train_logreg
from model.evaluate import evaluate
from model.persist import save_model, save_metrics, load_baseline
from model.monitor import check_auc_drift

from sklearn.model_selection import train_test_split

CSV_PATH = "Banking_churn_prediction.csv"  # put your CSV next to main.py

def main():
    # 1) Load
    df = load_csv(CSV_PATH)

    # 2) Features/Target
    X, y = split_xy(df)

    # 3) Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4) Train
    clf = train_logreg(X_train, y_train)

    # 5) Evaluate
    metrics = evaluate(clf, X_test, y_test)
    print(f"[Metrics] {metrics}")

    # 6) Monitoring
    baseline = load_baseline()
    if baseline is None:
        print("[Monitor] No baseline found. Saving current metrics as baseline.")
        save_metrics(metrics, "metrics/baseline.json")
        drift = "no_drift"
    else:
        drift = check_auc_drift(metrics.get("auc"), baseline.get("auc"), max_drop=0.05)
        print(f"[Monitor] Drift: {drift} (baseline AUC={baseline.get('auc')} -> current AUC={metrics.get('auc')})")

    # 7) Save snapshot metrics + model
    save_metrics(metrics)  # timestamped file
    model_path = save_model(clf, feature_columns=X.columns.tolist())
    print(f"[Model] Saved: {model_path}")

if __name__ == "__main__":
    main()
