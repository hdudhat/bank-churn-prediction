from sklearn.metrics import accuracy_score, roc_auc_score

def evaluate(clf, X_test, y_test):
    """Return a dict of simple metrics."""
    metrics = {}
    y_pred = clf.predict(X_test)
    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    try:
        y_proba = clf.predict_proba(X_test)[:, 1]
        metrics["auc"] = float(roc_auc_score(y_test, y_proba))
    except Exception:
        metrics["auc"] = None
    return metrics
