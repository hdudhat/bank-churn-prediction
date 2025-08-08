def check_auc_drift(current_auc: float | None, baseline_auc: float | None, max_drop: float = 0.05) -> str:
    """
    If baseline exists and AUC drops by more than max_drop, flag drift.
    """
    if current_auc is None or baseline_auc is None:
        return "unknown"
    return "drift" if (baseline_auc - current_auc) > max_drop else "no_drift"
