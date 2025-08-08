import pandas as pd

TARGET = "churn"
DROP_COLS = ["customer_id", "last_transaction"]  # drop if present

def split_xy(df: pd.DataFrame):
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET] + [c for c in DROP_COLS if c in df.columns], errors="ignore")

    # Simple: one-hot encode categoricals, keep nums as-is
    X = pd.get_dummies(X, dummy_na=True)

    # Fill any remaining missing with 0 (simple start)
    X = X.fillna(0)
    return X, y
