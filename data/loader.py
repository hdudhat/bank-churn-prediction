import pandas as pd

def load_csv(path: str) -> pd.DataFrame:
    """Load CSV and return a DataFrame."""
    return pd.read_csv(path)
