import pandas as pd
from typing import Tuple

def load_data(file_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Loads the dataset and returns features and labels."""
    df = pd.read_csv(file_path)
    X = df.drop(columns=['y'])
    y = df['y']
    return X, y
