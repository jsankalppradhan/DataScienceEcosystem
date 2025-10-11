import os
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(csv_path: str, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int)
    return X, y


def train_test_split_stratified(X: pd.DataFrame, y: pd.Series, test_size: float, random_state: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify = y if len(y.unique()) > 1 else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
