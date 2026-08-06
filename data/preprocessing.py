"""Data preprocessing utilities for bond_duration_model.

Provides functions to fit/save a MinMax scaler for the `cbond_term_return`
feature on the training set and to load/transform other datasets using the
saved scaler.

The scaler is persisted to disk so the same transformation is applied to
validation/test/production data (avoids data leakage).
"""
from __future__ import annotations

import os
from typing import Tuple, Optional

import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Default path for the persisted scaler. Adjust to project conventions if needed.
SCALER_PATH = "models/scalers/cbond_term_return_minmax.pkl"


def fit_and_save_cbond_scaler(
    train_df: pd.DataFrame,
    col: str = "cbond_term_return",
    scaler_path: str = SCALER_PATH,
    overwrite: bool = False,
    output_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, MinMaxScaler]:
    """Fit a MinMaxScaler on the training set for `col` and persist it.

    Parameters
    - train_df: DataFrame containing the training data (must include `col`).
    - col: column name to scale.
    - scaler_path: where to persist the fitted scaler (parent dir will be created).
    - overwrite: if True, existing scaler file at scaler_path will be replaced.
    - output_column: if provided, the transformed values will be written to this
      new column; otherwise the original column is overwritten.

    Returns the transformed train_df and the fitted scaler object.
    """
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    if os.path.exists(scaler_path) and not overwrite:
        raise FileExistsError(
            f"Scaler already exists at {scaler_path}. Set overwrite=True to replace."
        )

    if col not in train_df.columns:
        raise KeyError(f"Column '{col}' not found in train_df")

    scaler = MinMaxScaler()
    values = train_df[[col]].to_numpy()
    transformed = scaler.fit_transform(values)

    if output_column:
        train_df[output_column] = transformed
    else:
        train_df[col] = transformed

    joblib.dump(scaler, scaler_path)
    return train_df, scaler


def load_and_transform_cbond(
    df: pd.DataFrame,
    col: str = "cbond_term_return",
    scaler_path: str = SCALER_PATH,
    output_column: Optional[str] = None,
) -> pd.DataFrame:
    """Load a previously saved scaler and transform `col` in `df`.

    Raises FileNotFoundError if scaler_path does not exist (i.e. fit not yet run).
    """
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler not found at {scaler_path}. Fit on training set first."
        )

    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in df")

    scaler = joblib.load(scaler_path)
    values = df[[col]].to_numpy()
    transformed = scaler.transform(values)

    if output_column:
        df[output_column] = transformed
    else:
        df[col] = transformed

    return df
