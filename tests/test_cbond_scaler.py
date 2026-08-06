import os
import pandas as pd
import numpy as np

from data import preprocessing


def test_fit_and_transform_tmp(tmp_path):
    scaler_path = str(tmp_path / "cbond_scaler.pkl")

    # Construct simple train/test data with known min/max
    train_df = pd.DataFrame({"cbond_term_return": np.linspace(-5, 15, 50)})
    test_df = pd.DataFrame({"cbond_term_return": np.array([-5, 0, 5, 15])})

    # Fit and save scaler on train
    train_transformed, scaler = preprocessing.fit_and_save_cbond_scaler(
        train_df.copy(), col="cbond_term_return", scaler_path=scaler_path, overwrite=True
    )
    assert os.path.exists(scaler_path)

    # Transform test set using saved scaler
    transformed_test = preprocessing.load_and_transform_cbond(
        test_df.copy(), col="cbond_term_return", scaler_path=scaler_path
    )

    vals = transformed_test["cbond_term_return"].to_numpy()
    # Values should be in [0,1]
    assert vals.min() >= -1e-8 and vals.max() <= 1 + 1e-8
