"""
Rolling / expanding-window out-of-sample forecasting engine.
Trains each model on data up to period t, predicts at t+1.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Callable
from config import (
    DATE_COL, STOCK_COL, RETURN_COL, ALL_FACTORS,
    TRAIN_WINDOW, EXPAND_WINDOW,
)


PredictFn = Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray]


def rolling_forecast(
    df: pd.DataFrame,
    predict_fn: PredictFn,
    factors: list[str] = ALL_FACTORS,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df          : cleaned panel (stock × month rows)
    predict_fn  : function(X_train, y_train, X_test) → np.ndarray of predictions
    factors     : list of feature column names

    Returns
    -------
    DataFrame with columns [date, stock_id, actual_ret, pred_ret]
    """
    periods = sorted(df[DATE_COL].unique())
    if len(periods) <= TRAIN_WINDOW:
        raise ValueError("Not enough periods for the chosen training window.")

    records = []
    for i, test_period in enumerate(periods[TRAIN_WINDOW:], start=TRAIN_WINDOW):
        # Training slice
        if EXPAND_WINDOW:
            train_data = df[df[DATE_COL] < test_period]
        else:
            start = periods[i - TRAIN_WINDOW]
            train_data = df[(df[DATE_COL] >= start) & (df[DATE_COL] < test_period)]

        test_data = df[df[DATE_COL] == test_period]

        X_train = train_data[factors].values
        y_train = train_data[RETURN_COL].values
        X_test  = test_data[factors].values

        # Skip if insufficient training data or features are all-NaN
        if len(X_train) < 30 or np.isnan(X_train).all():
            continue

        preds = predict_fn(
            pd.DataFrame(X_train, columns=factors),
            pd.Series(y_train),
            pd.DataFrame(X_test,  columns=factors),
        )
        # predict_fn may return a tuple (preds, importances) for tree models
        if isinstance(preds, tuple):
            preds = preds[0]

        for j, (_, row) in enumerate(test_data.iterrows()):
            records.append({
                DATE_COL:   test_period,
                STOCK_COL:  row[STOCK_COL],
                "actual_ret": row[RETURN_COL],
                "pred_ret":   preds[j],
            })

    return pd.DataFrame(records)


def run_all_models(df: pd.DataFrame, factors: list[str] = ALL_FACTORS) -> dict[str, pd.DataFrame]:
    """Convenience wrapper: run all four models and return a dict of forecast DataFrames."""
    from models.linear      import ols_predict
    from models.lasso       import lasso_predict
    from models.tree_models import rf_predict, gbm_predict

    return {
        "OLS":  rolling_forecast(df, ols_predict,  factors),
        "LASSO":rolling_forecast(df, lasso_predict, factors),
        "RF":   rolling_forecast(df, rf_predict,   factors),
        "GBM":  rolling_forecast(df, gbm_predict,  factors),
    }
