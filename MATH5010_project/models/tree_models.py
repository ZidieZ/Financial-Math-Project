"""
Random Forest and Gradient Boosting models with feature-importance ranking.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from config import RF_PARAMS, GBM_PARAMS


def rf_predict(X_train: pd.DataFrame, y_train: pd.Series,
               X_test: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Returns (predictions, feature_importances sorted descending)."""
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    importance = pd.Series(model.feature_importances_,
                           index=X_train.columns).sort_values(ascending=False)
    return preds, importance


def gbm_predict(X_train: pd.DataFrame, y_train: pd.Series,
                X_test: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Returns (predictions, feature_importances sorted descending)."""
    model = GradientBoostingRegressor(**GBM_PARAMS)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    importance = pd.Series(model.feature_importances_,
                           index=X_train.columns).sort_values(ascending=False)
    return preds, importance
