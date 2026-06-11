"""
OLS benchmark: cross-sectional regression of returns on all factors each month.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from config import ALL_FACTORS, RETURN_COL


def ols_predict(X_train: pd.DataFrame, y_train: pd.Series,
                X_test: pd.DataFrame) -> np.ndarray:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def ols_coefficients(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return pd.Series(model.coef_, index=X_train.columns)
