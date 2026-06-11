"""
LASSO with cross-validated alpha selection.
Nonzero-coefficient factors are treated as "selected".
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from config import LASSO_ALPHAS


def lasso_predict(X_train: pd.DataFrame, y_train: pd.Series,
                  X_test: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    """Returns (predictions, selected_factors_with_coefficients)."""
    model = LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    coefs = pd.Series(model.coef_, index=X_train.columns)
    selected = coefs[coefs != 0]
    return preds, selected


def lasso_selected_factors(X_train: pd.DataFrame,
                            y_train: pd.Series) -> list[str]:
    model = LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    coefs = pd.Series(model.coef_, index=X_train.columns)
    return list(coefs[coefs != 0].index)
