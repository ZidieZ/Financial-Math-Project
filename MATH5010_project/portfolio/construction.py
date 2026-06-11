"""
Long-only portfolio construction from predicted returns.
"""

import pandas as pd
import numpy as np
from config import (
    DATE_COL, STOCK_COL, RETURN_COL,
    TOP_QUANTILE, WEIGHTING, MKTCAP_COL, TRANSACTION_COST,
)


def form_portfolio(
    forecasts: pd.DataFrame,
    raw_df: pd.DataFrame,
    quantile: float = TOP_QUANTILE,
    weighting: str  = WEIGHTING,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    forecasts : output of rolling_forecast() — columns [date, stock_id, pred_ret, actual_ret]
    raw_df    : original panel (needed for mktcap in value-weighting)
    quantile  : top fraction to hold (e.g. 0.1 = top decile)
    weighting : "equal" or "value"

    Returns
    -------
    monthly portfolio returns Series indexed by date
    """
    monthly_returns = []
    prev_holdings: set = set()

    for date, grp in forecasts.groupby(DATE_COL):
        threshold = grp["pred_ret"].quantile(1 - quantile)
        holdings  = grp[grp["pred_ret"] >= threshold].copy()

        if weighting == "value":
            mktcap = raw_df.loc[
                raw_df[DATE_COL] == date, [STOCK_COL, MKTCAP_COL]
            ].set_index(STOCK_COL)[MKTCAP_COL]
            holdings["weight"] = holdings[STOCK_COL].map(mktcap)
            holdings["weight"] = holdings["weight"] / holdings["weight"].sum()
        else:
            holdings["weight"] = 1.0 / len(holdings)

        port_ret = (holdings["weight"] * holdings["actual_ret"]).sum()

        # Simple transaction cost: turnover × one-way cost × 2
        current_set = set(holdings[STOCK_COL])
        turnover    = len(current_set.symmetric_difference(prev_holdings)) / max(len(current_set), 1)
        tc          = turnover * TRANSACTION_COST * 2
        prev_holdings = current_set

        monthly_returns.append({
            DATE_COL:         date,
            "gross_ret":      port_ret,
            "net_ret":        port_ret - tc,
            "turnover":       turnover,
            "n_stocks":       len(holdings),
        })

    return pd.DataFrame(monthly_returns).set_index(DATE_COL)


def form_all_portfolios(
    all_forecasts: dict[str, pd.DataFrame],
    raw_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    return {name: form_portfolio(fc, raw_df)
            for name, fc in all_forecasts.items()}
