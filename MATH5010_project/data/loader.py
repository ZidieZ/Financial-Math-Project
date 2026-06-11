"""
Data loading and cleaning for Chinese A-share data (CSMAR / Wind export).
"""

import pandas as pd
import numpy as np
from config import (
    DATA_PATH, DATE_COL, STOCK_COL, RETURN_COL,
    ALL_FACTORS, WINSOR_BOUNDS, MIN_HISTORY_MONTHS,
    EXCLUDE_FINANCIAL, EXCLUDE_ST,
    START_DATE, END_DATE,
)


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    df[DATE_COL] = df[DATE_COL].dt.to_period("M")
    df = df.sort_values([DATE_COL, STOCK_COL]).reset_index(drop=True)
    return df


def filter_universe(df: pd.DataFrame) -> pd.DataFrame:
    if EXCLUDE_FINANCIAL and "is_financial" in df.columns:
        df = df[df["is_financial"] == 0]
    if EXCLUDE_ST and "is_st" in df.columns:
        df = df[df["is_st"] == 0]

    # Drop newly listed stocks with insufficient history
    history = df.groupby(STOCK_COL)[DATE_COL].count()
    eligible = history[history >= MIN_HISTORY_MONTHS].index
    df = df[df[STOCK_COL].isin(eligible)]

    # Date range
    df = df[(df[DATE_COL] >= START_DATE) & (df[DATE_COL] <= END_DATE)]
    return df.reset_index(drop=True)


def winsorise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    lo, hi = WINSOR_BOUNDS
    for col in cols:
        if col not in df.columns:
            continue
        bounds = df.groupby(DATE_COL)[col].quantile([lo, hi]).unstack()
        bounds.columns = ["lo", "hi"]
        df = df.join(bounds, on=DATE_COL, rsuffix="_b")
        df[col] = df[col].clip(lower=df["lo"], upper=df["hi"])
        df.drop(columns=["lo", "hi"], inplace=True)
    return df


def cross_sectional_standardise(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Z-score each factor cross-sectionally within each month."""
    for col in cols:
        if col not in df.columns:
            continue
        stats = df.groupby(DATE_COL)[col].agg(["mean", "std"])
        df = df.join(stats, on=DATE_COL, rsuffix="_s")
        df[col] = (df[col] - df["mean"]) / df["std"].replace(0, np.nan)
        df.drop(columns=["mean", "std"], inplace=True)
    return df


def lag_accounting_variables(df: pd.DataFrame, cols: list[str],
                              lag: int = 3) -> pd.DataFrame:
    """Shift accounting variables `lag` months forward to avoid look-ahead bias."""
    df = df.sort_values([STOCK_COL, DATE_COL])
    for col in cols:
        if col in df.columns:
            df[col] = df.groupby(STOCK_COL)[col].shift(lag)
    return df


def prepare_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Full cleaning pipeline; returns a panel ready for modelling."""
    df = load_raw(path)
    df = filter_universe(df)

    accounting = ["bm_ratio", "roe", "gp_assets", "asset_growth", "inv_growth"]
    df = lag_accounting_variables(df, accounting, lag=3)

    df = winsorise(df, ALL_FACTORS + [RETURN_COL])
    df = cross_sectional_standardise(df, ALL_FACTORS)

    df = df.dropna(subset=ALL_FACTORS + [RETURN_COL])
    return df.reset_index(drop=True)
