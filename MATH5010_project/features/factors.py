"""
Factor construction helpers.
Call build_factors() if your raw data lacks pre-computed columns.
"""

import pandas as pd
import numpy as np
from config import STOCK_COL, DATE_COL, RETURN_COL


def _rolling_std(df: pd.DataFrame, col: str, window: int) -> pd.Series:
    return df.groupby(STOCK_COL)[col].transform(lambda x: x.rolling(window).std())


def build_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute standard factors from raw price/accounting data.
    Expects columns: close, volume, mktcap, book_equity (at minimum).
    Adds factor columns in-place and returns the DataFrame.
    """
    df = df.sort_values([STOCK_COL, DATE_COL]).copy()

    # ── Size ──────────────────────────────────────────────────────────────────
    if "mktcap" in df.columns and "ln_mktcap" not in df.columns:
        df["ln_mktcap"] = np.log(df["mktcap"].clip(lower=1))

    # ── Value ─────────────────────────────────────────────────────────────────
    if {"book_equity", "mktcap"}.issubset(df.columns) and "bm_ratio" not in df.columns:
        df["bm_ratio"] = np.log((df["book_equity"] / df["mktcap"]).clip(lower=1e-6))

    # ── Momentum: 12-1 month (skip last month) ────────────────────────────────
    if RETURN_COL in df.columns and "mom_1_12" not in df.columns:
        ret = df.groupby(STOCK_COL)[RETURN_COL]
        cumret_12 = ret.transform(lambda x: (1 + x).rolling(12).apply(np.prod) - 1)
        cumret_1  = ret.transform(lambda x: x.shift(0))
        df["mom_1_12"] = cumret_12 / (1 + cumret_1.shift(1))   # skip most recent month

    # ── Short-term reversal: 1-month ──────────────────────────────────────────
    if RETURN_COL in df.columns and "mom_1_1" not in df.columns:
        df["mom_1_1"] = df.groupby(STOCK_COL)[RETURN_COL].shift(1)

    # ── Profitability ─────────────────────────────────────────────────────────
    if {"net_income", "book_equity"}.issubset(df.columns) and "roe" not in df.columns:
        df["roe"] = df["net_income"] / df["book_equity"].replace(0, np.nan)

    if {"gross_profit", "total_assets"}.issubset(df.columns) and "gp_assets" not in df.columns:
        df["gp_assets"] = df["gross_profit"] / df["total_assets"].replace(0, np.nan)

    # ── Liquidity ─────────────────────────────────────────────────────────────
    if "volume" in df.columns and "mktcap" in df.columns and "turnover" not in df.columns:
        df["turnover"] = df.groupby(STOCK_COL)["volume"].transform(
            lambda x: x.rolling(3).mean()
        ) / df["mktcap"].replace(0, np.nan)

    if {"ret_abs", "volume_yuan"}.issubset(df.columns) and "amihud_illiq" not in df.columns:
        df["amihud_illiq"] = np.log(
            df["ret_abs"] / df["volume_yuan"].replace(0, np.nan) * 1e6 + 1e-10
        )

    # ── Volatility ────────────────────────────────────────────────────────────
    if RETURN_COL in df.columns:
        if "total_vol" not in df.columns:
            df["total_vol"] = _rolling_std(df, RETURN_COL, 12)
        if "idio_vol" not in df.columns and "mkt_ret" in df.columns:
            df["mkt_excess"] = df[RETURN_COL] - df["mkt_ret"]
            df["idio_vol"] = _rolling_std(df, "mkt_excess", 12)

    # ── Investment / Growth ───────────────────────────────────────────────────
    if "total_assets" in df.columns and "asset_growth" not in df.columns:
        df["asset_growth"] = df.groupby(STOCK_COL)["total_assets"].pct_change(12)

    if "inventory" in df.columns and "inv_growth" not in df.columns:
        df["inv_growth"] = df.groupby(STOCK_COL)["inventory"].pct_change(12)

    return df


def factor_summary(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """Cross-sectional mean, std, and t-stat of each factor vs. next return."""
    rows = []
    for col in factor_cols:
        if col not in df.columns:
            continue
        corr = df.groupby(DATE_COL).apply(
            lambda g: g[col].corr(g[RETURN_COL])
        )
        rows.append({
            "factor": col,
            "mean_IC": corr.mean(),
            "std_IC":  corr.std(),
            "IR":      corr.mean() / corr.std() if corr.std() > 0 else np.nan,
            "t_stat":  corr.mean() / (corr.std() / len(corr) ** 0.5),
        })
    return pd.DataFrame(rows).set_index("factor")
