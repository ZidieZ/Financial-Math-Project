"""
Performance metrics: statistical (IC, ICIR) and economic (Sharpe, IR, drawdown…).
"""

import pandas as pd
import numpy as np
from scipy import stats
from config import RISK_FREE_ANNUAL, BENCHMARK_COL, DATE_COL, RETURN_COL


# ── Statistical metrics ───────────────────────────────────────────────────────

def information_coefficient(forecasts: pd.DataFrame) -> pd.Series:
    """Monthly rank IC between predicted and actual returns."""
    def _ic(g):
        return g["pred_ret"].corr(g["actual_ret"], method="spearman")
    return forecasts.groupby(DATE_COL).apply(_ic)


def ic_summary(forecasts: pd.DataFrame) -> dict:
    ic = information_coefficient(forecasts)
    t, p = stats.ttest_1samp(ic.dropna(), 0)
    return {
        "mean_IC":  ic.mean(),
        "std_IC":   ic.std(),
        "ICIR":     ic.mean() / ic.std() if ic.std() > 0 else np.nan,
        "t_stat":   t,
        "p_value":  p,
        "pct_positive": (ic > 0).mean(),
    }


# ── Economic / portfolio metrics ──────────────────────────────────────────────

def _rf_monthly() -> float:
    return (1 + RISK_FREE_ANNUAL) ** (1 / 12) - 1


def sharpe_ratio(returns: pd.Series) -> float:
    excess = returns - _rf_monthly()
    return np.sqrt(12) * excess.mean() / excess.std() if excess.std() > 0 else np.nan


def information_ratio(port_ret: pd.Series, bench_ret: pd.Series) -> float:
    active = port_ret - bench_ret
    return np.sqrt(12) * active.mean() / active.std() if active.std() > 0 else np.nan


def max_drawdown(returns: pd.Series) -> float:
    cum = (1 + returns).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd.min()


def annualised_return(returns: pd.Series) -> float:
    n = len(returns)
    return (1 + returns).prod() ** (12 / n) - 1


def portfolio_metrics(
    port_df: pd.DataFrame,
    bench_series: pd.Series | None = None,
    col: str = "net_ret",
) -> dict:
    r = port_df[col].dropna()
    out = {
        "annualised_return":  annualised_return(r),
        "avg_monthly_return": r.mean(),
        "volatility_ann":     r.std() * np.sqrt(12),
        "sharpe_ratio":       sharpe_ratio(r),
        "max_drawdown":       max_drawdown(r),
        "avg_turnover":       port_df["turnover"].mean(),
        "avg_n_stocks":       port_df["n_stocks"].mean(),
    }
    if bench_series is not None:
        bench = bench_series.reindex(r.index).dropna()
        r_aligned = r.reindex(bench.index)
        out["information_ratio"] = information_ratio(r_aligned, bench)
        out["active_return_ann"] = annualised_return(r_aligned - bench)
    return out


def compare_models(
    all_portfolios: dict[str, pd.DataFrame],
    forecasts_dict: dict[str, pd.DataFrame],
    bench_series: pd.Series | None = None,
) -> pd.DataFrame:
    rows = {}
    for name, port_df in all_portfolios.items():
        m = portfolio_metrics(port_df, bench_series)
        ic = ic_summary(forecasts_dict[name])
        rows[name] = {**m, **{f"IC_{k}": v for k, v in ic.items()}}
    return pd.DataFrame(rows).T
