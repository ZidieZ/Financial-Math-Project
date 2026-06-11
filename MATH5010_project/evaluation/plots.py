"""
Visualisation helpers for factor importance, cumulative returns, and IC.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_cumulative_returns(
    portfolios: dict[str, pd.DataFrame],
    bench_series: pd.Series | None = None,
    col: str = "net_ret",
    title: str = "Cumulative Portfolio Returns",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, df in portfolios.items():
        cum = (1 + df[col]).cumprod()
        ax.plot(cum.index.to_timestamp(), cum.values, label=name)
    if bench_series is not None:
        cum_b = (1 + bench_series).cumprod()
        ax.plot(cum_b.index.to_timestamp(), cum_b.values,
                label="Benchmark", linestyle="--", color="black")
    ax.set_title(title)
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    return fig


def plot_ic_over_time(
    forecasts_dict: dict[str, pd.DataFrame],
    rolling_window: int = 12,
) -> plt.Figure:
    from evaluation.metrics import information_coefficient
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, fc in forecasts_dict.items():
        ic = information_coefficient(fc)
        ic_roll = ic.rolling(rolling_window).mean()
        ax.plot(ic_roll.index.to_timestamp(), ic_roll.values, label=name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Rolling {rolling_window}-Month Mean IC")
    ax.set_ylabel("IC")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_factor_importance(importance: pd.Series, title: str = "Factor Importance") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, max(4, len(importance) * 0.35)))
    importance.sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


def plot_drawdown(portfolios: dict[str, pd.DataFrame], col: str = "net_ret") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, df in portfolios.items():
        cum   = (1 + df[col]).cumprod()
        peak  = cum.cummax()
        dd    = (cum - peak) / peak
        ax.fill_between(dd.index.to_timestamp(), dd.values, 0, alpha=0.3, label=name)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown")
    ax.legend()
    fig.tight_layout()
    return fig


def save_all(portfolios, forecasts_dict, bench_series=None, out_dir="results/"):
    import os; os.makedirs(out_dir, exist_ok=True)
    plot_cumulative_returns(portfolios, bench_series).savefig(f"{out_dir}cumulative_returns.png", dpi=150)
    plot_ic_over_time(forecasts_dict).savefig(f"{out_dir}rolling_ic.png", dpi=150)
    plot_drawdown(portfolios).savefig(f"{out_dir}drawdown.png", dpi=150)
    print(f"Figures saved to {out_dir}")
