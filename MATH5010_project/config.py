"""
Global configuration for the ML Factor Selection project.
Edit this file to change data paths, model hyperparameters, and portfolio settings.
"""

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_PATH = "data/raw_data.csv"   # path to CSV exported from CSMAR / Wind
START_DATE = "2010-01"
END_DATE   = "2024-12"

# Columns expected in the raw CSV
DATE_COL   = "date"          # format: YYYY-MM
STOCK_COL  = "stock_id"
RETURN_COL = "ret"           # next-month return (already shifted, or shift below)

# ── Factors ───────────────────────────────────────────────────────────────────
# Map from factor category → column name(s) in raw data
FACTOR_COLS = {
    "size":         ["ln_mktcap"],
    "value":        ["bm_ratio"],
    "momentum":     ["mom_1_12", "mom_1_1"],   # 12-1 month, 1-month reversal
    "profitability":["roe", "gp_assets"],
    "liquidity":    ["turnover", "amihud_illiq"],
    "volatility":   ["idio_vol", "total_vol"],
    "investment":   ["asset_growth", "inv_growth"],
}

# Flat list used throughout the code
ALL_FACTORS = [col for cols in FACTOR_COLS.values() for col in cols]

# ── Data Cleaning ─────────────────────────────────────────────────────────────
WINSOR_BOUNDS      = (0.01, 0.99)   # winsorise at 1 % / 99 %
MIN_HISTORY_MONTHS = 12             # drop stocks with fewer months of history
EXCLUDE_FINANCIAL  = True           # drop SIC/CSRC financial-sector stocks
EXCLUDE_ST         = True           # drop ST / *ST stocks

# ── Rolling Window ────────────────────────────────────────────────────────────
TRAIN_WINDOW  = 60    # months in initial training window
EXPAND_WINDOW = True  # True → expanding, False → rolling

# ── Models ────────────────────────────────────────────────────────────────────
LASSO_ALPHAS = [1e-4, 1e-3, 1e-2, 0.1, 1.0]   # cross-validated

RF_PARAMS = dict(n_estimators=500, max_depth=5, min_samples_leaf=50,
                 max_features="sqrt", n_jobs=-1, random_state=42)

GBM_PARAMS = dict(n_estimators=500, max_depth=3, learning_rate=0.01,
                  subsample=0.8, min_samples_leaf=50, random_state=42)

# ── Portfolio ─────────────────────────────────────────────────────────────────
TOP_QUANTILE    = 0.1    # top 10 % by predicted return → long portfolio
WEIGHTING       = "equal"          # "equal" or "value" (requires mktcap column)
MKTCAP_COL      = "mktcap"        # used only when WEIGHTING == "value"
TRANSACTION_COST= 0.001            # one-way cost (0.1 %)

# ── Benchmark ─────────────────────────────────────────────────────────────────
BENCHMARK_COL   = "csi300_ret"    # market benchmark return column in raw data
RISK_FREE_ANNUAL= 0.02            # annualised risk-free rate
