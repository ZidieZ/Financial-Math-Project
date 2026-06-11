"""
Main pipeline: data → features → rolling forecasts → portfolios → evaluation.
Run:  python main.py
"""

import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from config import DATA_PATH, ALL_FACTORS, BENCHMARK_COL, DATE_COL
from data.loader          import prepare_data
from features.factors     import build_factors, factor_summary
from models.rolling_forecast import run_all_models
from portfolio.construction  import form_all_portfolios
from evaluation.metrics      import compare_models
from evaluation.plots        import save_all


def main():
    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("Loading and cleaning data …")
    df = prepare_data(DATA_PATH)
    print(f"  Panel: {df.shape[0]:,} obs, {df[DATE_COL].nunique()} months, "
          f"{df['stock_id'].nunique():,} stocks")

    # ── 2. Feature summary (IC table) ─────────────────────────────────────────
    print("\nFactor IC summary:")
    ic_table = factor_summary(df, ALL_FACTORS)
    print(ic_table.to_string())

    # ── 3. Rolling forecasts for all models ───────────────────────────────────
    print("\nRunning rolling-window forecasts …")
    all_forecasts = run_all_models(df, ALL_FACTORS)
    for name, fc in all_forecasts.items():
        print(f"  {name}: {len(fc):,} stock-month predictions")

    # ── 4. Portfolio construction ─────────────────────────────────────────────
    print("\nForming long-only portfolios …")
    all_portfolios = form_all_portfolios(all_forecasts, df)

    # ── 5. Benchmark series ───────────────────────────────────────────────────
    bench = None
    if BENCHMARK_COL in df.columns:
        bench = (df.drop_duplicates(DATE_COL)
                   .set_index(DATE_COL)[BENCHMARK_COL])

    # ── 6. Performance table ──────────────────────────────────────────────────
    print("\n── Performance Comparison ──────────────────────────────────────────")
    results = compare_models(all_portfolios, all_forecasts, bench)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(results.to_string())

    results.to_csv("results/performance_table.csv")
    save_all(all_portfolios, all_forecasts, bench)
    print("\nDone. Results written to results/")


if __name__ == "__main__":
    main()
