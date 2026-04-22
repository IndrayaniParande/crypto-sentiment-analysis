import os
import sys
import pandas as pd
from src.visualization import save_all_plots
from src.data_loader   import load_all
from src.preprocessing import run_pipeline

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.analysis      import (
    sentiment_distribution,
    pnl_by_sentiment,
    win_rate_by_sentiment,
    top_trader_profiles,
    daily_correlation,
    anova_pnl_by_sentiment,
    top_coins_by_pnl,
    build_strategy_summary,
    monthly_pnl,
    pnl_by_day_of_week,
)



DATA_DIR    = os.path.join(PROJECT_ROOT, "data")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "plots")
REPORT_DIR  = os.path.join(PROJECT_ROOT, "report")

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)
os.makedirs(REPORT_DIR,  exist_ok=True)

HISTORICAL_PATH  = os.path.join(DATA_DIR, "historical_data.csv")
FEAR_GREED_PATH  = os.path.join(DATA_DIR, "fear_greed_index.csv")
SUMMARY_CSV_PATH = os.path.join(OUTPUTS_DIR, "summary.csv")



def section(title: str) -> None:
    print("\n" + "═" * 65)
    print(f"  {title}")
    print("═" * 65)



def main():
    print("\nCrypto Sentiment Analysis Pipeline")

    section("STEP 1 — Loading Data")
    trades_raw, sentiment_raw = load_all(HISTORICAL_PATH, FEAR_GREED_PATH)

    section("STEP 2 — Preprocessing & Feature Engineering")
    master = run_pipeline(trades_raw, sentiment_raw)


    section("STEP 3 — Analysis Results")

    print("\n  Sentiment Distribution:")
    dist = sentiment_distribution(master)
    print(dist.to_string(index=False))

    print("\n PnL by Sentiment (Closing Trades Only):")
    pnl = pnl_by_sentiment(master)
    print(pnl[["sentiment","trade_count","mean_pnl","median_pnl","total_pnl"]].to_string(index=False))

    print("\n  Win Rate by Sentiment:")
    wr = win_rate_by_sentiment(master)
    print(wr[["sentiment","total_trades","win_rate","loss_rate"]].to_string(index=False))

    print("\n  Daily Correlation (Fear/Greed Index vs Daily PnL):")
    corr = daily_correlation(master)
    for k, v in corr.items():
        print(f"    {k}: {v}")

    print("\n  One-Way ANOVA (PnL across sentiment classes):")
    anova = anova_pnl_by_sentiment(master)
    print(f"    F = {anova['F_statistic']}  |  p = {anova['p_value']}")
    if anova["p_value"] < 0.05:
        print("   Statistically significant difference in mean PnL across sentiment classes (p < 0.05)")
    else:
        print("    No statistically significant difference detected (p ≥ 0.05)")

    print("\n  Top 10 Traders by Total PnL:")
    top_traders = top_trader_profiles(master, top_n=10)
    print(top_traders[["account","total_pnl","total_trades","win_rate","best_sentiment"]].to_string(index=False))

    print("\n  Top 15 Coins by Total PnL:")
    coins = top_coins_by_pnl(master, top_n=15)
    print(coins.to_string(index=False))

    print("\n  Monthly PnL Summary:")
    monthly = monthly_pnl(master)
    print(monthly.to_string(index=False))

    print("\n  PnL by Day of Week:")
    dow = pnl_by_day_of_week(master)
    print(dow[["day_name","trade_count","mean_pnl","win_rate"]].to_string(index=False))

    print("\n  Strategy Recommendations by Sentiment:")
    strategy = build_strategy_summary(master)
    print(strategy[["sentiment","win_rate","mean_pnl","total_trades","signal"]].to_string(index=False))

    section("STEP 4 — Saving Summary CSV")
    summary_frames = {
        "sentiment_distribution": dist,
        "pnl_by_sentiment":       pnl,
        "win_rate_by_sentiment":  wr,
        "strategy_summary":       strategy,
        "top_coins":              coins,
    }

    with pd.ExcelWriter(os.path.join(OUTPUTS_DIR, "summary.xlsx"), engine="openpyxl") as writer:
        for sheet_name, frame in summary_frames.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    strategy.to_csv(SUMMARY_CSV_PATH, index=False)
    print(f"  → summary.csv saved to {SUMMARY_CSV_PATH}")

    section("STEP 5 — Generating Visualisations")
    save_all_plots(master)
    print(f"  → All plots saved to {PLOTS_DIR}")

    section("PIPELINE COMPLETE ")
    print(f"\n  Outputs in  : {OUTPUTS_DIR}")
    print(f"  Plots in    : {PLOTS_DIR}")
    print(f"  Report dir  : {REPORT_DIR}")
    print(f"  See report/insights.md for written insights.\n")


if __name__ == "__main__":
    main()
