import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analysis import (
    sentiment_distribution,
    pnl_by_sentiment,
    win_rate_by_sentiment,
    top_trader_profiles,
    monthly_pnl,
    pnl_by_day_of_week,
    hourly_activity,
    volume_by_sentiment,
    top_coins_by_pnl,
    coin_sentiment_heatmap_data,
    daily_correlation,
    build_strategy_summary,
)

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

SENTIMENT_COLORS = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#bcbd22",
    "Greed":        "#2ca02c",
    "Extreme Greed":"#1a7a1a",
}
SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)


def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[visualization] Saved → {path}")
    return path


def plot_sentiment_distribution(df: pd.DataFrame) -> plt.Figure:
    dist = sentiment_distribution(df)
    colors = [SENTIMENT_COLORS.get(s, "#999") for s in dist["sentiment"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(dist["sentiment"], dist["trade_count"], color=colors, edgecolor="white", linewidth=0.8)

    for bar, pct in zip(bars, dist["pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 300,
                f"{pct:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_title("Trade Count by Market Sentiment (Fear & Greed Classification)", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment", fontsize=12)
    ax.set_ylabel("Number of Trades", fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    _save(fig, "01_sentiment_distribution.png")
    return fig


def plot_mean_pnl_by_sentiment(df: pd.DataFrame) -> plt.Figure:
    pnl = pnl_by_sentiment(df)
    colors = [SENTIMENT_COLORS.get(s, "#999") for s in pnl["sentiment"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(pnl["sentiment"], pnl["mean_pnl"], color=colors, edgecolor="white")

    for bar, val in zip(bars, pnl["mean_pnl"]):
        y = bar.get_height() + (5 if val >= 0 else -15)
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f"${val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.axhline(0, color="white", linewidth=1, linestyle="--", alpha=0.6)
    ax.set_title("Mean Closed PnL per Trade by Market Sentiment", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Mean Closed PnL (USD)")
    plt.tight_layout()
    _save(fig, "02_mean_pnl_by_sentiment.png")
    return fig


def plot_win_rate_by_sentiment(df: pd.DataFrame) -> plt.Figure:
    wr = win_rate_by_sentiment(df)

    x = np.arange(len(wr))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width/2, wr["win_rate"],  width, label="Win Rate %",  color="#2ca02c", alpha=0.85)
    b2 = ax.bar(x + width/2, wr["loss_rate"], width, label="Loss Rate %", color="#d62728", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(wr["sentiment"], rotation=15, ha="right")
    ax.set_title("Win Rate vs Loss Rate by Market Sentiment", fontsize=14, pad=15)
    ax.set_ylabel("Rate (%)")
    ax.axhline(50, color="yellow", linewidth=1.2, linestyle="--", alpha=0.8, label="50% baseline")
    ax.legend()
    plt.tight_layout()
    _save(fig, "03_win_rate_by_sentiment.png")
    return fig


def plot_total_pnl_by_sentiment(df: pd.DataFrame) -> plt.Figure:
    pnl = pnl_by_sentiment(df)
    colors = [SENTIMENT_COLORS.get(s, "#999") for s in pnl["sentiment"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(pnl["sentiment"], pnl["total_pnl"] / 1e6, color=colors, edgecolor="white")

    for bar, val in zip(bars, pnl["total_pnl"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1 * np.sign(val),
                f"${val/1e6:.2f}M", ha="center", va="bottom", fontsize=9)

    ax.axhline(0, color="white", linewidth=1, linestyle="--", alpha=0.6)
    ax.set_title("Total Closed PnL by Market Sentiment (Closing Trades)", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Total Closed PnL (USD Millions)")
    plt.tight_layout()
    _save(fig, "04_total_pnl_by_sentiment.png")
    return fig


def plot_monthly_pnl(df: pd.DataFrame) -> plt.Figure:
    monthly = monthly_pnl(df)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax1 = plt.subplots(figsize=(12, 5))
    color_bar = "#5b9bd5"
    ax1.bar(monthly["month"], monthly["total_pnl"] / 1e6,
            color=color_bar, alpha=0.7, label="Total PnL (M)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Total PnL (USD Millions)", color=color_bar)
    ax1.tick_params(axis="y", labelcolor=color_bar)
    ax1.set_xticks(monthly["month"])
    ax1.set_xticklabels([month_names[m-1] for m in monthly["month"]], rotation=45)

    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["trade_count"],
             color="#ff7f0e", marker="o", linewidth=2, label="Trade Count")
    ax2.set_ylabel("Trade Count", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    ax1.set_title("Monthly PnL & Trade Activity (2024)", fontsize=14, pad=15)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    plt.tight_layout()
    _save(fig, "05_monthly_pnl.png")
    return fig


def plot_dow_sentiment_heatmap(df: pd.DataFrame) -> plt.Figure:
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns else df[df["fg_class"].notna()].copy()

    day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    closing["day_name"] = closing["day_of_week"].map(day_map)

    pivot = (
        closing.groupby(["day_name", "fg_class"])["closed_pnl"]
        .mean()
        .unstack("fg_class")
        .reindex(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
        .reindex(columns=SENTIMENT_ORDER)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, center=0,
                cbar_kws={"label": "Mean PnL (USD)"})
    ax.set_title("Mean PnL Heatmap: Day of Week × Market Sentiment", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Day of Week")
    plt.tight_layout()
    _save(fig, "06_dow_sentiment_heatmap.png")
    return fig


def plot_top_coins(df: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    coins = top_coins_by_pnl(df, top_n)
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in coins["total_pnl"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(coins["coin"][::-1], coins["total_pnl"][::-1] / 1e3,
                   color=colors[::-1], edgecolor="white", height=0.7)
    ax.set_title(f"Top {top_n} Coins by Total Closed PnL", fontsize=14, pad=15)
    ax.set_xlabel("Total PnL (USD Thousands)")
    ax.set_ylabel("Coin")
    ax.axvline(0, color="white", linewidth=1, linestyle="--", alpha=0.6)
    plt.tight_layout()
    _save(fig, "07_top_coins_pnl.png")
    return fig


def plot_coin_sentiment_heatmap(df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    pivot = coin_sentiment_heatmap_data(df, top_n)
    pivot = pivot.reindex(columns=[c for c in SENTIMENT_ORDER if c in pivot.columns])

    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, center=0,
                cbar_kws={"label": "Mean PnL (USD)"})
    ax.set_title(f"Mean PnL Heatmap: Top {top_n} Coins × Sentiment", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Coin")
    plt.tight_layout()
    _save(fig, "08_coin_sentiment_heatmap.png")
    return fig


def plot_pnl_boxplot(df: pd.DataFrame) -> plt.Figure:
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns else df[df["fg_class"].notna()].copy()


    p1, p99 = closing["closed_pnl"].quantile([0.01, 0.99])
    capped = closing[closing["closed_pnl"].between(p1, p99)]

    order = [s for s in SENTIMENT_ORDER if s in capped["fg_class"].unique()]
    palette = {s: SENTIMENT_COLORS[s] for s in order}

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=capped, x="fg_class", y="closed_pnl",
                order=order, palette=palette, ax=ax,
                width=0.5, flierprops={"marker": ".", "alpha": 0.3})
    ax.axhline(0, color="white", linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_title("PnL Distribution by Market Sentiment (1st–99th Percentile)", fontsize=14, pad=15)
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Closed PnL (USD)")
    plt.tight_layout()
    _save(fig, "09_pnl_boxplot_by_sentiment.png")
    return fig


def plot_daily_correlation(df: pd.DataFrame) -> plt.Figure:
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns else df[df["fg_class"].notna()].copy()

    daily = (
        closing.groupby("date")
        .agg(daily_pnl=("closed_pnl", "sum"), fg_value=("fg_value", "first"))
        .dropna()
        .reset_index()
    )

    corr_info = daily_correlation(df)

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(daily["fg_value"], daily["daily_pnl"] / 1e3,
                    alpha=0.5, c=daily["fg_value"], cmap="RdYlGn", edgecolors="none", s=50)
    plt.colorbar(sc, ax=ax, label="Fear & Greed Value")

    m, b = np.polyfit(daily["fg_value"], daily["daily_pnl"] / 1e3, 1)
    x_line = np.linspace(daily["fg_value"].min(), daily["fg_value"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="white", linewidth=2, linestyle="--", alpha=0.8)

    ax.set_xlabel("Fear & Greed Index Value (0=Extreme Fear, 100=Extreme Greed)")
    ax.set_ylabel("Total Daily PnL (USD Thousands)")
    ax.set_title(
        f"Daily Fear & Greed vs Daily PnL\n"
        f"Pearson r = {corr_info['pearson_r']:.3f}  |  "
        f"Spearman ρ = {corr_info['spearman_r']:.3f}  (n={corr_info['n_days']} days)",
        fontsize=13, pad=15
    )
    plt.tight_layout()
    _save(fig, "10_daily_correlation_scatter.png")
    return fig

def plot_hourly_activity(df: pd.DataFrame) -> plt.Figure:
    hourly = hourly_activity(df)

    fig, ax1 = plt.subplots(figsize=(13, 5))
    ax1.bar(hourly["hour"], hourly["trade_count"],
            color="#5b9bd5", alpha=0.7, label="Trade Count")
    ax1.set_xlabel("Hour of Day (IST)")
    ax1.set_ylabel("Trade Count", color="#5b9bd5")
    ax1.tick_params(axis="y", labelcolor="#5b9bd5")
    ax1.set_xticks(range(0, 24))

    ax2 = ax1.twinx()
    ax2.plot(hourly["hour"], hourly["mean_pnl"],
             color="#ff7f0e", marker="o", linewidth=2, label="Mean PnL")
    ax2.set_ylabel("Mean PnL (USD)", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")

    ax1.set_title("Hourly Trading Activity & Mean PnL (IST)", fontsize=14, pad=15)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    plt.tight_layout()
    _save(fig, "11_hourly_activity.png")
    return fig


def plot_cumulative_pnl_timeline(df: pd.DataFrame) -> plt.Figure:
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns else df[df["fg_class"].notna()].copy()

    daily_bucket = (
        closing.groupby(["trade_date", "sentiment_bucket"])["closed_pnl"]
        .sum()
        .unstack("sentiment_bucket")
        .fillna(0)
        .sort_index()
        .cumsum()
    )

    bucket_colors = {"Fear": "#d62728", "Neutral": "#bcbd22", "Greed": "#2ca02c", "Unknown": "#999"}

    fig, ax = plt.subplots(figsize=(13, 6))
    for col in daily_bucket.columns:
        ax.plot(daily_bucket.index, daily_bucket[col] / 1e6,
                label=col, color=bucket_colors.get(col, "#aaa"), linewidth=2)

    ax.axhline(0, color="white", linewidth=1, linestyle="--", alpha=0.5)
    ax.set_title("Cumulative PnL Over Time by Sentiment Bucket (2024)", fontsize=14, pad=15)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL (USD Millions)")
    ax.legend(title="Sentiment Bucket")
    plt.tight_layout()
    _save(fig, "12_cumulative_pnl_timeline.png")
    return fig



def save_all_plots(df: pd.DataFrame) -> None:
    """Generate and save every plot to outputs/plots/."""
    print("[visualization] Generating all plots …")
    plot_sentiment_distribution(df)
    plot_mean_pnl_by_sentiment(df)
    plot_win_rate_by_sentiment(df)
    plot_total_pnl_by_sentiment(df)
    plot_monthly_pnl(df)
    plot_dow_sentiment_heatmap(df)
    plot_top_coins(df)
    plot_coin_sentiment_heatmap(df)
    plot_pnl_boxplot(df)
    plot_daily_correlation(df)
    plot_hourly_activity(df)
    plot_cumulative_pnl_timeline(df)
    print("[visualization] All plots saved.")


if __name__ == "__main__":
    from src.data_loader   import load_all
    from src.preprocessing import run_pipeline

    trades, sentiment = load_all()
    master = run_pipeline(trades, sentiment)
    save_all_plots(master)
