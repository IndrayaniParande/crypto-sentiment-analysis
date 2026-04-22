import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")


def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    dist = (
        df["fg_class"]
        .value_counts()
        .rename_axis("sentiment")
        .reset_index(name="trade_count")
    )
    dist["pct"] = (dist["trade_count"] / dist["trade_count"].sum() * 100).round(2)
    order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    dist["sentiment"] = pd.Categorical(dist["sentiment"], categories=order, ordered=True)
    return dist.sort_values("sentiment").reset_index(drop=True)



def pnl_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:

    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()

    agg = (
        closing.groupby("fg_class")["closed_pnl"]
        .agg(
            trade_count="count",
            total_pnl="sum",
            mean_pnl="mean",
            median_pnl="median",
            std_pnl="std",
            min_pnl="min",
            max_pnl="max",
        )
        .reset_index()
        .rename(columns={"fg_class": "sentiment"})
    )

    order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    agg["sentiment"] = pd.Categorical(agg["sentiment"], categories=order, ordered=True)
    return agg.sort_values("sentiment").reset_index(drop=True)



def win_rate_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate (% of trades with PnL > 0) per sentiment class."""
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()
    closing = closing[closing["fg_class"].notna()]

    grouped = closing.groupby("fg_class").agg(
        total_trades=("win_flag", "count"),
        wins=("win_flag", "sum"),
        losses=("loss_flag", "sum"),
    ).reset_index().rename(columns={"fg_class": "sentiment"})

    grouped["win_rate"]  = (grouped["wins"]   / grouped["total_trades"] * 100).round(2)
    grouped["loss_rate"] = (grouped["losses"] / grouped["total_trades"] * 100).round(2)

    order = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
    grouped["sentiment"] = pd.Categorical(grouped["sentiment"], categories=order, ordered=True)
    return grouped.sort_values("sentiment").reset_index(drop=True)



def top_trader_profiles(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Identify the top N most profitable traders and show their preferred
    sentiment regime (the classification with highest total PnL for them).
    """
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()


    overall = (
        closing.groupby("account")
        .agg(
            total_pnl=("closed_pnl", "sum"),
            total_trades=("closed_pnl", "count"),
            win_rate=("win_flag", "mean"),
            avg_size_usd=("size_usd", "mean"),
        )
        .reset_index()
    )
    overall["win_rate"] = (overall["win_rate"] * 100).round(2)

    top = overall.nlargest(top_n, "total_pnl").copy()


    best_regime = (
        closing[closing["account"].isin(top["account"])]
        .groupby(["account", "fg_class"])["closed_pnl"]
        .sum()
        .reset_index()
        .sort_values("closed_pnl", ascending=False)
        .drop_duplicates("account")
        .rename(columns={"fg_class": "best_sentiment", "closed_pnl": "pnl_in_best_regime"})
    )

    top = top.merge(best_regime[["account", "best_sentiment"]], on="account", how="left")
    return top.reset_index(drop=True)



def monthly_pnl(df: pd.DataFrame) -> pd.DataFrame:
    """Total PnL and trade count by month."""
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()
    return (
        closing.groupby("month")
        .agg(total_pnl=("closed_pnl", "sum"), trade_count=("closed_pnl", "count"))
        .reset_index()
    )


def pnl_by_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
    """PnL statistics by day of week."""
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()
    day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    agg = (
        closing.groupby("day_of_week")
        .agg(total_pnl=("closed_pnl", "sum"),
             mean_pnl=("closed_pnl", "mean"),
             trade_count=("closed_pnl", "count"),
             win_rate=("win_flag", "mean"))
        .reset_index()
    )
    agg["day_name"] = agg["day_of_week"].map(day_map)
    agg["win_rate"] = (agg["win_rate"] * 100).round(2)
    return agg


def hourly_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Trade count and mean PnL by hour of day."""
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()
    return (
        closing.groupby("hour")
        .agg(trade_count=("closed_pnl", "count"),
             mean_pnl=("closed_pnl", "mean"),
             total_pnl=("closed_pnl", "sum"))
        .reset_index()
        .sort_values("hour")
    )



def volume_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Average and total trade size (USD) per sentiment class."""
    return (
        df[df["fg_class"].notna()]
        .groupby("fg_class")
        .agg(
            total_volume_usd=("size_usd", "sum"),
            avg_trade_size=("size_usd", "mean"),
            trade_count=("size_usd", "count"),
        )
        .reset_index()
        .rename(columns={"fg_class": "sentiment"})
    )


def top_coins_by_pnl(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Most profitable coins overall."""
    closing = df[df["is_closing"]].copy() if "is_closing" in df.columns else df.copy()
    return (
        closing.groupby("coin")
        .agg(total_pnl=("closed_pnl", "sum"),
             trade_count=("closed_pnl", "count"),
             win_rate=("win_flag", "mean"))
        .reset_index()
        .assign(win_rate=lambda x: (x["win_rate"] * 100).round(2))
        .nlargest(top_n, "total_pnl")
        .reset_index(drop=True)
    )


def coin_sentiment_heatmap_data(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Pivot: top N coins × sentiment class → mean PnL.
    Suitable for seaborn heatmap.
    """
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns \
        else df[df["fg_class"].notna()].copy()

    top_coins = (
        closing.groupby("coin")["closed_pnl"].sum()
        .nlargest(top_n).index.tolist()
    )

    pivot = (
        closing[closing["coin"].isin(top_coins)]
        .groupby(["coin", "fg_class"])["closed_pnl"]
        .mean()
        .unstack("fg_class")
        .fillna(0)
    )
    return pivot



def daily_correlation(df: pd.DataFrame) -> dict:
    """
    Pearson & Spearman correlation between daily Fear/Greed value
    and aggregate daily closed PnL.
    """
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns \
        else df[df["fg_class"].notna()].copy()

    daily = (
        closing.groupby("date")
        .agg(daily_pnl=("closed_pnl", "sum"), fg_value=("fg_value", "first"))
        .dropna()
    )

    pearson_r, pearson_p   = stats.pearsonr(daily["fg_value"], daily["daily_pnl"])
    spearman_r, spearman_p = stats.spearmanr(daily["fg_value"], daily["daily_pnl"])

    return {
        "pearson_r":   round(pearson_r, 4),
        "pearson_p":   round(pearson_p, 4),
        "spearman_r":  round(spearman_r, 4),
        "spearman_p":  round(spearman_p, 4),
        "n_days":      len(daily),
    }


def anova_pnl_by_sentiment(df: pd.DataFrame) -> dict:
    closing = df[df["is_closing"] & df["fg_class"].notna()].copy() \
        if "is_closing" in df.columns \
        else df[df["fg_class"].notna()].copy()

    groups = [
        grp["closed_pnl"].dropna().values
        for _, grp in closing.groupby("fg_class")
        if len(grp) > 1
    ]

    f_stat, p_value = stats.f_oneway(*groups)
    return {"F_statistic": round(f_stat, 4), "p_value": round(p_value, 6)}



def build_strategy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine win-rate and mean PnL per sentiment class
    into a single concise strategy recommendation table.
    """
    wr  = win_rate_by_sentiment(df)[["sentiment", "win_rate", "total_trades"]]
    pnl = pnl_by_sentiment(df)[["sentiment", "mean_pnl", "total_pnl"]]

    summary = wr.merge(pnl, on="sentiment")
    summary["signal"] = summary.apply(_strategy_signal, axis=1)
    return summary


def _strategy_signal(row) -> str:
    wr  = row["win_rate"]
    pnl = row["mean_pnl"]
    if wr >= 55 and pnl > 0:
        return " Strong BUY signal"
    elif wr >= 50 and pnl > 0:
        return " Moderate opportunity"
    elif wr < 45 or pnl < 0:
        return " Caution / reduce exposure"
    else:
        return " Neutral"


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_loader   import load_all
    from src.preprocessing import run_pipeline

    trades, sentiment = load_all()
    master = run_pipeline(trades, sentiment)

    print("\n=== Sentiment Distribution ===")
    print(sentiment_distribution(master))

    print("\n=== PnL by Sentiment ===")
    print(pnl_by_sentiment(master))

    print("\n=== Win Rate by Sentiment ===")
    print(win_rate_by_sentiment(master))

    print("\n=== Daily Correlation ===")
    print(daily_correlation(master))

    print("\n=== ANOVA ===")
    print(anova_pnl_by_sentiment(master))

    print("\n=== Strategy Summary ===")
    print(build_strategy_summary(master))
