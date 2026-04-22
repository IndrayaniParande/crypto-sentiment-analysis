import pandas as pd
import numpy as np


def clean_trades(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()


    before = len(df)
    df.dropna(subset=["exec_price", "size_usd"], inplace=True)
    print(f"[preprocessing] Dropped {before - len(df):,} rows with null exec_price/size_usd")


    df["closed_pnl"].fillna(0, inplace=True)
    df["fee"].fillna(0, inplace=True)
    df["side"]      = df["side"].str.strip().str.upper()
    df["direction"] = df["direction"].str.strip().str.title()
    closing_keywords = {"Close Long", "Close Short", "Short > Long", "Long > Short"}
    df["is_closing"] = df["direction"].isin(closing_keywords)
    df["net_pnl"] = df["closed_pnl"] - df["fee"]

    df["outcome"] = np.where(
        df["closed_pnl"] > 0, "Win",
        np.where(df["closed_pnl"] < 0, "Loss", "Neutral")
    )

    print(f"[preprocessing] Clean trades shape: {df.shape}")
    return df


def clean_sentiment(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df.drop_duplicates(subset=["date"], keep="last", inplace=True)
    df = df[df["value"].between(0, 100)]
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[preprocessing] Clean sentiment shape: {df.shape}")
    return df



def merge_datasets(
    trades_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:

    sentiment_slim = sentiment_df[["date", "value", "classification", "sentiment_score"]].copy()
    sentiment_slim.rename(columns={
        "value":         "fg_value",
        "classification":"fg_class",
        "sentiment_score":"fg_score",
    }, inplace=True)

    merged = trades_df.merge(sentiment_slim, on="date", how="left")

    matched = merged["fg_class"].notna().sum()
    print(f"[preprocessing] Merged shape : {merged.shape}")
    print(f"                Matched rows : {matched:,} / {len(merged):,} "
          f"({matched/len(merged)*100:.1f}%)")
    return merged



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df["trade_date"]   = pd.to_datetime(df["date"])
    df["hour"]         = pd.to_datetime(df["timestamp_ist"],
                                        format="%d-%m-%Y %H:%M",
                                        errors="coerce").dt.hour
    df["day_of_week"]  = df["trade_date"].dt.dayofweek
    df["month"]        = df["trade_date"].dt.month

    df["pnl_per_usd"]  = np.where(
        df["size_usd"] > 0,
        df["closed_pnl"] / df["size_usd"],
        np.nan
    )

    try:
        df["size_bucket"] = pd.qcut(
            df["size_usd"],
            q=4,
            labels=["Small", "Medium", "Large", "Whale"],
            duplicates="drop",
        )
    except ValueError:
        df["size_bucket"] = "Unknown"

    def broad_sentiment(cls):
        if pd.isna(cls):
            return "Unknown"
        if "Fear" in cls:
            return "Fear"
        if "Greed" in cls:
            return "Greed"
        return "Neutral"

    df["sentiment_bucket"] = df["fg_class"].apply(broad_sentiment)
    df["win_flag"]  = (df["closed_pnl"] > 0).astype(int)
    df["loss_flag"] = (df["closed_pnl"] < 0).astype(int)

    print(f"[preprocessing] Features engineered. Final shape: {df.shape}")
    return df


def run_pipeline(
    trades_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> pd.DataFrame:
    trades_clean    = clean_trades(trades_df)
    sentiment_clean = clean_sentiment(sentiment_df)
    merged          = merge_datasets(trades_clean, sentiment_clean)
    final           = engineer_features(merged)
    return final


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_loader import load_all

    trades, sentiment = load_all()
    master = run_pipeline(trades, sentiment)
    print("\n--- Master DataFrame (first 3 rows) ---")
    print(master[["account", "coin", "closed_pnl", "fg_class",
                  "sentiment_bucket", "outcome", "win_flag"]].head(3))
