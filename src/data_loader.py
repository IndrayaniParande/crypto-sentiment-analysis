import pandas as pd
import os


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
HISTORICAL_PATH = os.path.join(DATA_DIR, "historical_data.csv")
FEAR_GREED_PATH = os.path.join(DATA_DIR, "fear_greed_index.csv")


def load_historical_data(path: str = HISTORICAL_PATH) -> pd.DataFrame:
    """
    Load Hyperliquid historical trader data.

    Returns
    -------
    pd.DataFrame with parsed timestamps and cleaned column names.
    """
    df = pd.read_csv(path)


    df.rename(columns={
        "Account":          "account",
        "Coin":             "coin",
        "Execution Price":  "exec_price",
        "Size Tokens":      "size_tokens",
        "Size USD":         "size_usd",
        "Side":             "side",
        "Timestamp IST":    "timestamp_ist",
        "Start Position":   "start_position",
        "Direction":        "direction",
        "Closed PnL":       "closed_pnl",
        "Transaction Hash": "tx_hash",
        "Order ID":         "order_id",
        "Crossed":          "crossed",
        "Fee":              "fee",
        "Trade ID":         "trade_id",
        "Timestamp":        "timestamp_unix",
    }, inplace=True)


    df["date"] = pd.to_datetime(df["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce").dt.date


    for col in ["exec_price", "size_tokens", "size_usd", "closed_pnl", "fee"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"[data_loader] historical_data  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"              date range : {df['date'].min()}  →  {df['date'].max()}")
    return df


def load_fear_greed_data(path: str = FEAR_GREED_PATH) -> pd.DataFrame:

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"]).dt.date


    sentiment_order = {
        "Extreme Fear": 1,
        "Fear":         2,
        "Neutral":      3,
        "Greed":        4,
        "Extreme Greed":5,
    }
    df["sentiment_score"] = df["classification"].map(sentiment_order)

    print(f"[data_loader] fear_greed_index →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"              date range : {df['date'].min()}  →  {df['date'].max()}")
    print(f"              classes    : {sorted(df['classification'].unique())}")
    return df


def load_all(
    historical_path: str = HISTORICAL_PATH,
    fear_greed_path: str = FEAR_GREED_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    trades_df    = load_historical_data(historical_path)
    sentiment_df = load_fear_greed_data(fear_greed_path)
    return trades_df, sentiment_df


if __name__ == "__main__":
    trades, sentiment = load_all()
    print("\n--- Trades sample ---")
    print(trades.head(3))
    print("\n--- Sentiment sample ---")
    print(sentiment.head(3))
