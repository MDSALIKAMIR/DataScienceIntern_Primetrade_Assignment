"""
preprocessing.py
-----------------
Loads, cleans, and merges the two raw datasets used in this project:

1. Bitcoin Fear/Greed sentiment index (fear_greed_index.csv)
2. Hyperliquid historical trader fills (historical_data.csv)

Author: Data Science Intern Assignment (Primetrade.ai)
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_raw_data(data_dir: str = DATA_DIR):
    """Load the two raw CSV files exactly as provided."""
    fg_path = os.path.join(data_dir, "fear_greed_index.csv")
    hist_path = os.path.join(data_dir, "historical_data.csv")

    fear_greed = pd.read_csv(fg_path)
    trades = pd.read_csv(hist_path)
    return fear_greed, trades


def profile_dataset(df: pd.DataFrame, name: str) -> dict:
    """Return a small profiling dictionary: shape, missing values, duplicates."""
    return {
        "dataset": name,
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def clean_fear_greed(fear_greed: pd.DataFrame) -> pd.DataFrame:
    """Clean the sentiment dataset and standardize the date column."""
    fg = fear_greed.copy()
    fg = fg.drop_duplicates()
    fg["date"] = pd.to_datetime(fg["date"]).dt.date
    fg = fg.dropna(subset=["date", "classification"])

    # Collapse the 5-way classification into a binary Fear/Greed regime,
    # which is what the assignment's core question (Fear vs Greed) requires,
    # while keeping the original 5-way label for finer-grained charts.
    fear_labels = {"Fear", "Extreme Fear"}
    greed_labels = {"Greed", "Extreme Greed"}

    def to_regime(c):
        if c in fear_labels:
            return "Fear"
        if c in greed_labels:
            return "Greed"
        return "Neutral"

    fg["sentiment_regime"] = fg["classification"].apply(to_regime)
    fg = fg.rename(columns={"classification": "sentiment_label", "value": "sentiment_value"})
    fg = fg[["date", "sentiment_value", "sentiment_label", "sentiment_regime"]]
    fg = fg.sort_values("date").reset_index(drop=True)
    return fg


def clean_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Hyperliquid trade-fill dataset.

    Note on timestamps: the raw file has two timestamp fields ("Timestamp" in
    epoch-ms and "Timestamp IST" as a formatted string). The epoch-ms field is
    corrupted in this export (it collapses to only 7 distinct calendar days),
    so "Timestamp IST" is used as the source of truth for dates throughout
    this project.
    """
    df = trades.copy()
    df = df.drop_duplicates()

    # Standardize column names to snake_case for easier downstream use
    df = df.rename(columns={
        "Account": "account",
        "Coin": "coin",
        "Execution Price": "execution_price",
        "Size Tokens": "size_tokens",
        "Size USD": "size_usd",
        "Side": "side",
        "Timestamp IST": "timestamp_ist",
        "Start Position": "start_position",
        "Direction": "direction",
        "Closed PnL": "closed_pnl",
        "Transaction Hash": "tx_hash",
        "Order ID": "order_id",
        "Crossed": "is_cross_margin",
        "Fee": "fee",
        "Trade ID": "trade_id",
        "Timestamp": "timestamp_raw_ms",
    })

    df["datetime"] = pd.to_datetime(df["timestamp_ist"], format="%d-%m-%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["datetime"])
    df["date"] = df["datetime"].dt.date

    # Drop rows with non-physical values
    df = df[df["size_usd"] >= 0]
    df = df[df["execution_price"] >= 0]

    # Net PnL after fees (fees are always a cost regardless of trade direction)
    df["net_pnl"] = df["closed_pnl"] - df["fee"]

    # A trade is a "closing" trade (i.e. realizes PnL) if closed_pnl != 0
    df["is_closing_trade"] = df["closed_pnl"] != 0
    df["is_win"] = df["closed_pnl"] > 0

    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def merge_datasets(trades_clean: pd.DataFrame, fg_clean: pd.DataFrame) -> pd.DataFrame:
    """Left-join trades onto the sentiment index at the daily grain."""
    merged = trades_clean.merge(fg_clean, on="date", how="left")
    # A handful of trading days may fall outside the sentiment index's
    # coverage window; these are flagged rather than silently dropped.
    merged["sentiment_regime"] = merged["sentiment_regime"].fillna("Unknown")
    return merged


if __name__ == "__main__":
    fg_raw, trades_raw = load_raw_data()
    print(profile_dataset(fg_raw, "fear_greed_index (raw)"))
    print(profile_dataset(trades_raw, "historical_data (raw)"))

    fg_clean = clean_fear_greed(fg_raw)
    trades_clean = clean_trades(trades_raw)
    merged = merge_datasets(trades_clean, fg_clean)

    print(profile_dataset(merged, "merged"))
    print(merged["sentiment_regime"].value_counts())
