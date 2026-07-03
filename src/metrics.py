"""
metrics.py
----------
Builds the core analytical tables used throughout the project:
  - daily_account_metrics: one row per (account, date)
  - daily_market_metrics: one row per date (aggregated across all accounts)
  - account_summary: one row per account (lifetime stats, used for segmentation)
"""

import pandas as pd
import numpy as np


def build_daily_account_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw fills into one row per (account, date)."""
    g = merged.groupby(["account", "date"])

    out = g.agg(
        trades_count=("trade_id", "count"),
        closing_trades=("is_closing_trade", "sum"),
        wins=("is_win", "sum"),
        gross_pnl=("closed_pnl", "sum"),
        fees_paid=("fee", "sum"),
        net_pnl=("net_pnl", "sum"),
        avg_trade_size_usd=("size_usd", "mean"),
        total_volume_usd=("size_usd", "sum"),
        buy_count=("side", lambda s: (s == "BUY").sum()),
        sell_count=("side", lambda s: (s == "SELL").sum()),
        cross_margin_share=("is_cross_margin", "mean"),
        sentiment_regime=("sentiment_regime", "first"),
        sentiment_value=("sentiment_value", "first"),
    ).reset_index()

    out["win_rate"] = np.where(out["closing_trades"] > 0, out["wins"] / out["closing_trades"], np.nan)
    out["long_short_ratio"] = np.where(
        out["sell_count"] > 0, out["buy_count"] / out["sell_count"], out["buy_count"]
    )
    return out


def build_daily_market_metrics(daily_account: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    """Aggregate across all accounts into one row per calendar date (market-wide view)."""
    g = merged.groupby("date")

    out = g.agg(
        active_traders=("account", "nunique"),
        trades_count=("trade_id", "count"),
        closing_trades=("is_closing_trade", "sum"),
        wins=("is_win", "sum"),
        gross_pnl=("closed_pnl", "sum"),
        net_pnl=("net_pnl", "sum"),
        total_volume_usd=("size_usd", "sum"),
        avg_trade_size_usd=("size_usd", "mean"),
        buy_count=("side", lambda s: (s == "BUY").sum()),
        sell_count=("side", lambda s: (s == "SELL").sum()),
        cross_margin_share=("is_cross_margin", "mean"),
        sentiment_regime=("sentiment_regime", "first"),
        sentiment_value=("sentiment_value", "first"),
        sentiment_label=("sentiment_label", "first"),
    ).reset_index()

    out["win_rate"] = np.where(out["closing_trades"] > 0, out["wins"] / out["closing_trades"], np.nan)
    out["long_short_ratio"] = np.where(
        out["sell_count"] > 0, out["buy_count"] / out["sell_count"], out["buy_count"]
    )
    out["trades_per_trader"] = out["trades_count"] / out["active_traders"]
    out = out.sort_values("date").reset_index(drop=True)

    # Drawdown proxy: rolling cumulative net PnL and its running peak-to-trough gap
    out["cum_net_pnl"] = out["net_pnl"].cumsum()
    running_max = out["cum_net_pnl"].cummax()
    out["drawdown_proxy"] = out["cum_net_pnl"] - running_max
    return out


def build_account_summary(daily_account: pd.DataFrame) -> pd.DataFrame:
    """One row per account: lifetime stats used to build behavioral segments."""
    g = daily_account.groupby("account")

    summary = g.agg(
        active_days=("date", "nunique"),
        total_trades=("trades_count", "sum"),
        total_closing_trades=("closing_trades", "sum"),
        total_wins=("wins", "sum"),
        total_net_pnl=("net_pnl", "sum"),
        total_gross_pnl=("gross_pnl", "sum"),
        total_volume_usd=("total_volume_usd", "sum"),
        avg_trade_size_usd=("avg_trade_size_usd", "mean"),
        avg_cross_margin_share=("cross_margin_share", "mean"),
        pnl_std=("net_pnl", "std"),
    ).reset_index()

    summary["overall_win_rate"] = np.where(
        summary["total_closing_trades"] > 0,
        summary["total_wins"] / summary["total_closing_trades"],
        np.nan,
    )
    summary["trades_per_active_day"] = summary["total_trades"] / summary["active_days"]
    summary["pnl_std"] = summary["pnl_std"].fillna(0)

    # --- Segment 1: trading frequency ---
    freq_median = summary["trades_per_active_day"].median()
    summary["frequency_segment"] = np.where(
        summary["trades_per_active_day"] >= freq_median, "Frequent Trader", "Infrequent Trader"
    )

    # --- Segment 2: margin usage (proxy for leverage/risk appetite; the raw
    # data has no explicit numeric leverage field, so cross-margin usage share
    # combined with average trade size is used as the closest available proxy) ---
    size_median = summary["avg_trade_size_usd"].median()
    summary["size_segment"] = np.where(
        summary["avg_trade_size_usd"] >= size_median, "High Trade-Size", "Low Trade-Size"
    )

    # --- Segment 3: consistency of returns ---
    pnl_cv = summary["pnl_std"] / summary["total_net_pnl"].abs().replace(0, np.nan)
    summary["consistency_segment"] = np.where(
        (summary["overall_win_rate"] >= summary["overall_win_rate"].median()) & (summary["total_net_pnl"] > 0),
        "Consistent Winner",
        "Inconsistent",
    )

    return summary.sort_values("total_net_pnl", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    import preprocessing as prep

    fg_raw, trades_raw = prep.load_raw_data()
    fg_clean = prep.clean_fear_greed(fg_raw)
    trades_clean = prep.clean_trades(trades_raw)
    merged = prep.merge_datasets(trades_clean, fg_clean)

    daily_account = build_daily_account_metrics(merged)
    daily_market = build_daily_market_metrics(daily_account, merged)
    account_summary = build_account_summary(daily_account)

    print(daily_account.shape, daily_market.shape, account_summary.shape)
    print(daily_market.groupby("sentiment_regime")[["net_pnl", "win_rate"]].mean())
