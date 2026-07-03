"""
visualization.py
-----------------
Generates every chart used in the report/notebook/presentation and saves
them as PNG files into outputs/charts/.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 10

REGIME_COLORS = {"Fear": "#C0392B", "Greed": "#1E8449", "Neutral": "#7F8C8D", "Unknown": "#BDC3C7"}
REGIME_ORDER = ["Fear", "Neutral", "Greed"]


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def chart_sentiment_timeline(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(11, 4))
    dm = daily_market.dropna(subset=["sentiment_value"])
    ax.plot(pd.to_datetime(dm["date"]), dm["sentiment_value"], color="#34495E", lw=1)
    ax.axhline(50, color="gray", ls="--", lw=0.8)
    ax.set_title("Bitcoin Fear/Greed Index Over Time (Trading Window)")
    ax.set_ylabel("Sentiment Value (0=Extreme Fear, 100=Extreme Greed)")
    ax.set_xlabel("Date")
    _save(fig, os.path.join(out_dir, "01_sentiment_timeline.png"))


def chart_pnl_by_regime(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    data = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)]
    sns.boxplot(data=data, x="sentiment_regime", y="net_pnl", order=REGIME_ORDER,
                palette=REGIME_COLORS, ax=ax, showfliers=False)
    ax.set_title("Daily Market Net PnL Distribution: Fear vs Neutral vs Greed")
    ax.set_xlabel("Sentiment Regime")
    ax.set_ylabel("Daily Net PnL (USD)")
    _save(fig, os.path.join(out_dir, "02_pnl_by_regime_boxplot.png"))


def chart_avg_pnl_winrate_bar(daily_market, out_dir):
    summary = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)].groupby(
        "sentiment_regime")[["net_pnl", "win_rate"]].mean().reindex(REGIME_ORDER)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(summary.index, summary["net_pnl"], color=[REGIME_COLORS[r] for r in summary.index])
    axes[0].set_title("Avg Daily Net PnL by Sentiment")
    axes[0].set_ylabel("Avg Net PnL (USD)")

    axes[1].bar(summary.index, summary["win_rate"] * 100, color=[REGIME_COLORS[r] for r in summary.index])
    axes[1].set_title("Avg Win Rate by Sentiment")
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_ylim(0, 100)

    fig.suptitle("Trader Performance by Market Sentiment", fontweight="bold")
    _save(fig, os.path.join(out_dir, "03_avg_pnl_winrate_by_sentiment.png"))


def chart_trade_frequency_by_regime(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    data = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)]
    sns.boxplot(data=data, x="sentiment_regime", y="trades_per_trader", order=REGIME_ORDER,
                palette=REGIME_COLORS, ax=ax, showfliers=False)
    ax.set_title("Trades per Active Trader by Sentiment Regime")
    ax.set_xlabel("Sentiment Regime")
    ax.set_ylabel("Trades per Trader per Day")
    _save(fig, os.path.join(out_dir, "04_trade_frequency_by_regime.png"))


def chart_long_short_by_regime(daily_market, out_dir):
    summary = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)].groupby(
        "sentiment_regime")[["buy_count", "sell_count"]].sum().reindex(REGIME_ORDER)
    summary_pct = summary.div(summary.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    summary_pct.plot(kind="bar", stacked=True, ax=ax, color=["#2E86C1", "#E67E22"])
    ax.set_title("Buy vs Sell Share of Trades by Sentiment Regime")
    ax.set_ylabel("Share of Trades (%)")
    ax.set_xlabel("Sentiment Regime")
    ax.legend(["Buy", "Sell"])
    plt.xticks(rotation=0)
    _save(fig, os.path.join(out_dir, "05_long_short_by_regime.png"))


def chart_trade_size_by_regime(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    data = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)]
    sns.violinplot(data=data, x="sentiment_regime", y="avg_trade_size_usd", order=REGIME_ORDER,
                   palette=REGIME_COLORS, ax=ax, cut=0)
    ax.set_title("Average Trade Size by Sentiment Regime")
    ax.set_xlabel("Sentiment Regime")
    ax.set_ylabel("Avg Trade Size (USD)")
    ax.set_yscale("log")
    _save(fig, os.path.join(out_dir, "06_trade_size_by_regime.png"))


def chart_cross_margin_by_regime(daily_market, out_dir):
    summary = daily_market[daily_market["sentiment_regime"].isin(REGIME_ORDER)].groupby(
        "sentiment_regime")["cross_margin_share"].mean().reindex(REGIME_ORDER) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(summary.index, summary.values, color=[REGIME_COLORS[r] for r in summary.index])
    ax.set_title("Cross-Margin Usage Share by Sentiment\n(Proxy for Risk/Leverage Appetite)")
    ax.set_ylabel("Share of Trades Using Cross Margin (%)")
    ax.set_ylim(0, 100)
    _save(fig, os.path.join(out_dir, "07_cross_margin_share_by_regime.png"))


def chart_cumulative_pnl(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dm = daily_market.sort_values("date")
    dates = pd.to_datetime(dm["date"])
    ax.plot(dates, dm["cum_net_pnl"], color="#2C3E50", lw=1.3)
    for regime, color in REGIME_COLORS.items():
        if regime == "Unknown":
            continue
        mask = dm["sentiment_regime"] == regime
        ax.scatter(dates[mask], dm.loc[mask, "cum_net_pnl"], s=6, color=color, alpha=0.5, label=regime)
    ax.set_title("Cumulative Net PnL Over Time, Colored by Sentiment Regime on That Day")
    ax.set_ylabel("Cumulative Net PnL (USD)")
    ax.legend(loc="upper left")
    _save(fig, os.path.join(out_dir, "08_cumulative_pnl_timeline.png"))


def chart_drawdown(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(11, 3.5))
    dm = daily_market.sort_values("date")
    ax.fill_between(pd.to_datetime(dm["date"]), dm["drawdown_proxy"], 0, color="#C0392B", alpha=0.5)
    ax.set_title("Drawdown Proxy (Cumulative PnL vs Running Peak)")
    ax.set_ylabel("Drawdown (USD)")
    _save(fig, os.path.join(out_dir, "09_drawdown_proxy.png"))


def chart_leverage_distribution(account_summary, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(account_summary["avg_cross_margin_share"] * 100, bins=15, color="#8E44AD", edgecolor="white")
    ax.set_title("Distribution of Cross-Margin Usage Across Traders\n(Leverage/Risk-Appetite Proxy)")
    ax.set_xlabel("Avg Share of Trades Using Cross Margin (%)")
    ax.set_ylabel("Number of Traders")
    _save(fig, os.path.join(out_dir, "10_leverage_proxy_distribution.png"))


def chart_segment_pnl(account_summary, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, seg_col, title in zip(
        axes,
        ["frequency_segment", "size_segment", "consistency_segment"],
        ["Frequency Segment", "Trade-Size Segment", "Consistency Segment"],
    ):
        seg_summary = account_summary.groupby(seg_col)["total_net_pnl"].mean()
        ax.bar(seg_summary.index, seg_summary.values, color=["#2874A6", "#CA6F1E"])
        ax.set_title(title)
        ax.set_ylabel("Avg Total Net PnL (USD)")
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Average Trader PnL by Behavioral Segment", fontweight="bold")
    _save(fig, os.path.join(out_dir, "11_segment_avg_pnl.png"))


def chart_segment_scatter(account_summary, out_dir):
    fig, ax = plt.subplots(figsize=(8, 6))
    sizes = (account_summary["total_volume_usd"] / account_summary["total_volume_usd"].max() * 400 + 20)
    scatter = ax.scatter(
        account_summary["trades_per_active_day"],
        account_summary["overall_win_rate"] * 100,
        s=sizes,
        c=account_summary["total_net_pnl"],
        cmap="RdYlGn",
        edgecolor="black",
        alpha=0.8,
    )
    ax.set_xscale("log")
    ax.set_title("Trader Archetypes: Frequency vs Win Rate\n(bubble size = volume, color = total net PnL)")
    ax.set_xlabel("Trades per Active Day (log scale)")
    ax.set_ylabel("Overall Win Rate (%)")
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Total Net PnL (USD)")
    _save(fig, os.path.join(out_dir, "12_trader_archetype_scatter.png"))


def chart_top_coins(merged, out_dir):
    top = merged.groupby("coin")["size_usd"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index[::-1], top.values[::-1], color="#117A65")
    ax.set_title("Top 10 Coins by Total Traded Volume (USD)")
    ax.set_xlabel("Total Volume (USD)")
    _save(fig, os.path.join(out_dir, "13_top_coins_by_volume.png"))


def chart_sentiment_value_vs_pnl_scatter(daily_market, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    dm = daily_market.dropna(subset=["sentiment_value"])
    ax.scatter(dm["sentiment_value"], dm["net_pnl"], alpha=0.5, color="#2874A6", edgecolor="white", s=25)
    z = np.polyfit(dm["sentiment_value"], dm["net_pnl"], 1)
    xs = np.linspace(dm["sentiment_value"].min(), dm["sentiment_value"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color="#C0392B", lw=2, label=f"trend (slope={z[0]:.1f})")
    ax.axvline(50, color="gray", ls="--", lw=0.8)
    ax.set_title("Sentiment Value vs Daily Market Net PnL")
    ax.set_xlabel("Fear/Greed Index Value")
    ax.set_ylabel("Daily Net PnL (USD)")
    ax.legend()
    _save(fig, os.path.join(out_dir, "14_sentiment_value_vs_pnl_scatter.png"))


def generate_all_charts(daily_market, account_summary, merged, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    chart_sentiment_timeline(daily_market, out_dir)
    chart_pnl_by_regime(daily_market, out_dir)
    chart_avg_pnl_winrate_bar(daily_market, out_dir)
    chart_trade_frequency_by_regime(daily_market, out_dir)
    chart_long_short_by_regime(daily_market, out_dir)
    chart_trade_size_by_regime(daily_market, out_dir)
    chart_cross_margin_by_regime(daily_market, out_dir)
    chart_cumulative_pnl(daily_market, out_dir)
    chart_drawdown(daily_market, out_dir)
    chart_leverage_distribution(account_summary, out_dir)
    chart_segment_pnl(account_summary, out_dir)
    chart_segment_scatter(account_summary, out_dir)
    chart_top_coins(merged, out_dir)
    chart_sentiment_value_vs_pnl_scatter(daily_market, out_dir)
    print(f"Saved 14 charts to {out_dir}")


if __name__ == "__main__":
    import preprocessing as prep
    import metrics as met

    fg_raw, trades_raw = prep.load_raw_data()
    fg_clean = prep.clean_fear_greed(fg_raw)
    trades_clean = prep.clean_trades(trades_raw)
    merged = prep.merge_datasets(trades_clean, fg_clean)

    daily_account = met.build_daily_account_metrics(merged)
    daily_market = met.build_daily_market_metrics(daily_account, merged)
    account_summary = met.build_account_summary(daily_account)

    generate_all_charts(daily_market, account_summary, merged, "../outputs/charts")
