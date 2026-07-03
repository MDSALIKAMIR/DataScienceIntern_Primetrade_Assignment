"""
analysis.py
-----------
Orchestrates the full pipeline: load -> clean -> merge -> metrics -> charts
-> tables -> ML model, and prints/saves the key statistical insights that
back the write-up in README.md / report.pdf.
"""

import os
import json
import pandas as pd
from scipy import stats

import preprocessing as prep
import metrics as met
import visualization as viz
import ml_model as ml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")
TABLES_DIR = os.path.join(BASE_DIR, "outputs", "tables")


def run_pipeline():
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print("=" * 70)
    print("STEP 1: Loading raw data")
    fg_raw, trades_raw = prep.load_raw_data()
    profile_fg = prep.profile_dataset(fg_raw, "fear_greed_index (raw)")
    profile_tr = prep.profile_dataset(trades_raw, "historical_data (raw)")
    print(profile_fg)
    print(profile_tr)

    print("\nSTEP 2: Cleaning datasets")
    fg_clean = prep.clean_fear_greed(fg_raw)
    trades_clean = prep.clean_trades(trades_raw)
    print(f"  Fear/Greed cleaned: {fg_clean.shape}")
    print(f"  Trades cleaned: {trades_clean.shape}")

    print("\nSTEP 3: Merging datasets on date")
    merged = prep.merge_datasets(trades_clean, fg_clean)
    print(f"  Merged: {merged.shape}")

    print("\nSTEP 4: Building metric tables")
    daily_account = met.build_daily_account_metrics(merged)
    daily_market = met.build_daily_market_metrics(daily_account, merged)
    account_summary = met.build_account_summary(daily_account)
    print(f"  daily_account_metrics: {daily_account.shape}")
    print(f"  daily_market_metrics:  {daily_market.shape}")
    print(f"  account_summary:       {account_summary.shape}")

    print("\nSTEP 5: Saving tables to outputs/tables/")
    daily_account.to_csv(os.path.join(TABLES_DIR, "daily_account_metrics.csv"), index=False)
    daily_market.to_csv(os.path.join(TABLES_DIR, "daily_market_metrics.csv"), index=False)
    account_summary.to_csv(os.path.join(TABLES_DIR, "account_summary.csv"), index=False)

    data_profile = pd.DataFrame([profile_fg, profile_tr])
    data_profile.to_csv(os.path.join(TABLES_DIR, "data_quality_profile.csv"), index=False)

    print("\nSTEP 6: Generating charts to outputs/charts/")
    viz.generate_all_charts(daily_market, account_summary, merged, CHARTS_DIR)

    print("\nSTEP 7: Statistical tests (Fear vs Greed)")
    insights = compute_insights(daily_market, account_summary)
    with open(os.path.join(TABLES_DIR, "key_insights.json"), "w") as f:
        json.dump(insights, f, indent=2, default=str)
    for k, v in insights.items():
        print(f"  {k}: {v}")

    print("\nSTEP 8: Bonus ML model (next-day profitability prediction)")
    ml_results = ml.train_and_evaluate(daily_market)
    ml_summary = {
        "baseline_majority_class_accuracy": ml_results["baseline_majority_class_accuracy"],
        "logistic_regression_accuracy": ml_results["logistic_regression"]["accuracy"],
        "logistic_regression_auc": ml_results["logistic_regression"]["auc"],
        "random_forest_accuracy": ml_results["random_forest"]["accuracy"],
        "random_forest_auc": ml_results["random_forest"]["auc"],
        "top_feature_importance": sorted(
            ml_results["random_forest"]["feature_importance"].items(), key=lambda x: -x[1]
        )[:3],
    }
    with open(os.path.join(TABLES_DIR, "ml_model_results.json"), "w") as f:
        json.dump(ml_summary, f, indent=2, default=str)
    print(ml_summary)

    print("\nPipeline complete.")
    return {
        "merged": merged,
        "daily_account": daily_account,
        "daily_market": daily_market,
        "account_summary": account_summary,
        "insights": insights,
        "ml_results": ml_results,
    }


def compute_insights(daily_market: pd.DataFrame, account_summary: pd.DataFrame) -> dict:
    """Compute the headline statistics + significance tests referenced in the report."""
    fear = daily_market[daily_market["sentiment_regime"] == "Fear"]
    greed = daily_market[daily_market["sentiment_regime"] == "Greed"]

    pnl_ttest = stats.ttest_ind(fear["net_pnl"].dropna(), greed["net_pnl"].dropna(), equal_var=False)
    winrate_ttest = stats.ttest_ind(fear["win_rate"].dropna(), greed["win_rate"].dropna(), equal_var=False)
    freq_ttest = stats.ttest_ind(
        fear["trades_per_trader"].dropna(), greed["trades_per_trader"].dropna(), equal_var=False
    )

    corr_sentiment_pnl = daily_market[["sentiment_value", "net_pnl"]].dropna().corr().iloc[0, 1]

    top_segment = account_summary.groupby("frequency_segment")["total_net_pnl"].mean().to_dict()
    consistency_segment = account_summary.groupby("consistency_segment")["total_net_pnl"].mean().to_dict()

    return {
        "avg_daily_net_pnl_fear": round(fear["net_pnl"].mean(), 2),
        "avg_daily_net_pnl_greed": round(greed["net_pnl"].mean(), 2),
        "pnl_fear_vs_greed_ttest_pvalue": round(pnl_ttest.pvalue, 4),
        "avg_win_rate_fear": round(fear["win_rate"].mean(), 4),
        "avg_win_rate_greed": round(greed["win_rate"].mean(), 4),
        "winrate_fear_vs_greed_ttest_pvalue": round(winrate_ttest.pvalue, 4),
        "avg_trades_per_trader_fear": round(fear["trades_per_trader"].mean(), 2),
        "avg_trades_per_trader_greed": round(greed["trades_per_trader"].mean(), 2),
        "frequency_fear_vs_greed_ttest_pvalue": round(freq_ttest.pvalue, 4),
        "correlation_sentiment_value_vs_daily_pnl": round(corr_sentiment_pnl, 4),
        "avg_lifetime_pnl_by_frequency_segment": top_segment,
        "avg_lifetime_pnl_by_consistency_segment": consistency_segment,
    }


if __name__ == "__main__":
    run_pipeline()
