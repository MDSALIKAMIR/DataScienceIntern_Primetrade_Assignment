"""
ml_model.py
-----------
Bonus task: a simple predictive model that forecasts whether the *next*
trading day's market-wide net PnL will be profitable, using today's
sentiment + behavioral features. This is a lightweight, interpretable
baseline (Logistic Regression + Random Forest comparison) -- not intended
to be a production trading signal.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


FEATURE_COLS = [
    "sentiment_value",
    "active_traders",
    "trades_count",
    "trades_per_trader",
    "win_rate",
    "avg_trade_size_usd",
    "cross_margin_share",
    "long_short_ratio",
    "net_pnl",
]


def build_feature_frame(daily_market: pd.DataFrame) -> pd.DataFrame:
    """Build next-day-profitability labels from the daily market table."""
    df = daily_market.sort_values("date").reset_index(drop=True).copy()
    df["next_day_net_pnl"] = df["net_pnl"].shift(-1)
    df["target_next_day_profitable"] = (df["next_day_net_pnl"] > 0).astype(int)
    df = df.dropna(subset=FEATURE_COLS + ["target_next_day_profitable"])
    return df


def train_and_evaluate(daily_market: pd.DataFrame) -> dict:
    df = build_feature_frame(daily_market)
    X = df[FEATURE_COLS]
    y = df["target_next_day_profitable"]

    # Time-respecting split: train on the first 80% chronologically, test on the last 20%
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}

    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train_s, y_train)
    pred_lr = logreg.predict(X_test_s)
    proba_lr = logreg.predict_proba(X_test_s)[:, 1]

    results["logistic_regression"] = {
        "accuracy": accuracy_score(y_test, pred_lr),
        "auc": roc_auc_score(y_test, proba_lr) if y_test.nunique() > 1 else np.nan,
        "report": classification_report(y_test, pred_lr, output_dict=True),
        "coefficients": dict(zip(FEATURE_COLS, logreg.coef_[0])),
    }

    rf = RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    proba_rf = rf.predict_proba(X_test)[:, 1]

    results["random_forest"] = {
        "accuracy": accuracy_score(y_test, pred_rf),
        "auc": roc_auc_score(y_test, proba_rf) if y_test.nunique() > 1 else np.nan,
        "report": classification_report(y_test, pred_rf, output_dict=True),
        "feature_importance": dict(zip(FEATURE_COLS, rf.feature_importances_)),
    }

    results["baseline_majority_class_accuracy"] = max(y_test.mean(), 1 - y_test.mean())
    results["n_train"] = len(X_train)
    results["n_test"] = len(X_test)

    return results


if __name__ == "__main__":
    import preprocessing as prep
    import metrics as met

    fg_raw, trades_raw = prep.load_raw_data()
    fg_clean = prep.clean_fear_greed(fg_raw)
    trades_clean = prep.clean_trades(trades_raw)
    merged = prep.merge_datasets(trades_clean, fg_clean)

    daily_account = met.build_daily_account_metrics(merged)
    daily_market = met.build_daily_market_metrics(daily_account, merged)

    results = train_and_evaluate(daily_market)
    print("Baseline (majority class) accuracy:", round(results["baseline_majority_class_accuracy"], 3))
    print("Logistic Regression accuracy:", round(results["logistic_regression"]["accuracy"], 3),
          "AUC:", round(results["logistic_regression"]["auc"], 3))
    print("Random Forest accuracy:", round(results["random_forest"]["accuracy"], 3),
          "AUC:", round(results["random_forest"]["auc"], 3))
    print("\nTop RF feature importances:")
    fi = sorted(results["random_forest"]["feature_importance"].items(), key=lambda x: -x[1])
    for feat, imp in fi:
        print(f"  {feat}: {imp:.3f}")
