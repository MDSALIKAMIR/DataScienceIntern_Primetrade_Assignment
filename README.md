# Trader Performance vs Market Sentiment

**Data Science / Analytics Intern — Round-0 Assignment · Primetrade.ai**

An end-to-end analysis of how Bitcoin market sentiment (Fear/Greed) relates to trader behavior and performance on Hyperliquid, using 211,224 real trade fills from 32 accounts (May 2023 – May 2025) matched against the daily Bitcoin Fear/Greed Index.

> **Headline finding:** Average daily net PnL is *significantly higher* on Fear days than Greed days (Welch's t-test, p ≈ 0.03) — while win rate and trading frequency show no statistically significant difference across regimes. Sentiment alone is a weak predictor; a bonus ML model confirms next-day profitability is not meaningfully forecastable from same-day sentiment + behavioral features.

---

## Project Structure

```
DataScienceIntern/
├── data/                          # Raw input CSVs
│   ├── fear_greed_index.csv
│   └── historical_data.csv
├── notebooks/
│   └── analysis.ipynb             # Fully executed, reproducible notebook (Parts A/B/C)
├── src/
│   ├── preprocessing.py           # Load, clean, standardize, merge
│   ├── metrics.py                 # Daily/account-level metric tables + segmentation
│   ├── visualization.py           # 14 chart-generating functions
│   ├── ml_model.py                # Bonus: next-day profitability prediction
│   ├── analysis.py                # Orchestrates the full pipeline
│   └── dashboard.py                # Bonus: interactive Streamlit dashboard
├── outputs/
│   ├── charts/                    # 14 PNG charts
│   ├── tables/                    # CSV/JSON output tables + key insights
│   └── report.pdf                 # Full written report (methodology, insights, recommendations)
├── main.py                        # Single entry point — runs the entire pipeline
├── presentation.pptx              # 11-slide summary deck
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (cleans data, builds metrics, generates all charts + tables)
python main.py

# 3. (Optional) Launch the interactive dashboard
streamlit run src/dashboard.py

# 4. (Optional) Re-run the notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

Running `main.py` regenerates everything in `outputs/charts/` and `outputs/tables/` from the raw CSVs in `data/` — the pipeline is fully reproducible from scratch.

---

## Datasets

| Dataset | Rows | Columns | Missing Values | Duplicates | Coverage |
|---|---|---|---|---|---|
| `fear_greed_index.csv` | 2,644 | 4 | 0 | 0 | Feb 2018 – May 2025 |
| `historical_data.csv` | 211,224 | 16 | 0 | 0 | May 2023 – May 2025 (480 trading days) |

**⚠️ Key data-quality finding:** `historical_data.csv` has two timestamp fields. The epoch-millisecond `Timestamp` column is corrupted — it collapses to only **7 distinct calendar days** across 211k rows. The `Timestamp IST` string field correctly resolves to **480 distinct days**, consistent with the sentiment index's date range, and was used as the authoritative date source throughout this project. This is documented in `src/preprocessing.py`.

**Note on leverage:** the raw trade data has no explicit numeric leverage field. As the closest available proxy for risk appetite, this project uses **cross-margin usage share** (`Crossed` flag) and **average trade size (USD)**. This substitution is documented rather than fabricating a leverage figure that isn't in the source data.

---

## Methodology

1. **Load & profile** — check shape, missing values, duplicates for both raw files.
2. **Clean** — standardize column names, parse timestamps (using `Timestamp IST`), derive net PnL (`closed_pnl - fee`), win flags, closing-trade flags.
3. **Merge** — left-join trade fills onto the daily sentiment index on calendar date; collapse the 5-way sentiment label into a 3-way Fear/Neutral/Greed regime.
4. **Metrics** — build three tables:
   - `daily_account_metrics.csv` (2,341 rows) — one row per (account, date)
   - `daily_market_metrics.csv` (480 rows) — one row per date, market-wide aggregation, including a cumulative-PnL drawdown proxy
   - `account_summary.csv` (32 rows) — one row per account, with behavioral segment labels
5. **Segmentation** — three behavioral segments built from median splits: trading frequency (Frequent/Infrequent), trade size (High/Low), and consistency (Consistent Winner/Inconsistent).
6. **Statistical testing** — Welch's t-test (unequal variance) for Fear-vs-Greed comparisons; Pearson correlation for the continuous sentiment-value relationship.
7. **Bonus ML model** — Logistic Regression + Random Forest predicting next-day market-wide profitability, using a **chronological** (not random) 80/20 train/test split to avoid look-ahead bias.

---

## Key Insights

1. **Fear days outperform Greed days on PnL, not accuracy.** Avg daily net PnL: $37,904 (Fear) vs $15,554 (Greed), p = 0.029. Win rate is statistically identical (84.5% vs 84.2%, p = 0.91) — the PnL gap reflects sizing/volume, not traders making more accurate calls.
2. **Sentiment alone is a weak signal.** Correlation(sentiment value, daily net PnL) = -0.08. The bonus Random Forest model achieves an AUC of 0.48 — statistically indistinguishable from a coin flip, and no better than the 86.9% majority-class baseline accuracy.
3. **Trader-level variance beats sentiment regime as a differentiator.** The "Consistent Winner" segment (above-median win rate, net positive) shows *lower* average lifetime PnL than the broader "Inconsistent" group, because a handful of high-volume, high-variance accounts pull that group's mean up. `pnl_std` (in `account_summary.csv`) is a better signal of extreme outcomes than the sentiment label.
4. **Activity does not meaningfully contract during Fear.** Trades/trader/day: 64.5 (Fear) vs 56.0 (Greed), not statistically significant (p = 0.32) — this cohort does not broadly retreat during fearful markets.

All numeric results are saved in `outputs/tables/key_insights.json` and `outputs/tables/ml_model_results.json`.

---

## Strategy Recommendations

**Rule 1 — Do not gate activity or leverage on sentiment regime alone.** Because Fear days outperformed Greed days here with no accuracy penalty, a blanket "reduce risk during Fear" policy would have cost this cohort profit. If used at all, sentiment should be one input among several account-level behavioral features, not a standalone trigger.

**Rule 2 — Apply variance-based risk controls to top-quartile PnL-volatility accounts, continuously.** Since account-level PnL variance is a stronger predictor of extreme days than the Fear/Greed label, position-size caps or dynamic margin requirements should target the specific accounts with `pnl_std` in the top quartile, applied regardless of sentiment regime.

---

## Bonus Features

- **Predictive model** (`src/ml_model.py`): Logistic Regression + Random Forest forecasting next-day market profitability from sentiment + behavioral features. Honest result: neither model beats the majority-class baseline (AUC ≈ 0.48) — a real and useful finding, not a failed experiment.
- **Interactive dashboard** (`src/dashboard.py`): Streamlit app with sentiment/date filters, KPI cards, and four tabs (Sentiment & PnL, Behavior, Trader Segments, Raw Tables) built with Plotly. Run with `streamlit run src/dashboard.py`.

---

## Limitations & Next Steps

- Sample limited to 32 accounts on a single venue (Hyperliquid) over ~2 years — findings may not generalize broadly.
- No explicit leverage field was available in the raw data; cross-margin share and trade size were used as proxies.
- The bonus model uses same-day, market-aggregated features only. A per-account, multi-day-lag, or higher-frequency feature set is a natural next step before concluding sentiment has zero predictive value.

---

## Tech Stack

`pandas` · `numpy` · `matplotlib` · `seaborn` · `scipy` · `scikit-learn` · `streamlit` · `plotly` · `reportlab` · `jupyter`

---

*Submitted as part of the Primetrade.ai Data Science Intern hiring process.*
