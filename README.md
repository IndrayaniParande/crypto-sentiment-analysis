# Crypto Sentiment Analysis

Exploring the relationship between Bitcoin market sentiment (Fear & Greed Index) and
trader performance on the Hyperliquid decentralised exchange.

---

## Project Structure

```
crypto_sentiment_analysis/
├── data/
│   ├── historical_data.csv       ← Upload your Hyperliquid trades CSV here
│   └── fear_greed_index.csv      ← Upload your Fear & Greed CSV here
├── notebooks/
│   └── analysis.ipynb            ← Interactive analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py            ← Load & validate both datasets
│   ├── preprocessing.py          ← Clean, merge & feature-engineer
│   ├── analysis.py               ← All analytical computations
│   └── visualization.py          ← All chart generation (saves to outputs/plots/)
├── outputs/
│   ├── plots/                    ← 12 auto-generated PNG charts
│   └── summary.csv               ← Strategy summary table
├── report/
│   └── insights.md               ← Written insights & recommendations
├── requirements.txt
└── main.py                       ← Full pipeline entry point
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your datasets in data/
cp /path/to/historical_data.csv  data/historical_data.csv
cp /path/to/fear_greed_index.csv data/fear_greed_index.csv

# 3. Run the full pipeline
python main.py
```

---

## Running the Notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

---

## Key Findings (from real data)

| Sentiment       | Win Rate | Mean PnL |
|-----------------|----------|----------|
| Extreme Fear    |  79.98%  | $93.91   |
| **Fear**        | **88.58%** | **$127.02** |
| Neutral         |  82.99%  | $68.24   |
| Greed           |  76.08%  | $69.17   |
| Extreme Greed   |  87.38%  | $46.24   |

- ANOVA: F = 11.28, p < 0.001 (sentiment is a significant predictor of trade outcome)
- Pearson correlation (sentiment vs daily PnL): r = -0.25 (contrarian market)
- Top asset: HYPE ($1.95M PnL, 88% win rate)

---

## Output Plots Generated

| File | Description |
|------|-------------|
| `01_sentiment_distribution.png`     | Trade count per sentiment class |
| `02_mean_pnl_by_sentiment.png`      | Mean PnL per trade by sentiment |
| `03_win_rate_by_sentiment.png`      | Win/loss rate comparison |
| `04_total_pnl_by_sentiment.png`     | Aggregate PnL by sentiment |
| `05_monthly_pnl.png`                | Monthly PnL & trade volume |
| `06_dow_sentiment_heatmap.png`      | Day-of-week × sentiment heatmap |
| `07_top_coins_pnl.png`              | Top 15 coins by total PnL |
| `08_coin_sentiment_heatmap.png`     | Coin × sentiment mean PnL |
| `09_pnl_boxplot_by_sentiment.png`   | PnL distribution boxplots |
| `10_daily_correlation_scatter.png`  | Daily F&G value vs daily PnL |
| `11_hourly_activity.png`            | Hourly trade activity & PnL |
| `12_cumulative_pnl_timeline.png`    | Cumulative PnL by sentiment bucket |
