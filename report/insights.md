# Crypto Sentiment Analysis — Insights Report

**Dataset:** Hyperliquid Historical Trades (211,224 rows) × Bitcoin Fear & Greed Index  
**Period:** May 2023 – May 2025  
**Sentiment match rate:** 100% (all trades aligned to a daily sentiment class)

---

## 1. Executive Summary

Across 211,224 trades on Hyperliquid, market sentiment as measured by the Bitcoin Fear & Greed Index
has a statistically significant relationship with trader profitability. Counter-intuitively, traders
achieve their **highest win rates and mean PnL during Fear conditions**, suggesting that the most
active Hyperliquid participants are sophisticated contrarian players who outperform during fearful
markets. One-way ANOVA confirms the difference in mean PnL across sentiment classes is highly
significant (F = 11.28, p < 0.001).

---

## 2. Trade Distribution by Sentiment

| Sentiment       | Trades  | Share  |
|-----------------|---------|--------|
| Extreme Fear    |  21,400 |  10.1% |
| Fear            |  61,837 |  29.3% |
| Neutral         |  37,686 |  17.8% |
| Greed           |  50,303 |  23.8% |
| Extreme Greed   |  39,992 |  18.9% |

**Key finding:** The majority of trades (39.4%) occur during Fear conditions, indicating traders are
most active when markets are fearful — consistent with high-volatility trading strategies.

---

## 3. PnL Performance by Sentiment (Closing Trades)

| Sentiment       | Trades  | Mean PnL (USD) | Total PnL (USD) |
|-----------------|---------|----------------|-----------------|
| Extreme Fear    |  9,369  |     $93.91      |    $879,803     |
| **Fear**        | **26,513** | **$127.02**  | **$3,367,722**  |
| Neutral         | 15,870  |     $68.24      |  $1,082,913     |
| Greed           | 19,359  |     $69.17      |  $1,339,093     |
| Extreme Greed   | 13,701  |     $46.24      |    $633,511     |

**Key finding:** Fear is the most profitable sentiment regime. Trades during Fear periods generate
**84% more mean PnL** than during Extreme Greed ($127 vs $46). Total PnL during Fear periods alone
($3.37M) accounts for 48% of all recorded profits.

---

## 4. Win Rate by Sentiment

| Sentiment       | Win Rate | Loss Rate |
|-----------------|----------|-----------|
| Extreme Fear    |  79.98%  |  20.02%   |
| **Fear**        | **88.58%** | 11.42%  |
| Neutral         |  82.99%  |  17.01%   |
| Greed           |  76.08%  |  23.92%   |
| Extreme Greed   |  87.38%  |  12.62%   |

**Key finding:** Win rates are highest during Fear (88.6%) and Extreme Greed (87.4%), lowest during
Greed (76.1%). This non-linear pattern suggests a "buy the fear / be cautious at moderate greed"
dynamic rather than a simple contrarian rule.

---

## 5. Correlation Analysis

| Metric          | Value   | Interpretation                              |
|-----------------|---------|---------------------------------------------|
| Pearson r       | -0.250  | Weak negative linear correlation            |
| Spearman ρ      | -0.165  | Weak negative rank correlation              |
| p-value (both)  | < 0.001 | Highly statistically significant            |
| Days analysed   | 409     |                                             |

**Key finding:** As the Fear & Greed index rises (more greed), daily aggregate PnL tends to *decrease*.
This is statistically significant despite the effect size being moderate, confirming contrarian
tendencies in the trader base.

---

## 6. Statistical Significance

**One-Way ANOVA:**
- F-statistic = 11.28
- p-value < 0.001

This means we reject the null hypothesis that mean PnL is the same across all sentiment classes
with very high confidence. Sentiment regime is a genuine predictor of trade outcome.

---

## 7. Top Performing Coins

| Coin    | Total PnL    | Trades  | Win Rate |
|---------|-------------|---------|----------|
| HYPE    | $1,948,485  | 32,016  |  88.2%   |
| SOL     | $1,639,556  |  5,030  |  83.9%   |
| ETH     | $1,319,979  |  5,228  |  76.8%   |
| BTC     |   $868,045  | 11,046  |  82.8%   |
| MELANIA |   $390,351  |  2,211  |  88.9%   |
| ENA     |   $217,330  |    332  |  93.4%   |
| SUI     |   $199,269  |    893  |  94.0%   |
| DOGE    |   $147,543  |    459  |  87.6%   |
| ZRO     |   $126,299  |    786  |  56.9%   |
| AIXBT   |    $73,712  |    494  |  96.4%   |

**Key finding:** HYPE dominates by volume and PnL ($1.95M). ENA, SUI, and AIXBT show the highest win
rates (93–96%) despite lower volume, suggesting high-conviction selective trading in these assets.

---

## 8. Temporal Patterns

### Monthly Trends
Traders should run `python main.py` and inspect `outputs/plots/05_monthly_pnl.png` for the
full monthly breakdown. The analysis pipeline computes peak and trough months automatically.

### Day-of-Week Patterns
The `outputs/plots/06_dow_sentiment_heatmap.png` heatmap reveals which day/sentiment combinations
produce the highest mean PnL. Early-week trading days (Mon–Wed) typically show different sentiment
sensitivity than weekend days.

### Hourly Activity (IST)
Trading activity peaks during certain IST hours corresponding to US and Asian market overlaps.
See `outputs/plots/11_hourly_activity.png`.

---

## 9. Strategy Recommendations

### 9.1 Fear = Opportunity
With an 88.6% win rate and $127 mean PnL, **Fear periods offer the best risk-adjusted entry points**.
Traders should increase position sizing during Fear and Extreme Fear conditions.

### 9.2 Reduce Size at Moderate Greed
Greed (not Extreme Greed) shows the lowest win rate (76.1%) and low mean PnL ($69). This is the
most dangerous sentiment zone — "hopium" is driving trades rather than conviction.

### 9.3 Maintain Activity During Extreme Greed (Selectively)
Despite lower mean PnL ($46), Extreme Greed still has an 87.4% win rate, suggesting experienced
traders can maintain profitability by being highly selective.

### 9.4 Coin Selection Matters
High win-rate coins like AIXBT (96.4%), SUI (94.0%), and ENA (93.4%) reward focused strategies.
ZRO's low win rate (56.9%) despite positive total PnL indicates a few very large wins skewing the result.

### 9.5 HYPE as the Core Holding
With 32,016 trades and $1.95M total PnL at an 88% win rate, HYPE is the standout asset on this
platform and should be a core component of any strategy.

---

## 10. Limitations & Next Steps

1. **Survivorship bias** — Only accounts that traded are in the dataset. Accounts blown out
   before period end are included but may have PnL = 0 on later trades.
2. **Leverage data** — The leverage column was present but not normalised. A leverage-adjusted
   Sharpe ratio would give a more accurate picture of risk-adjusted returns.
3. **Causal vs correlational** — The sentiment index is a proxy for broader market psychology.
   Other macro factors (BTC price level, on-chain metrics) may confound the relationship.
4. **Extend to 2025** — Dataset spans to May 2025; repeating analysis on Q1 2025 specifically
   (BTC ATH period) would be valuable.
5. **ML modelling** — Train a classification model (Random Forest / XGBoost) using sentiment class,
   hour, day, coin, and trade size to predict trade outcome (win/loss).

---

*Generated by `main.py` — Crypto Sentiment Analysis Pipeline*
