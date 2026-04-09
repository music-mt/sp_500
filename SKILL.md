# SKILL.md — INTERCLASS-nB S&P 500 Direction Predictor

## What This Project Does

Predicts the next-day direction (Up / Neutral / Down) of the S&P 500 index
using a multicriteria ordinal classification approach (INTERCLASS-nB) applied
to 500+ constituent stocks.

## Core Algorithm

1. **For each stock**: Evaluate 6 criteria (5 fundamental proxies + forecasted return interval), classify into one of 5 ordered classes (C1=strong bearish to C5=strong bullish) using INTERCLASS-nB outranking with concordance/discordance/veto logic.

2. **Aggregate to index level**: Combine stock classifications using market-cap weighted scoring with credibility adjustment. Produces a continuous market direction score M_t.

3. **Predict direction**: Apply calibrated thresholds to M_t. Multi-timeframe ensemble (3 horizons) with majority vote + delta-M mean-reversion filter.

## Key Results (280-day out-of-sample backtest)

| Metric | Single Best | Ensemble |
|---|---|---|
| Sharpe Ratio | 1.44 | **1.86** |
| MCC | +0.023 | **+0.085** |
| Win Rate | 57.1% | **60.2%** |
| Max Drawdown | -9.2% | **-4.8%** |
| Cumulative Return | +30.5% | +28.8% |

- Walk-forward: 4/4 folds profitable (Sharpe range [1.01, 4.59])
- Bootstrap Sharpe 95% CI: [0.48, 3.73] (significantly > 0)
- Sign test p=0.017, t-test p=0.014

*Results from a single backtest run on yfinance public data. Reproduce via `python run_real.py`. This is a paper-inspired implementation using interval midpoints as defaults, not a verbatim reconstruction of original INTERCLASS-nB.*

## Quick Start

```bash
pip install -r requirements.txt
python data_manager.py ./cache    # Download S&P 500 data (~5 min)
python predict.py                 # Today's signal
python run_real.py                # Full backtest comparison
```

## Academic Reference

Based on: Fernandez, E., Figueira, J.R., Navarro, J. (2020).
*Interval-based extensions of two outranking methods for multi-criteria
ordinal classification.* Omega, 95, 102065.
