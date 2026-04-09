# INTERCLASS-nB S&P 500 Direction Predictor

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Two-layer multicriteria ordinal classification framework for predicting S&P 500 index direction,
based on the INTERCLASS-nB method (Fernandez et al., 2020).

## Features

- **INTERCLASS-nB classifier** with interval-number support, concordance/discordance/veto logic
- **5-class schema** (C1 strong bearish ~ C5 strong bullish) with direction scores and credibility
- **3 aggregation methods**: equal weight, index market-cap weight, credibility-adjusted
- **Multi-timeframe ensemble** (tw=20, 40, 60 days) with majority vote
- **Delta-M mean-reversion filter** exploiting negative autocorrelation in the aggregate signal
- **Conviction-weighted position sizing** scaling exposure by signal strength
- **Sharpe-optimized threshold calibration** via in-sample grid search
- **Data-adaptive boundary profiles** using per-window quantile estimation
- **Complete evaluation**: direction accuracy, MCC, Sharpe, drawdown, win rate, bootstrap CI
- **Daily prediction** with auto-scheduling support (Windows + Linux/macOS)

## Results

| Method | Sharpe | MCC | Cum. Return | Max DD | Win Rate |
|---|---|---|---|---|---|
| Equal Weight | -1.09 | -0.031 | -19.4% | -31.9% | 41.5% |
| Index Weight | +1.07 | +0.003 | +23.3% | -12.9% | 56.3% |
| Credibility Adj. | +1.44 | +0.023 | +30.5% | -9.2% | 57.1% |
| **Ensemble** | **+1.86** | **+0.085** | **+28.8%** | **-4.8%** | **60.2%** |

**Backtest details**: 501 S&P 500 constituents, 280 out-of-sample trading days (approx. 2025-03 ~ 2026-04). Training window: 60 days rolling. Data sourced from yfinance public API.

> **Survivorship bias note**: The backtest uses the S&P 500 constituent list as of the evaluation date. Stocks that were removed from the index during the historical period are not included, which may introduce survivorship bias. This is a known limitation for academic proof-of-concept work.

### Equity Curve

![Equity Curves](docs/equity_curve.png)

### Drawdown

![Drawdown](docs/drawdown.png)

### Robustness

- Walk-forward validation: **4/4 folds profitable** (Sharpe range [1.01, 4.59])
- Bootstrap Sharpe 95% CI: **[0.48, 3.73]** (significantly > 0)
- Sign test: p=0.017\*\*, t-test: p=0.014\*\*

*Results are from a single backtest run and have not been independently verified. Reproduce via `python run_real.py`.*

> **Note on methodology**: This is a paper-inspired implementation, not a verbatim reconstruction of the original INTERCLASS-nB mathematics. The original paper provides parameter ranges (e.g. lambda in [0.51, 0.66]); this implementation uses interval midpoints as defaults. See `config.py` for all parameter values and their mappings to the original study.

## Quick Start

**Requirements**: Python 3.10+, Windows / Linux / macOS

```bash
# Clone
git clone https://github.com/music-mt/sp_500.git
cd sp_500

# Setup virtual environment
python -m venv .venv
.venv\\Scripts\\activate        # Windows (PowerShell)
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt

# Download S&P 500 data (first time, ~5 min)
python data_manager.py ./cache

# Run demo (synthetic data, no download needed)
python demo.py

# Full backtest on real data
python run_real.py

# Today's prediction
python predict.py

# Generate report with charts
python report.py

# Robustness analysis
python robustness.py
```

## Architecture

```
                    S&P 500 Constituent Data
                            |
              Data cleaning & sliding-window sampling
                            |
                +-----------v-----------+
                |   LAYER 1             |
                |   CriteriaBuilder     |  5 scalar + 1 interval criterion
                |   InterclassNB        |  -> class C1-C5, direction, credibility
                +-----------+-----------+
                            |
                +-----------v-----------+
                |   LAYER 2             |
                |   MarketAggregator    |  M_t = sum(w * g)
                |   ThresholdCalibrator |  -> Up / Neutral / Down
                +-----------+-----------+
                            |
                +-----------v-----------+
                |   ENSEMBLE            |
                |   Multi-timeframe     |  tw=20, 40, 60 majority vote
                |   Delta-M filter      |  mean-reversion confirmation
                +-----------+-----------+
                            |
                +-----------v-----------+
                |   EVALUATION          |
                |   Tier 1: Direction   |  Accuracy, MCC, F1
                |   Tier 2: Return Fit  |  RMSE, MAE
                |   Tier 3: Economic    |  Sharpe, Return, Drawdown
                +-----------------------+
```

### Layer 1 Criteria

The classifier evaluates each stock on 6 criteria:

| # | Criterion | Type | Description |
|---|---|---|---|
| 1 | RoA | Scalar [0,1] | Return on Assets proxy (rolling 20-day mean return) |
| 2 | PtE | Scalar [0,1] | Price-to-Earnings proxy (price / cumulative return) |
| 3 | PtB | Scalar [0,1] | Price-to-Book proxy (current price / mean price) |
| 4 | PtS | Scalar [0,1] | Price-to-Sales proxy (recent momentum) |
| 5 | RoE | Scalar [0,1] | Return on Equity proxy (risk-adjusted return) |
| 6 | Forecasted Return | Interval | [mean - 3sigma, mean + 3sigma] over training window |

Criteria 1-5 are rolling price-derived proxies (not quarterly fundamental data) min-max normalized per window. This design choice ensures time-varying signals when historical fundamental data is unavailable.

## File Structure

```
sp_500/
  config.py              # All parameters and class schemas
  interclass_nb.py       # Core INTERCLASS-nB classifier
  criteria.py            # Criteria construction + adaptive boundaries
  aggregation.py         # Layer 2 aggregation + threshold calibration
  evaluation.py          # 3-tier evaluation metrics
  pipeline.py            # Rolling backtest orchestration
  ensemble.py            # Multi-timeframe ensemble + delta-M filter
  data_manager.py        # Real data cache management (yfinance)
  data_utils.py          # SyntheticMarket + RealMarket adapters
  demo.py                # Synthetic data demo (self-contained)
  run_real.py            # Full backtest on real S&P 500 data
  predict.py             # Daily prediction with ensemble
  report.py              # Visualization report generator
  robustness.py          # Walk-forward + significance tests
  daily_predict.bat      # Windows scheduled task wrapper
  requirements.txt       # Python dependencies
  docs/                  # README images
```

## Parameters (from original paper)

| Parameter | Symbol | Paper Value | Implementation |
|---|---|---|---|
| Credibility threshold | delta | 0.51 | 0.51 |
| Strong-majority threshold | lambda | [0.51, 0.66] | midpoint 0.585 |
| Indifference threshold | q_i | [0, 0.1] | midpoint 0.05 |
| Preference threshold | p_i | [0.1, 0.2] | midpoint 0.15 |
| Veto threshold | v_i | [0.5, 0.7] | midpoint 0.60 |
| Criterion weights | w_i | equal 1/6 | 1/6 |

## Daily Scheduling

### Windows (Task Scheduler)

```powershell
schtasks /create /tn "SP500_DailyPredict" /tr "C:\path\to\daily_predict.bat" /sc weekly /d MON,TUE,WED,THU,FRI /st 08:00

# Check / run manually / remove
schtasks /query /tn SP500_DailyPredict
schtasks /run /tn SP500_DailyPredict
schtasks /delete /tn SP500_DailyPredict
```

### Linux / macOS (crontab)

```bash
# Edit crontab
crontab -e

# Add this line (weekdays 08:00 local time)
0 8 * * 1-5 cd /path/to/sp_500 && .venv/bin/python predict.py >> results/daily_predict.log 2>&1
```

## Disclaimer

**This software is for educational and academic research purposes only.** It does not constitute financial advice, nor should it be used for live trading without fully understanding the risks involved. Past backtest performance is not indicative of future results. The authors assume no liability for any financial losses incurred from using this software.

## Contributing

Issues and pull requests are welcome. Please open an issue first to discuss proposed changes.

## Reference

Fernandez, E., Figueira, J.R., Navarro, J. (2020).
*Interval-based extensions of two outranking methods for multi-criteria ordinal classification.*
Omega, 95, 102065. https://doi.org/10.1016/j.omega.2019.05.001

## License

MIT License. See [LICENSE](LICENSE).
