# CLAUDE.md

## Project Overview

Two-layer INTERCLASS-nB framework for S&P 500 index direction prediction.
Based on Fernandez et al. (2021) multicriteria ordinal classification, extended with:
- 5-class schema (C1-C5) mapping to direction scores {-2, -1, 0, +1, +2}
- Three aggregation methods: equal, index_weight, credibility_adjusted
- Multi-timeframe ensemble (tw=20, 40, 60) with delta-M mean-reversion filter
- Conviction-weighted position sizing
- Sharpe-optimized threshold calibration

## Architecture

```
Layer 1: Stock-Level Classification (INTERCLASS-nB)
  Input: 5 scalar criteria (RoA, PtE, PtB, PtS, RoE) + 1 interval (ForecastedReturn)
  Output: class C1-C5, direction score s, credibility u per stock

Layer 2: Market Aggregation
  Input: stock-level signals + market-cap weights
  Output: market direction score M_t, predicted direction (Up/Neutral/Down)

Ensemble Layer: Multi-Timeframe + Delta-M Filter
  Input: 3 pipelines (tw=20, 40, 60)
  Output: majority-vote direction with mean-reversion confirmation
```

## Key Files

| File | Purpose |
|---|---|
| `config.py` | All parameters (thresholds, weights, classes) |
| `interclass_nb.py` | Core INTERCLASS-nB classifier |
| `criteria.py` | Criteria construction + adaptive boundaries |
| `aggregation.py` | Layer 2 aggregation + threshold calibration |
| `pipeline.py` | Rolling backtest orchestration |
| `ensemble.py` | Multi-timeframe ensemble + delta-M filter |
| `evaluation.py` | 3-tier evaluation (direction, fit, economic) |
| `data_manager.py` | Real data cache (yfinance + Wikipedia) |
| `data_utils.py` | SyntheticMarket + RealMarket adapters |

## Commands

```bash
python demo.py                  # Synthetic data demo (no external data needed)
python data_manager.py ./cache  # Initialize/update S&P 500 data cache
python run_real.py              # Full backtest on real data
python predict.py               # Today's prediction (ensemble)
python report.py                # Generate visualization report
python robustness.py            # Walk-forward + significance tests
python thesis_output.py         # LaTeX tables + figures (Traditional Chinese)
```

## Code Conventions

- Python 3.12+, type hints throughout
- NumPy for numerical computation, no sklearn dependency
- All metrics computed from scratch (no external ML library)
- Config uses dataclasses in `config.py`
- Chinese comments in `data_manager.py` (data layer), English elsewhere
