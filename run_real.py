"""
run_real.py
-----------
Run the two-layer INTERCLASS-nB pipeline on real S&P 500 data
from the DataManager cache.

Usage:
    python run_real.py [cache_dir]

Default cache_dir: ./cache
"""

import sys
import os
from data_utils import RealMarket
from pipeline import TwoLayerPipeline, compare_methods

CACHE_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

print("\n" + "★" * 60)
print("  Two-Layer INTERCLASS-nB / S&P 500 Direction Predictor")
print("  Real-Data Back-Test")
print("★" * 60)

# ── Load real market data ──────────────────────────────────────────
print(f"\n  Loading cache from: {CACHE_DIR}")
market = RealMarket(CACHE_DIR)

T = market.prices.shape[0] - 1
N = market.prices.shape[1]
print(f"  Stocks: {N}  |  Trading days: {T}")
print(f"  Date range: {market.dates[0].date()} → {market.dates[-1].date()}")

up_pct   = (market.index_direction == "Up").mean()
down_pct = (market.index_direction == "Down").mean()
neut_pct = (market.index_direction == "Neutral").mean()
print(f"  Direction distribution: Up={up_pct:.1%} Neutral={neut_pct:.1%} Down={down_pct:.1%}")

# ── Run three-method comparison ────────────────────────────────────
print("\n" + "=" * 60)
print("  THREE-METHOD COMPARISON ON REAL DATA")
print("=" * 60)

all_results = compare_methods(market)

# ── Ensemble comparison ────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ENSEMBLE: Multi-Timeframe + Delta-M Filter")
print("=" * 60)

from ensemble import EnsemblePipeline

ensemble = EnsemblePipeline(
    aggregation_method="credibility_adjusted",
    use_delta_filter=True,
)
ensemble.run(market)
print(ensemble.summary())
all_results["ensemble"] = ensemble.eval_metrics

# ── Summary table ──────────────────────────────────────────────────
print("\n" + "=" * 75)
print("  COMPARISON TABLE: Real S&P 500 Data")
print(f"  {'Method':<26}  {'Dir.Acc':>8}  {'MCC':>8}  {'Sharpe':>8}  {'RMSE':>8}  {'WinRate':>8}")
print("  " + "-" * 65)
for method, m in all_results.items():
    print(
        f"  {method:<26}  "
        f"{m.get('directional_accuracy', 0):>8.4f}  "
        f"{m.get('mcc', 0):>8.4f}  "
        f"{m.get('sharpe_ratio', 0):>8.4f}  "
        f"{m.get('rmse', 0):>8.4f}  "
        f"{m.get('win_rate', 0):>8.4f}"
    )
print("=" * 75)

print("\n★" * 60)
print("  Real-data back-test completed.")
print("★" * 60 + "\n")
