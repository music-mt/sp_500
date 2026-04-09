"""
predict.py
----------
Daily S&P 500 direction signal generator using the two-layer INTERCLASS-nB
pipeline (v5: rolling proxies, adaptive boundaries, Sharpe-optimized
thresholds, conviction weighting).

Usage:
    python predict.py [cache_dir] [--no-update] [--method METHOD] [--date YYYY-MM-DD]

Default:
    cache_dir = ./cache
    method    = credibility_adjusted

Examples:
    python predict.py                                # update + predict today
    python predict.py --no-update                    # skip data update
    python predict.py --date 2026-04-07              # predict for a specific date
    python predict.py --method index_weight          # use different aggregation
"""

import sys
import os
import json
import argparse
import warnings
from datetime import date

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Parse arguments ───────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="S&P 500 daily direction signal")
_DIR = os.path.dirname(os.path.abspath(__file__))
parser.add_argument("cache_dir", nargs="?", default=os.path.join(_DIR, "cache"))
parser.add_argument("--no-update", action="store_true", help="skip data update")
parser.add_argument("--method", default="credibility_adjusted",
                    choices=["equal", "index_weight", "credibility_adjusted"])
parser.add_argument("--date", default=None, help="prediction date (YYYY-MM-DD)")
args = parser.parse_args()

CACHE_DIR  = args.cache_dir
METHOD     = args.method
PRED_DATE  = args.date or date.today().strftime("%Y-%m-%d")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. Update cache ──────────────────────────────────────────────────────

from data_manager import DataManager

dm = DataManager(cache_dir=CACHE_DIR)

if not args.no_update:
    print(f"[1/4] Updating cache...")
    dm.update(refresh_fundamentals=False)
else:
    print(f"[1/4] Skipping data update (--no-update)")

# ── 2. Load market data ──────────────────────────────────────────────────

print(f"[2/4] Loading market data...")
from data_utils import RealMarket

market = RealMarket(CACHE_DIR)
T = market.prices.shape[0] - 1
N = market.prices.shape[1]

# Find the index for our prediction date
eval_date_str = PRED_DATE
latest_date = market.dates[-1]
print(f"       {N} stocks, {T} trading days")
print(f"       Data range: {market.dates[0].date()} -> {latest_date.date()}")
print(f"       Prediction date: {eval_date_str}")

# The prediction uses the last available window
# t_pred = T-1 means we use prices up to the last available date
# and predict the NEXT day's direction
tw = 60  # training window
t_pred = T  # last index in returns array

if t_pred < tw:
    print(f"ERROR: Not enough data (need {tw} trading days, have {t_pred})")
    sys.exit(1)

# ── 3. Calibrate via ensemble on recent history ─────────────────────────

print(f"[3/4] Running ensemble calibration (tw=20,40,60)...")

from ensemble import EnsemblePipeline
from pipeline import TwoLayerPipeline
from aggregation import calibrate_thresholds

ensemble = EnsemblePipeline(
    aggregation_method=METHOD,
    use_delta_filter=True,
)

# Run ensemble on the last portion for calibration + prediction
# We need at least max_tw + calib_n periods
calib_n = 20
max_tw = max(ensemble.windows)
calib_start = max(max_tw, t_pred - tw)

# Collect ensemble M scores for calibration
M_calib = []
R_calib = []
prev_M = None

for t in range(calib_start, t_pred):
    sub_Ms = []
    sub_dirs = []
    for i, (etw, pipe) in enumerate(zip(ensemble.windows, ensemble.pipes)):
        try:
            window = market.get_window(t, training_window=etw)
            pr_sub = pipe._run_one_period(
                fundamentals=window["fundamentals"],
                price_matrix=window["price_matrix"],
                index_weights=window["index_weight"],
                t=t,
                actual_ret=float(market.index_ret[t]) if t < len(market.index_ret) else 0.0,
                actual_dir="Unknown",
            )
            sub_Ms.append(pr_sub.M)
        except (ValueError, IndexError):
            pass

    if sub_Ms:
        w = np.array(ensemble.tf_weights[:len(sub_Ms)])
        w = w / (w.sum() + 1e-12)
        M_ens = float(np.dot(w, sub_Ms))
        if not np.isnan(M_ens):
            M_calib.append(M_ens)
            R_calib.append(float(market.index_ret[t]) if t < len(market.index_ret) else 0.0)
        prev_M = M_ens

# Calibrate thresholds for each sub-pipeline
if len(M_calib) >= 10:
    M_arr = np.array(M_calib)
    R_arr = np.array(R_calib)
    tau_d, tau_u = calibrate_thresholds(M_arr, R_arr, optimize=True)
    for pipe in ensemble.pipes:
        pipe.aggregator.tau_down = tau_d
        pipe.aggregator.tau_up = tau_u
    print(f"       Calibrated: tau_D={tau_d:.4f}, tau_U={tau_u:.4f} (from {len(M_calib)} windows)")
else:
    tau_d = ensemble.pipes[-1].aggregator.tau_down
    tau_u = ensemble.pipes[-1].aggregator.tau_up
    print(f"       Using defaults: tau_D={tau_d:.4f}, tau_U={tau_u:.4f}")

# ── 4. Run today's prediction (ensemble) ─────────────────────────────────

print(f"[4/4] Running ensemble prediction...")

from collections import Counter
from aggregation import DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL, predict_direction

sub_results = {}
for i, (etw, pipe) in enumerate(zip(ensemble.windows, ensemble.pipes)):
    try:
        window = market.get_window(t_pred, training_window=etw)
        pr_sub = pipe._run_one_period(
            fundamentals=window["fundamentals"],
            price_matrix=window["price_matrix"],
            index_weights=window["index_weight"],
            t=t_pred,
            actual_ret=0.0,
            actual_dir="Unknown",
        )
        pr_sub.predicted_dir = predict_direction(pr_sub.M, tau_u, tau_d)
        sub_results[etw] = pr_sub
    except (ValueError, IndexError):
        pass

# Weighted-average M
M_vals = [sub_results[tw_].M for tw_ in ensemble.windows if tw_ in sub_results]
w_vals = [ensemble.tf_weights[i] for i, tw_ in enumerate(ensemble.windows) if tw_ in sub_results]
w_arr = np.array(w_vals); w_arr = w_arr / (w_arr.sum() + 1e-12)
M = float(np.dot(w_arr, M_vals))

# Majority vote
directions = [sub_results[tw_].predicted_dir for tw_ in ensemble.windows if tw_ in sub_results]
votes = Counter(directions)
majority_n = len(directions) / 2.0
if votes.get(DIRECTION_UP, 0) > majority_n:
    direction = DIRECTION_UP
elif votes.get(DIRECTION_DOWN, 0) > majority_n:
    direction = DIRECTION_DOWN
else:
    direction = DIRECTION_NEUTRAL

# Delta-M filter
if prev_M is not None:
    delta_M = M - prev_M
    if direction == DIRECTION_UP and delta_M > 0:
        direction = DIRECTION_NEUTRAL
    elif direction == DIRECTION_DOWN and delta_M < 0:
        direction = DIRECTION_NEUTRAL
else:
    delta_M = 0.0

# Use the primary (tw=60) pipeline's stock results
primary_tw = ensemble.windows[-1]
pr = sub_results.get(primary_tw, list(sub_results.values())[0])

span = abs(tau_u - tau_d) + 1e-12

# Conviction score
if direction == "Up":
    conviction = min(1.0, 0.5 + (M - tau_u) / span)
elif direction == "Down":
    conviction = min(1.0, 0.5 + (tau_d - M) / span)
else:
    conviction = 0.0

conviction = max(0.0, conviction)

if conviction >= 0.7:
    conv_label = "High"
elif conviction >= 0.4:
    conv_label = "Medium"
else:
    conv_label = "Low"

# ── Stock-level breakdown ─────────────────────────────────────────────────

stock_signals = []
for i, sr in enumerate(pr.stock_results):
    g = sr["direction_score"] * sr["credibility"]
    stock_signals.append({
        "ticker": market.tickers[i],
        "class": sr["class_final"],
        "direction_score": sr["direction_score"],
        "credibility": round(sr["credibility"], 4),
        "signal": round(g, 4),
    })

stock_signals.sort(key=lambda x: x["signal"], reverse=True)
top_bull = stock_signals[:10]
top_bear = stock_signals[-10:][::-1]

# ── Class distribution ────────────────────────────────────────────────────

classes = [sr["class_final"] for sr in pr.stock_results]
class_dist = {f"C{k}": classes.count(k) for k in range(1, 6)}

# ── Output ────────────────────────────────────────────────────────────────

# Sub-pipeline votes detail
vote_detail = {f"tw={tw_}": sub_results[tw_].predicted_dir
               for tw_ in ensemble.windows if tw_ in sub_results}
sub_M_detail = {f"tw={tw_}": round(sub_results[tw_].M, 4)
                for tw_ in ensemble.windows if tw_ in sub_results}

print()
print("=" * 56)
print(f"  S&P 500 Direction Signal  --  {eval_date_str}")
print(f"  Method: {METHOD} (ensemble)")
print("=" * 56)
print(f"  Direction  : {direction}")
print(f"  M Score    : {M:.4f}   (delta_M={delta_M:+.4f})")
print(f"  Conviction : {conviction:.2f}  ({conv_label})")
print(f"  Thresholds : tau_D={tau_d:.4f}  tau_U={tau_u:.4f}")
print(f"  Votes      : {vote_detail}")
print(f"  Sub-M      : {sub_M_detail}")
print(f"  Stocks     : {N}")
print(f"  Classes    : {class_dist}")
print("-" * 56)
print(f"  {'Top 10 Bullish':<28} {'Top 10 Bearish'}")
print(f"  {'─' * 26}   {'─' * 26}")
for i in range(10):
    b = top_bull[i]
    s = top_bear[i]
    b_str = f"  {b['ticker']:<6} C{b['class']}  s={b['direction_score']:+d}  u={b['credibility']:.2f}"
    s_str = f"{s['ticker']:<6} C{s['class']}  s={s['direction_score']:+d}  u={s['credibility']:.2f}"
    print(f"{b_str}   {s_str}")
print("=" * 56)

# ── Save to JSON ──────────────────────────────────────────────────────────

output = {
    "date": eval_date_str,
    "method": METHOD,
    "mode": "ensemble",
    "direction": direction,
    "M_score": round(M, 6),
    "delta_M": round(delta_M, 6),
    "conviction": round(conviction, 4),
    "conviction_label": conv_label,
    "tau_up": round(tau_u, 6),
    "tau_down": round(tau_d, 6),
    "votes": vote_detail,
    "sub_M_scores": sub_M_detail,
    "n_stocks": N,
    "class_distribution": class_dist,
    "calibration_windows": len(M_calib),
    "top_bullish": top_bull[:10],
    "top_bearish": top_bear[:10],
}

json_path = os.path.join(OUTPUT_DIR, "daily_signal.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"\n  Signal saved to: {json_path}")
