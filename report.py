"""
report.py
---------
Generate a comprehensive back-test results report with:
    1. Equity curves (all 3 methods + buy-and-hold benchmark)
    2. Confusion matrices per method
    3. M score distribution + threshold positions
    4. Rolling Sharpe ratio (60-day window)
    5. Summary CSV

Usage:
    python report.py [cache_dir] [output_dir]

Defaults:
    cache_dir  = ./cache
    output_dir = ./results
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from data_utils import RealMarket
from pipeline import TwoLayerPipeline
from aggregation import DIRECTION_ENCODING, encode_directions
from evaluation import _confusion_matrix

_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_DIR, "cache")
OUTPUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

METHODS = ["equal", "index_weight", "credibility_adjusted"]
COLOURS = {"equal": "#4C72B0", "index_weight": "#DD8452", "credibility_adjusted": "#55A868"}
LABELS  = {"equal": "Equal Weight", "index_weight": "Index Weight", "credibility_adjusted": "Credibility Adj."}

# ══════════════════════════════════════════════════════════════════════════════
#  Run pipelines
# ══════════════════════════════════════════════════════════════════════════════

print(f"Loading cache from: {CACHE_DIR}")
market = RealMarket(CACHE_DIR)
T = market.prices.shape[0] - 1
N = market.prices.shape[1]
print(f"Stocks: {N}  |  Trading days: {T}")

pipes = {}
for method in METHODS:
    print(f"  Running: {method}...")
    pipe = TwoLayerPipeline(
        aggregation_method=method,
        use_credibility=True,
        calibrate_tau=True,
    )
    pipe.run(market)
    pipes[method] = pipe

# ══════════════════════════════════════════════════════════════════════════════
#  Helper: extract arrays from pipeline results
# ══════════════════════════════════════════════════════════════════════════════

def get_arrays(pipe):
    prs = pipe.period_results
    Ms      = np.array([pr.M          for pr in prs])
    rets    = np.array([pr.actual_ret for pr in prs])
    preds   = [pr.predicted_dir       for pr in prs]
    actuals = [pr.actual_dir          for pr in prs]
    return Ms, rets, preds, actuals

# ══════════════════════════════════════════════════════════════════════════════
#  1. Equity curve
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(12, 6))

# Buy-and-hold benchmark
_, bench_rets, _, _ = get_arrays(pipes["index_weight"])
bench_equity = np.exp(np.cumsum(bench_rets))
ax.plot(bench_equity, color="gray", linewidth=1.2, linestyle="--", label="Buy & Hold", alpha=0.7)

for method in METHODS:
    Ms, rets, preds, _ = get_arrays(pipes[method])
    tau_u = pipes[method].aggregator.tau_up
    tau_d = pipes[method].aggregator.tau_down
    span  = abs(tau_u - tau_d) + 1e-12

    # Conviction-weighted positions (matches evaluation.py)
    positions = np.zeros(len(rets))
    for i, d in enumerate(preds):
        if d == "Up":
            conv = min(1.0, 0.5 + (Ms[i] - tau_u) / span)
            positions[i] = max(0.1, conv)
        elif d == "Down":
            conv = min(1.0, 0.5 + (tau_d - Ms[i]) / span)
            positions[i] = -max(0.1, conv)

    strat_rets = positions * rets
    equity = np.exp(np.cumsum(strat_rets))
    ax.plot(equity, color=COLOURS[method], linewidth=1.8, label=LABELS[method])

ax.set_title("Equity Curves: Two-Layer INTERCLASS-nB Strategy vs Buy & Hold", fontsize=13, fontweight="bold")
ax.set_xlabel("Trading Day (out-of-sample)")
ax.set_ylabel("Cumulative Equity (starting = 1.0)")
ax.legend(loc="upper left", fontsize=10)
ax.grid(True, alpha=0.3)
ax.axhline(1.0, color="black", linewidth=0.5, linestyle=":")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "equity_curves.png"), dpi=150)
print(f"  Saved: equity_curves.png")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  2. Confusion matrices
# ══════════════════════════════════════════════════════════════════════════════

classes_int = sorted(DIRECTION_ENCODING.values())  # [-1, 0, 1]
class_labels = ["Down", "Neutral", "Up"]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, method in zip(axes, METHODS):
    _, _, preds, actuals = get_arrays(pipes[method])
    yt = encode_directions(actuals)
    yp = encode_directions(preds)
    cm = _confusion_matrix(yt, yp, classes_int)

    # Normalise by row (per true class)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(class_labels, fontsize=9)
    ax.set_yticks(range(3))
    ax.set_yticklabels(class_labels, fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{LABELS[method]}\nMCC={pipes[method].eval_metrics.get('mcc', 0):.4f}", fontsize=11)

    # Annotate cells with count and percentage
    for i in range(3):
        for j in range(3):
            txt = f"{cm[i, j]}\n({cm_norm[i, j]:.0%})"
            colour = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=colour)

fig.suptitle("Confusion Matrices (row-normalised)", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: confusion_matrices.png")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  3. M score distribution + thresholds
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, method in zip(axes, METHODS):
    Ms, _, _, _ = get_arrays(pipes[method])
    tau_u = pipes[method].aggregator.tau_up
    tau_d = pipes[method].aggregator.tau_down

    ax.hist(Ms, bins=40, color=COLOURS[method], alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.axvline(tau_u, color="red",   linewidth=2, linestyle="--", label=f"tau_U={tau_u:.4f}")
    ax.axvline(tau_d, color="blue",  linewidth=2, linestyle="--", label=f"tau_D={tau_d:.4f}")
    ax.set_title(f"{LABELS[method]}", fontsize=11)
    ax.set_xlabel("M score")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)

fig.suptitle("Market Direction Score (M) Distribution with Calibrated Thresholds", fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "m_score_distribution.png"), dpi=150, bbox_inches="tight")
print(f"  Saved: m_score_distribution.png")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  4. Rolling Sharpe (60-day window)
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(12, 5))
roll_window = 60

for method in METHODS:
    Ms, rets, preds, _ = get_arrays(pipes[method])
    tau_u = pipes[method].aggregator.tau_up
    tau_d = pipes[method].aggregator.tau_down
    span  = abs(tau_u - tau_d) + 1e-12

    positions = np.zeros(len(rets))
    for i, d in enumerate(preds):
        if d == "Up":
            conv = min(1.0, 0.5 + (Ms[i] - tau_u) / span)
            positions[i] = max(0.1, conv)
        elif d == "Down":
            conv = min(1.0, 0.5 + (tau_d - Ms[i]) / span)
            positions[i] = -max(0.1, conv)

    strat_rets = positions * rets
    sr = pd.Series(strat_rets)
    rolling_sharpe = (sr.rolling(roll_window).mean() / sr.rolling(roll_window).std()) * np.sqrt(252)
    ax.plot(rolling_sharpe.values, color=COLOURS[method], linewidth=1.2, label=LABELS[method])

ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
ax.axhline(1, color="green", linewidth=0.5, linestyle="--", alpha=0.5)
ax.axhline(-1, color="red", linewidth=0.5, linestyle="--", alpha=0.5)
ax.set_title(f"Rolling Sharpe Ratio ({roll_window}-day window, annualised)", fontsize=13, fontweight="bold")
ax.set_xlabel("Trading Day (out-of-sample)")
ax.set_ylabel("Sharpe Ratio")
ax.legend(loc="best", fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "rolling_sharpe.png"), dpi=150)
print(f"  Saved: rolling_sharpe.png")
plt.close(fig)

# ══════════════════════════════════════════════════════════════════════════════
#  5. Summary CSV
# ══════════════════════════════════════════════════════════════════════════════

rows = []
for method in METHODS:
    m = pipes[method].eval_metrics
    m["method"] = method
    rows.append(m)

df = pd.DataFrame(rows)
cols = ["method", "directional_accuracy", "mcc", "f1_macro",
        "sharpe_ratio", "cumulative_return", "annualised_return",
        "annualised_volatility", "max_drawdown", "win_rate", "rmse", "mae"]
df = df[[c for c in cols if c in df.columns]]
df.to_csv(os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False)
print(f"  Saved: results_summary.csv")

# ══════════════════════════════════════════════════════════════════════════════
#  6. Print final summary
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 75)
print("  FINAL RESULTS SUMMARY")
print("=" * 75)
print(f"  {'Method':<26} {'Dir.Acc':>8} {'MCC':>8} {'Sharpe':>8} {'Cum.Ret':>8} {'MaxDD':>8} {'WinRate':>8}")
print("  " + "-" * 65)
for method in METHODS:
    m = pipes[method].eval_metrics
    print(
        f"  {LABELS[method]:<26} "
        f"{m['directional_accuracy']:>8.4f} "
        f"{m['mcc']:>8.4f} "
        f"{m['sharpe_ratio']:>8.4f} "
        f"{m['cumulative_return']:>8.1%} "
        f"{m['max_drawdown']:>8.1%} "
        f"{m['win_rate']:>8.1%}"
    )
print("=" * 75)
print(f"\n  All outputs saved to: {OUTPUT_DIR}")
print(f"  Files: equity_curves.png, confusion_matrices.png,")
print(f"         m_score_distribution.png, rolling_sharpe.png,")
print(f"         results_summary.csv")
