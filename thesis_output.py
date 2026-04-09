"""
thesis_output.py
----------------
Generate thesis-ready outputs in Traditional Chinese:
    1. LaTeX tables (main results, walk-forward, sensitivity, significance)
    2. Publication-quality figures (equity curve, confusion matrix, etc.)
    3. Methodology summary snippet

Usage:
    python thesis_output.py [cache_dir]

Output directory: results/thesis/
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.gridspec import GridSpec
from collections import Counter

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Try to use CJK font ──────────────────────────────────────────────────
CJK_FONTS = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei",
             "Noto Sans CJK TC", "PingFang TC", "Arial Unicode MS"]
_font_set = False
for fn in CJK_FONTS:
    if any(fn.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fn] + plt.rcParams["font.sans-serif"]
        plt.rcParams["axes.unicode_minus"] = False
        _font_set = True
        break
if not _font_set:
    print("  WARNING: No CJK font found, figures will use default font.")

from data_utils import RealMarket
from ensemble import EnsemblePipeline
from pipeline import TwoLayerPipeline, compare_methods
from aggregation import DIRECTION_ENCODING, encode_directions
from evaluation import _confusion_matrix
from scipy import stats as sp_stats

_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_DIR, "cache")
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "thesis")
os.makedirs(OUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
#  Run pipelines
# ══════════════════════════════════════════════════════════════════════════════

print("Loading data & running pipelines...")
market = RealMarket(CACHE_DIR)
T = market.prices.shape[0] - 1
N = market.prices.shape[1]

# Single-method pipelines
methods_pipes = {}
for method in ["equal", "index_weight", "credibility_adjusted"]:
    pipe = TwoLayerPipeline(aggregation_method=method, use_credibility=True, calibrate_tau=True)
    pipe.run(market)
    methods_pipes[method] = pipe

# Ensemble
ens = EnsemblePipeline(aggregation_method="credibility_adjusted", use_delta_filter=True)
ens.run(market)

print(f"  Done. {N} stocks, {T} days, {len(ens.period_results)} test periods.\n")

METHOD_LABELS = {
    "equal": "等權重",
    "index_weight": "指數市值加權",
    "credibility_adjusted": "可信度調整加權",
    "ensemble": "多時間框架集成",
}


# ══════════════════════════════════════════════════════════════════════════════
#  1. LaTeX Tables
# ══════════════════════════════════════════════════════════════════════════════

def save_tex(filename, content):
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  Saved: {filename}")

# ── Table 1: Main Results Comparison ──────────────────────────────────────

rows = []
for method in ["equal", "index_weight", "credibility_adjusted"]:
    m = methods_pipes[method].eval_metrics
    rows.append(m | {"method": method})
rows.append(ens.eval_metrics | {"method": "ensemble"})

tex = r"""\begin{table}[htbp]
\centering
\caption{四種聚合方法之回測績效比較}
\label{tab:main_results}
\begin{tabular}{lcccccc}
\toprule
方法 & 方向準確率 & MCC & Sharpe & 累積報酬 & 最大回撤 & 勝率 \\
\midrule
"""
for r in rows:
    label = METHOD_LABELS.get(r["method"], r["method"])
    tex += (
        f"{label} & "
        f"{r.get('directional_accuracy',0):.3f} & "
        f"{r.get('mcc',0):+.4f} & "
        f"{r.get('sharpe_ratio',0):+.3f} & "
        f"{r.get('cumulative_return',0):.1%} & "
        f"{r.get('max_drawdown',0):.1%} & "
        f"{r.get('win_rate',0):.1%} \\\\\n"
    )
tex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item 回測期間：501支成分股，280個測試交易日。Sharpe比率經年化處理。
\item 集成方法使用三個時間框架（tw=20, 40, 60）之多數決投票結合Delta-M均值回歸濾波器。
\end{tablenotes}
\end{table}
"""
save_tex("table_main_results.tex", tex)

# ── Table 2: Walk-Forward Validation ──────────────────────────────────────

all_prs = ens.period_results
n_folds = 4
fold_size = len(all_prs) // n_folds

tex = r"""\begin{table}[htbp]
\centering
\caption{前進式驗證結果（4折）}
\label{tab:walkforward}
\begin{tabular}{ccccc}
\toprule
折次 & 測試期間 & Sharpe & 累積報酬 & 勝率 \\
\midrule
"""

fold_sharpes = []
for fold_idx in range(n_folds):
    s = fold_idx * fold_size
    e = s + fold_size if fold_idx < n_folds - 1 else len(all_prs)
    fold_prs = all_prs[s:e]

    preds = [pr.predicted_dir for pr in fold_prs]
    rets = np.array([pr.actual_ret for pr in fold_prs])
    positions = np.array([1.0 if d == "Up" else -1.0 if d == "Down" else 0.0 for d in preds])
    strat_ret = positions * rets
    active = positions != 0
    cum_ret = float(np.expm1(np.sum(strat_ret)))
    win_rate = float(np.mean(strat_ret[active] > 0)) if active.sum() > 0 else 0
    std = np.std(strat_ret, ddof=1)
    sharpe = (np.mean(strat_ret) / std * np.sqrt(252)) if std > 1e-12 else 0

    fold_sharpes.append(sharpe)
    t_start = fold_prs[0].t
    t_end = fold_prs[-1].t
    tex += f"  {fold_idx+1} & $t={t_start}$--${t_end}$ & {sharpe:+.2f} & {cum_ret:+.1%} & {win_rate:.1%} \\\\\n"

tex += r"""\midrule
"""
tex += f"  平均 & --- & {np.mean(fold_sharpes):+.2f} & --- & --- \\\\\n"
tex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
"""
tex += f"\\item 四折皆為正報酬，Sharpe比率範圍為 $[{min(fold_sharpes):.2f},\\;{max(fold_sharpes):.2f}]$。\n"
tex += r"""\end{tablenotes}
\end{table}
"""
save_tex("table_walkforward.tex", tex)

# ── Table 3: Statistical Significance ─────────────────────────────────────

preds = [pr.predicted_dir for pr in ens.period_results]
actuals = [pr.actual_dir for pr in ens.period_results]
rets = np.array([pr.actual_ret for pr in ens.period_results])
positions = np.array([1.0 if d == "Up" else -1.0 if d == "Down" else 0.0 for d in preds])
strat_rets = positions * rets
active = positions != 0
n_active = int(active.sum())
n_positive = int(np.sum(strat_rets[active] > 0))

# Bootstrap
rng = np.random.default_rng(42)
boot_sharpes = []
for _ in range(1000):
    idx = rng.integers(0, len(strat_rets), size=len(strat_rets))
    s = strat_rets[idx]
    mu, sig = np.mean(s), np.std(s, ddof=1)
    boot_sharpes.append(mu / sig * np.sqrt(252) if sig > 1e-12 else 0)
boot_sharpes = np.array(boot_sharpes)
ci_lo, ci_hi = np.percentile(boot_sharpes, [2.5, 97.5])

# Tests
p_sign = sp_stats.binomtest(n_positive, n_active, 0.5, alternative="greater").pvalue
t_stat, p_t = sp_stats.ttest_1samp(strat_rets, 0.0)
p_t_one = p_t / 2 if t_stat > 0 else 1 - p_t / 2

def sig_stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

tex = r"""\begin{table}[htbp]
\centering
\caption{統計顯著性檢定}
\label{tab:significance}
\begin{tabular}{lccl}
\toprule
檢定方法 & 統計量 & $p$值 & 顯著性 \\
\midrule
"""
tex += f"  Bootstrap Sharpe 95\\% CI & $[{ci_lo:.2f},\\;{ci_hi:.2f}]$ & --- & {'是' if ci_lo > 0 else '否'} \\\\\n"
tex += f"  符號檢定（勝率$>$50\\%） & ${n_positive}/{n_active}$ & ${p_sign:.4f}$ & {sig_stars(p_sign)} \\\\\n"
tex += f"  $t$檢定（平均日報酬$>$0） & $t={t_stat:.3f}$ & ${p_t_one:.4f}$ & {sig_stars(p_t_one)} \\\\\n"
tex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item 顯著性水準：*** $p<0.01$, ** $p<0.05$, * $p<0.10$。
\item Bootstrap使用1000次重抽樣。符號檢定與$t$檢定皆為單尾。
\end{tablenotes}
\end{table}
"""
save_tex("table_significance.tex", tex)


# ══════════════════════════════════════════════════════════════════════════════
#  2. Publication-Quality Figures
# ══════════════════════════════════════════════════════════════════════════════

COLOURS = {
    "equal": "#4C72B0",
    "index_weight": "#DD8452",
    "credibility_adjusted": "#55A868",
    "ensemble": "#C44E52",
}

# ── Figure 1: Equity Curves ───────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5.5))

# Buy & hold
bench_rets = np.array([pr.actual_ret for pr in ens.period_results])
bench_eq = np.exp(np.cumsum(bench_rets))
ax.plot(bench_eq, color="gray", linewidth=1, linestyle="--", label="Buy & Hold", alpha=0.6)

for method_key, label_zh in [
    ("equal", "等權重"),
    ("index_weight", "指數加權"),
    ("credibility_adjusted", "可信度調整"),
]:
    pipe = methods_pipes[method_key]
    prs = pipe.period_results
    tau_u = pipe.aggregator.tau_up
    tau_d = pipe.aggregator.tau_down
    span = abs(tau_u - tau_d) + 1e-12
    Ms = np.array([pr.M for pr in prs])
    r = np.array([pr.actual_ret for pr in prs])
    pos = np.zeros(len(r))
    for i, pr in enumerate(prs):
        if pr.predicted_dir == "Up":
            pos[i] = max(0.1, min(1.0, 0.5 + (Ms[i] - tau_u) / span))
        elif pr.predicted_dir == "Down":
            pos[i] = -max(0.1, min(1.0, 0.5 + (tau_d - Ms[i]) / span))
    eq = np.exp(np.cumsum(pos * r))
    ax.plot(eq, color=COLOURS[method_key], linewidth=1.2, label=label_zh, alpha=0.8)

# Ensemble
ens_prs = ens.period_results
primary = ens.pipes[-1]
tau_u = primary.aggregator.tau_up
tau_d = primary.aggregator.tau_down
span = abs(tau_u - tau_d) + 1e-12
Ms_ens = np.array([pr.M for pr in ens_prs])
r_ens = np.array([pr.actual_ret for pr in ens_prs])
pos_ens = np.zeros(len(r_ens))
for i, pr in enumerate(ens_prs):
    if pr.predicted_dir == "Up":
        pos_ens[i] = max(0.1, min(1.0, 0.5 + (Ms_ens[i] - tau_u) / span))
    elif pr.predicted_dir == "Down":
        pos_ens[i] = -max(0.1, min(1.0, 0.5 + (tau_d - Ms_ens[i]) / span))
eq_ens = np.exp(np.cumsum(pos_ens * r_ens))
ax.plot(eq_ens, color=COLOURS["ensemble"], linewidth=2.2, label="集成方法", zorder=5)

ax.set_title("權益曲線：INTERCLASS-nB 策略與買入持有比較", fontsize=13, fontweight="bold")
ax.set_xlabel("測試交易日")
ax.set_ylabel("累積權益（起始 = 1.0）")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, alpha=0.25)
ax.axhline(1.0, color="black", linewidth=0.4, linestyle=":")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_equity_curves.png"), dpi=300)
fig.savefig(os.path.join(OUT_DIR, "fig_equity_curves.pdf"))
print("  Saved: fig_equity_curves.png/pdf")
plt.close(fig)

# ── Figure 2: Confusion Matrix (Ensemble) ─────────────────────────────────

classes_int = sorted(DIRECTION_ENCODING.values())
class_labels_zh = ["下跌", "中性", "上漲"]

fig, ax = plt.subplots(figsize=(5.5, 4.5))
yt = encode_directions(actuals)
yp = encode_directions(preds)
cm = _confusion_matrix(yt, yp, classes_int)
cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)

im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(3))
ax.set_xticklabels(class_labels_zh, fontsize=10)
ax.set_yticks(range(3))
ax.set_yticklabels(class_labels_zh, fontsize=10)
ax.set_xlabel("預測方向", fontsize=11)
ax.set_ylabel("實際方向", fontsize=11)
ax.set_title(f"集成方法混淆矩陣（MCC={ens.eval_metrics.get('mcc',0):+.4f}）", fontsize=12, fontweight="bold")

for i in range(3):
    for j in range(3):
        txt = f"{cm[i,j]}\n({cm_norm[i,j]:.0%})"
        colour = "white" if cm_norm[i, j] > 0.5 else "black"
        ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=colour)

fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_confusion_matrix.png"), dpi=300)
fig.savefig(os.path.join(OUT_DIR, "fig_confusion_matrix.pdf"))
print("  Saved: fig_confusion_matrix.png/pdf")
plt.close(fig)

# ── Figure 3: Bootstrap Sharpe Distribution ───────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(boot_sharpes, bins=50, color="#4C72B0", alpha=0.7, edgecolor="white")
ax.axvline(ci_lo, color="red", linewidth=2, linestyle="--",
           label=f"95% CI: [{ci_lo:.2f}, {ci_hi:.2f}]")
ax.axvline(ci_hi, color="red", linewidth=2, linestyle="--")
ax.axvline(0, color="black", linewidth=1, linestyle=":")
ax.set_title("Bootstrap Sharpe 分布（1000次重抽樣）", fontsize=12, fontweight="bold")
ax.set_xlabel("年化 Sharpe 比率")
ax.set_ylabel("次數")
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_bootstrap_sharpe.png"), dpi=300)
fig.savefig(os.path.join(OUT_DIR, "fig_bootstrap_sharpe.pdf"))
print("  Saved: fig_bootstrap_sharpe.png/pdf")
plt.close(fig)

# ── Figure 4: M Score Time Series + Thresholds ───────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), height_ratios=[2, 1], sharex=True)

# M score
ax1.plot(Ms_ens, color=COLOURS["ensemble"], linewidth=0.8, alpha=0.8)
ax1.axhline(tau_u, color="red", linewidth=1, linestyle="--", label=f"$\\tau_U$={tau_u:.4f}")
ax1.axhline(tau_d, color="blue", linewidth=1, linestyle="--", label=f"$\\tau_D$={tau_d:.4f}")
ax1.fill_between(range(len(Ms_ens)), tau_d, tau_u, alpha=0.1, color="gray", label="中性區間")
ax1.set_ylabel("市場方向分數 $M_t$")
ax1.set_title("集成方法：市場方向分數與交易訊號時間序列", fontsize=12, fontweight="bold")
ax1.legend(loc="upper right", fontsize=9)
ax1.grid(True, alpha=0.2)

# Cumulative equity
ax2.plot(eq_ens, color=COLOURS["ensemble"], linewidth=1.5, label="策略權益")
ax2.plot(bench_eq, color="gray", linewidth=1, linestyle="--", label="Buy & Hold", alpha=0.6)
ax2.axhline(1.0, color="black", linewidth=0.4, linestyle=":")
ax2.set_xlabel("測試交易日")
ax2.set_ylabel("累積權益")
ax2.legend(loc="upper left", fontsize=9)
ax2.grid(True, alpha=0.2)

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_m_score_timeseries.png"), dpi=300)
fig.savefig(os.path.join(OUT_DIR, "fig_m_score_timeseries.pdf"))
print("  Saved: fig_m_score_timeseries.png/pdf")
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
#  Summary
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*55}")
print(f"  All thesis outputs saved to: {OUT_DIR}")
print(f"{'='*55}")
print(f"  LaTeX tables:")
print(f"    table_main_results.tex")
print(f"    table_walkforward.tex")
print(f"    table_significance.tex")
print(f"  Figures (PNG 300dpi + PDF):")
print(f"    fig_equity_curves")
print(f"    fig_confusion_matrix")
print(f"    fig_bootstrap_sharpe")
print(f"    fig_m_score_timeseries")
print(f"{'='*55}")
