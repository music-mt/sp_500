"""
robustness.py
-------------
Robustness analysis for the INTERCLASS-nB ensemble pipeline:

    1. Walk-Forward Validation — split data into K folds, train/test sequentially
    2. Parameter Sensitivity — vary key parameters and measure impact
    3. Statistical Significance — bootstrap confidence intervals + sign test

Usage:
    python robustness.py [cache_dir]

Output:
    results/robustness_walkforward.png
    results/robustness_sensitivity.png
    results/robustness_summary.csv
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

from data_utils import RealMarket
from ensemble import EnsemblePipeline
from pipeline import TwoLayerPipeline
from aggregation import DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL

_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_DIR, "cache")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading market data...")
market = RealMarket(CACHE_DIR)
T = market.prices.shape[0] - 1
N = market.prices.shape[1]
print(f"  {N} stocks, {T} trading days\n")


# ══════════════════════════════════════════════════════════════════════════════
#  1. Walk-Forward Validation
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_validation(market, ens_results, n_folds=4):
    """
    Split the pre-computed ensemble results into n_folds sequential folds.
    Evaluates each fold independently.
    """
    max_tw = 60
    all_prs = ens_results
    total_test = len(all_prs)
    fold_size = total_test // n_folds

    print(f"{'='*60}")
    print(f"  1. WALK-FORWARD VALIDATION  ({n_folds} folds, {fold_size} days each)")
    print(f"{'='*60}")

    fold_results = []

    for fold_idx in range(n_folds):
        fold_start = fold_idx * fold_size
        fold_end = fold_start + fold_size if fold_idx < n_folds - 1 else total_test
        fold_prs = all_prs[fold_start:fold_end]

        if len(fold_prs) < 10:
            continue

        y_pred = [pr.predicted_dir for pr in fold_prs]
        y_true = [pr.actual_dir    for pr in fold_prs]
        M_arr  = np.array([pr.M          for pr in fold_prs])
        r_arr  = np.array([pr.actual_ret for pr in fold_prs])

        # Compute metrics manually for this fold
        correct = sum(1 for p, a in zip(y_pred, y_true) if p == a)
        dir_acc = correct / len(y_pred)

        # Strategy returns
        positions = np.array([
            1.0 if d == DIRECTION_UP
            else -1.0 if d == DIRECTION_DOWN
            else 0.0
            for d in y_pred
        ])
        strat_ret = positions * r_arr
        active = positions != 0
        win_rate = float(np.mean(strat_ret[active] > 0)) if active.sum() > 0 else 0

        cum_ret = float(np.expm1(np.sum(strat_ret)))
        ann_vol = float(np.std(strat_ret, ddof=1) * np.sqrt(252))
        mean_daily = float(np.mean(strat_ret))
        std_daily = float(np.std(strat_ret, ddof=1))
        sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 1e-12 else 0.0

        fold_results.append({
            "fold": fold_idx + 1,
            "period": f"t={fold_start}-{fold_end-1}",
            "n_days": len(fold_prs),
            "dir_acc": dir_acc,
            "sharpe": sharpe,
            "cum_ret": cum_ret,
            "win_rate": win_rate,
            "ann_vol": ann_vol,
            "n_up": y_pred.count("Up"),
            "n_down": y_pred.count("Down"),
            "n_neutral": y_pred.count("Neutral"),
        })

        print(
            f"  Fold {fold_idx+1}: {fold_prs[0].t}-{fold_prs[-1].t}  "
            f"DirAcc={dir_acc:.3f}  Sharpe={sharpe:+.2f}  "
            f"CumRet={cum_ret:+.1%}  WinRate={win_rate:.1%}"
        )

    return fold_results


# ══════════════════════════════════════════════════════════════════════════════
#  2. Parameter Sensitivity
# ══════════════════════════════════════════════════════════════════════════════

def parameter_sensitivity(market):
    """
    Vary key parameters one at a time and measure Sharpe / MCC impact.
    """
    print(f"\n{'='*60}")
    print(f"  2. PARAMETER SENSITIVITY ANALYSIS")
    print(f"{'='*60}")

    results = []

    # 2a. Training window sensitivity (single-pipeline, fast)
    print("\n  [a] Training window (single-pipeline):")
    from config import FrameworkConfig, BacktestConfig
    for tw in [20, 40, 60, 80]:
        if tw >= T - 20:
            continue
        cfg = FrameworkConfig(backtest=BacktestConfig(training_window=tw))
        pipe = TwoLayerPipeline(
            config=cfg,
            aggregation_method="credibility_adjusted",
            use_credibility=True,
            calibrate_tau=True,
        )
        pipe.run(market)
        m = pipe.eval_metrics
        results.append({
            "param": "training_window",
            "value": tw,
            "sharpe": m.get("sharpe_ratio", 0),
            "mcc": m.get("mcc", 0),
            "dir_acc": m.get("directional_accuracy", 0),
            "win_rate": m.get("win_rate", 0),
        })
        print(f"    tw={tw:>3d}: Sharpe={m.get('sharpe_ratio',0):+.3f}  MCC={m.get('mcc',0):+.4f}")

    # 2b. Delta-M filter effect (ensemble, 2 runs)
    print("\n  [b] Delta-M filter toggle:")
    for use_delta in [False, True]:
        ens = EnsemblePipeline(
            aggregation_method="credibility_adjusted",
            use_delta_filter=use_delta,
        )
        ens.run(market)
        m = ens.eval_metrics
        results.append({
            "param": "delta_filter",
            "value": use_delta,
            "sharpe": m.get("sharpe_ratio", 0),
            "mcc": m.get("mcc", 0),
            "dir_acc": m.get("directional_accuracy", 0),
            "win_rate": m.get("win_rate", 0),
        })
        label = "ON" if use_delta else "OFF"
        print(f"    delta_filter={label}: Sharpe={m.get('sharpe_ratio',0):+.3f}  MCC={m.get('mcc',0):+.4f}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  3. Statistical Significance
# ══════════════════════════════════════════════════════════════════════════════

def statistical_significance(market, n_bootstrap=1000, ens_precomputed=None):
    """
    Bootstrap confidence intervals for Sharpe ratio and sign test for
    directional accuracy vs random baseline.
    """
    print(f"\n{'='*60}")
    print(f"  3. STATISTICAL SIGNIFICANCE TESTS")
    print(f"{'='*60}")

    if ens_precomputed is not None:
        ens = ens_precomputed
    else:
        ens = EnsemblePipeline(
            aggregation_method="credibility_adjusted",
            use_delta_filter=True,
        )
        ens.run(market)

    preds   = [pr.predicted_dir for pr in ens.period_results]
    actuals = [pr.actual_dir    for pr in ens.period_results]
    rets    = np.array([pr.actual_ret for pr in ens.period_results])

    # Strategy returns
    positions = np.array([
        1.0 if d == DIRECTION_UP
        else -1.0 if d == DIRECTION_DOWN
        else 0.0
        for d in preds
    ])
    strat_rets = positions * rets
    n = len(strat_rets)

    # 3a. Bootstrap Sharpe ratio CI
    print(f"\n  [a] Bootstrap Sharpe Ratio ({n_bootstrap} samples):")
    rng = np.random.default_rng(42)
    boot_sharpes = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sample = strat_rets[idx]
        mu = np.mean(sample)
        sigma = np.std(sample, ddof=1)
        if sigma > 1e-12:
            boot_sharpes.append(mu / sigma * np.sqrt(252))
        else:
            boot_sharpes.append(0)

    boot_sharpes = np.array(boot_sharpes)
    ci_lo = np.percentile(boot_sharpes, 2.5)
    ci_hi = np.percentile(boot_sharpes, 97.5)
    print(f"    Sharpe = {np.mean(boot_sharpes):.3f}  95% CI: [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"    Significantly > 0: {'YES' if ci_lo > 0 else 'NO'}")

    # 3b. Sign test: strategy mean return > 0?
    active = positions != 0
    active_rets = strat_rets[active]
    n_active = len(active_rets)
    n_positive = np.sum(active_rets > 0)
    # Binomial test: H0: p=0.5
    p_value_sign = sp_stats.binomtest(int(n_positive), n_active, 0.5, alternative="greater").pvalue

    print(f"\n  [b] Sign Test (strategy returns > 0):")
    print(f"    Active trades: {n_active}")
    print(f"    Positive: {n_positive} ({n_positive/n_active:.1%})")
    print(f"    p-value (one-sided): {p_value_sign:.4f}")
    print(f"    Significant at 5%: {'YES' if p_value_sign < 0.05 else 'NO'}")

    # 3c. Direction accuracy vs random baseline
    # Under random guessing with 3 classes, expected accuracy = 1/3
    correct = sum(1 for p, a in zip(preds, actuals) if p == a)
    # Binomial test: H0: accuracy = 1/3
    p_value_acc = sp_stats.binomtest(correct, n, 1/3, alternative="greater").pvalue

    print(f"\n  [c] Direction Accuracy vs Random (1/3 baseline):")
    print(f"    Correct: {correct}/{n} ({correct/n:.1%})")
    print(f"    p-value: {p_value_acc:.4f}")
    print(f"    Significant at 5%: {'YES' if p_value_acc < 0.05 else 'NO'}")

    # 3d. t-test: mean daily strategy return > 0
    t_stat, p_value_t = sp_stats.ttest_1samp(strat_rets, 0.0)
    p_one_sided = p_value_t / 2 if t_stat > 0 else 1 - p_value_t / 2

    print(f"\n  [d] t-test (mean daily return > 0):")
    print(f"    Mean daily return: {np.mean(strat_rets)*10000:.2f} bps")
    print(f"    t-statistic: {t_stat:.3f}")
    print(f"    p-value (one-sided): {p_one_sided:.4f}")
    print(f"    Significant at 5%: {'YES' if p_one_sided < 0.05 else 'NO'}")

    return {
        "sharpe_ci_lo": ci_lo,
        "sharpe_ci_hi": ci_hi,
        "sharpe_mean": float(np.mean(boot_sharpes)),
        "sign_test_p": p_value_sign,
        "acc_test_p": p_value_acc,
        "ttest_p": p_one_sided,
        "ttest_t": t_stat,
        "n_bootstrap": n_bootstrap,
        "boot_sharpes": boot_sharpes,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Run all analyses
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Run ensemble once, reuse for walk-forward and significance
    print("Running primary ensemble pipeline...")
    primary_ens = EnsemblePipeline(
        aggregation_method="credibility_adjusted",
        use_delta_filter=True,
    )
    primary_ens.run(market)
    print()

    # 1. Walk-forward (reuses primary_ens results)
    wf_results = walk_forward_validation(market, primary_ens.period_results, n_folds=4)

    # 2. Sensitivity
    sens_results = parameter_sensitivity(market)

    # 3. Significance (reuses primary_ens)
    sig_results = statistical_significance(market, ens_precomputed=primary_ens)

    # ══════════════════════════════════════════════════════════════════════
    #  Plots
    # ══════════════════════════════════════════════════════════════════════

    # Plot 1: Walk-forward fold comparison
    if wf_results:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        folds = [r["fold"] for r in wf_results]

        axes[0].bar(folds, [r["sharpe"] for r in wf_results], color="#55A868", edgecolor="white")
        axes[0].axhline(0, color="black", linewidth=0.5)
        axes[0].set_title("Sharpe Ratio per Fold")
        axes[0].set_xlabel("Fold")
        axes[0].set_ylabel("Sharpe")

        axes[1].bar(folds, [r["cum_ret"] for r in wf_results], color="#DD8452", edgecolor="white")
        axes[1].axhline(0, color="black", linewidth=0.5)
        axes[1].set_title("Cumulative Return per Fold")
        axes[1].set_xlabel("Fold")
        axes[1].set_ylabel("Return")
        axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

        axes[2].bar(folds, [r["win_rate"] for r in wf_results], color="#4C72B0", edgecolor="white")
        axes[2].axhline(0.5, color="red", linewidth=1, linestyle="--", label="50%")
        axes[2].set_title("Win Rate per Fold")
        axes[2].set_xlabel("Fold")
        axes[2].set_ylabel("Win Rate")
        axes[2].legend()

        fig.suptitle("Walk-Forward Validation (4 Folds)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "robustness_walkforward.png"), dpi=150)
        print(f"\n  Saved: robustness_walkforward.png")
        plt.close(fig)

    # Plot 2: Sensitivity — training window
    tw_sens = [r for r in sens_results if r["param"] == "training_window"]
    if tw_sens:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
        tws = [r["value"] for r in tw_sens]
        ax1.plot(tws, [r["sharpe"] for r in tw_sens], "o-", color="#55A868", linewidth=2)
        ax1.axhline(0, color="black", linewidth=0.5)
        ax1.set_title("Sharpe vs Training Window")
        ax1.set_xlabel("Training Window (days)")
        ax1.set_ylabel("Sharpe Ratio")
        ax1.grid(True, alpha=0.3)

        ax2.plot(tws, [r["mcc"] for r in tw_sens], "s-", color="#DD8452", linewidth=2)
        ax2.axhline(0, color="black", linewidth=0.5)
        ax2.set_title("MCC vs Training Window")
        ax2.set_xlabel("Training Window (days)")
        ax2.set_ylabel("MCC")
        ax2.grid(True, alpha=0.3)

        fig.suptitle("Parameter Sensitivity: Training Window", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "robustness_sensitivity.png"), dpi=150)
        print(f"  Saved: robustness_sensitivity.png")
        plt.close(fig)

    # Plot 3: Bootstrap Sharpe distribution
    if "boot_sharpes" in sig_results:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(sig_results["boot_sharpes"], bins=50, color="#4C72B0", alpha=0.7, edgecolor="white")
        ax.axvline(sig_results["sharpe_ci_lo"], color="red", linewidth=2, linestyle="--",
                   label=f"95% CI: [{sig_results['sharpe_ci_lo']:.2f}, {sig_results['sharpe_ci_hi']:.2f}]")
        ax.axvline(sig_results["sharpe_ci_hi"], color="red", linewidth=2, linestyle="--")
        ax.axvline(0, color="black", linewidth=1, linestyle=":")
        ax.set_title("Bootstrap Distribution of Sharpe Ratio (1000 samples)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Annualised Sharpe Ratio")
        ax.set_ylabel("Count")
        ax.legend(fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR, "robustness_bootstrap.png"), dpi=150)
        print(f"  Saved: robustness_bootstrap.png")
        plt.close(fig)

    # ══════════════════════════════════════════════════════════════════════
    #  Summary CSV
    # ══════════════════════════════════════════════════════════════════════

    summary_rows = []
    for r in wf_results:
        summary_rows.append({"test": f"walk_forward_fold_{r['fold']}", **r})
    for r in sens_results:
        summary_rows.append({"test": f"sensitivity_{r['param']}_{r['value']}", **r})
    summary_rows.append({
        "test": "significance",
        "sharpe_ci": f"[{sig_results['sharpe_ci_lo']:.3f}, {sig_results['sharpe_ci_hi']:.3f}]",
        "sign_test_p": sig_results["sign_test_p"],
        "acc_test_p": sig_results["acc_test_p"],
        "ttest_p": sig_results["ttest_p"],
    })

    df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(OUTPUT_DIR, "robustness_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: robustness_summary.csv")

    # Final summary
    print(f"\n{'='*60}")
    print(f"  ROBUSTNESS SUMMARY")
    print(f"{'='*60}")
    if wf_results:
        sharpes = [r["sharpe"] for r in wf_results]
        print(f"  Walk-Forward: {sum(1 for s in sharpes if s > 0)}/{len(sharpes)} folds profitable")
        print(f"    Sharpe range: [{min(sharpes):.2f}, {max(sharpes):.2f}]")
    print(f"  Bootstrap Sharpe 95% CI: [{sig_results['sharpe_ci_lo']:.3f}, {sig_results['sharpe_ci_hi']:.3f}]")
    print(f"  Sign test p-value: {sig_results['sign_test_p']:.4f} {'***' if sig_results['sign_test_p'] < 0.01 else '**' if sig_results['sign_test_p'] < 0.05 else 'ns'}")
    print(f"  t-test p-value:    {sig_results['ttest_p']:.4f} {'***' if sig_results['ttest_p'] < 0.01 else '**' if sig_results['ttest_p'] < 0.05 else 'ns'}")
    print(f"{'='*60}")
