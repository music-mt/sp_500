"""
evaluation.py
-------------
Evaluation metrics for the two-layer INTERCLASS-nB prediction framework.

Three tiers of evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~
Tier 1 — Statistical direction accuracy
    Directional Accuracy, Precision, Recall, F1 (macro),
    Balanced Accuracy, Matthews Correlation Coefficient (MCC)

Tier 2 — Return-fit quality
    RMSE, MAE  (between M_t and actual index returns)

Tier 3 — Economic / trading performance
    Cumulative Return, Annualised Return, Annualised Volatility,
    Sharpe Ratio, Maximum Drawdown, Win Rate
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Optional, Sequence

from aggregation import (
    DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL,
    DIRECTION_ENCODING, encode_directions,
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Helpers
# ─────────────────────────────────────────────────────────────────────────────

CLASSES_INT = sorted(DIRECTION_ENCODING.values())   # [-1, 0, 1]


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if abs(b) > 1e-12 else default


def _confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[int],
) -> np.ndarray:
    """Return a K×K confusion matrix (rows = true, cols = predicted)."""
    K = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((K, K), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if yt in idx and yp in idx:
            cm[idx[yt], idx[yp]] += 1
    return cm


# ─────────────────────────────────────────────────────────────────────────────
# 2. Statistical direction metrics
# ─────────────────────────────────────────────────────────────────────────────

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of periods where predicted direction matches actual."""
    return float(np.mean(y_true == y_pred))


def precision_recall_f1_macro(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[int] = CLASSES_INT,
) -> Dict[str, float]:
    """Macro-averaged precision, recall, and F1."""
    cm = _confusion_matrix(y_true, y_pred, classes)
    precisions, recalls, f1s = [], [], []

    for i in range(len(classes)):
        tp  = cm[i, i]
        fp  = cm[:, i].sum() - tp
        fn  = cm[i, :].sum() - tp

        prec = _safe_div(tp, tp + fp)
        rec  = _safe_div(tp, tp + fn)
        f1   = _safe_div(2.0 * prec * rec, prec + rec)

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    return {
        "precision_macro": float(np.mean(precisions)),
        "recall_macro":    float(np.mean(recalls)),
        "f1_macro":        float(np.mean(f1s)),
    }


def balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[int] = CLASSES_INT,
) -> float:
    """Macro-averaged per-class recall (handles class imbalance)."""
    cm = _confusion_matrix(y_true, y_pred, classes)
    recalls = []
    for i in range(len(classes)):
        support = cm[i, :].sum()
        if support > 0:
            recalls.append(cm[i, i] / support)
    return float(np.mean(recalls)) if recalls else 0.0


def mcc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[int] = CLASSES_INT,
) -> float:
    """
    Multiclass Matthews Correlation Coefficient.

    MCC = (Σ_k Σ_l Σ_m C_{kk}C_{lm} - C_{kl}C_{mk}) /
          sqrt((Σ_k Σ_l C_{kl})(Σ_k Σ_l C_{kl}))

    Uses the standard multi-class formula.
    """
    cm = _confusion_matrix(y_true, y_pred, classes).astype(float)
    K  = cm.shape[0]

    # Numerator
    numer = 0.0
    for k in range(K):
        for l in range(K):
            for m in range(K):
                numer += cm[k, k] * cm[l, m] - cm[k, l] * cm[m, k]

    # Denominator
    total = cm.sum()
    if total < 1e-12:
        return 0.0
    row_sums = cm.sum(axis=1)   # actual class counts
    col_sums = cm.sum(axis=0)   # predicted class counts

    denom_a = total ** 2 - float(np.dot(row_sums, row_sums))
    denom_b = total ** 2 - float(np.dot(col_sums, col_sums))
    denom   = np.sqrt(denom_a * denom_b)

    return _safe_div(numer, denom, default=0.0)


def stat_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Bundle all Tier-1 statistical metrics."""
    prf = precision_recall_f1_macro(y_true, y_pred)
    return {
        "directional_accuracy": directional_accuracy(y_true, y_pred),
        **prf,
        "balanced_accuracy":    balanced_accuracy(y_true, y_pred),
        "mcc":                  mcc(y_true, y_pred),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Return-fit metrics
# ─────────────────────────────────────────────────────────────────────────────

def return_fit_metrics(
    M_scores:      np.ndarray,
    actual_returns: np.ndarray,
) -> Dict[str, float]:
    """
    Tier-2: RMSE and MAE between the market direction score M_t
    and the actual index return r_{t+1}.

    M_t is a proxy directional signal, so exact return prediction
    is not expected; these metrics capture calibration quality.
    """
    M = np.asarray(M_scores,      dtype=float)
    r = np.asarray(actual_returns, dtype=float)
    residuals = M - r

    return {
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "mae":  float(np.mean(np.abs(residuals))),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Economic / trading metrics
# ─────────────────────────────────────────────────────────────────────────────

def economic_metrics(
    predicted_directions: Sequence[str],
    actual_returns:       np.ndarray,
    risk_free_rate:       float = 0.02,
    periods_per_year:     int   = 252,
    M_scores:             Optional[np.ndarray] = None,
    tau_up:               Optional[float] = None,
    tau_down:             Optional[float] = None,
) -> Dict[str, float]:
    """
    Tier-3: simulate a long/short/flat trading strategy driven by
    the predicted market direction.

    Strategy rules
    ~~~~~~~~~~~~~~
    Binary mode (M_scores not provided):
    * Predicted "Up"      → position = +1
    * Predicted "Down"    → position = −1
    * Predicted "Neutral" → position =  0

    Conviction-weighted mode (M_scores + thresholds provided):
    * Predicted "Up"      → position = +min(1, (M − τ_U) / |τ_U − τ_D| + 0.5)
    * Predicted "Down"    → position = −min(1, (τ_D − M) / |τ_U − τ_D| + 0.5)
    * Predicted "Neutral" → position =  0

    Parameters
    ----------
    predicted_directions : sequence of 'Up'/'Down'/'Neutral' labels.
    actual_returns       : (T,) next-period log-return of the S&P 500 index.
    risk_free_rate       : annual risk-free rate for Sharpe computation.
    periods_per_year     : 252 for daily, 12 for monthly, etc.
    M_scores             : (T,) market direction scores (optional).
    tau_up               : upper threshold for conviction scaling.
    tau_down             : lower threshold for conviction scaling.

    Returns
    -------
    dict with keys: cumulative_return, annualised_return,
                    annualised_volatility, sharpe_ratio, max_drawdown, win_rate.
    """
    r = np.asarray(actual_returns, dtype=float)

    use_conviction = (
        M_scores is not None and tau_up is not None and tau_down is not None
    )

    if use_conviction:
        M = np.asarray(M_scores, dtype=float)
        span = abs(tau_up - tau_down) + 1e-12
        positions = np.zeros(len(r))
        for i, d in enumerate(predicted_directions):
            if d == DIRECTION_UP:
                # Scale: 0.5 at threshold, up to 1.0 for strong conviction
                conv = min(1.0, 0.5 + (M[i] - tau_up) / span)
                positions[i] = max(0.1, conv)
            elif d == DIRECTION_DOWN:
                conv = min(1.0, 0.5 + (tau_down - M[i]) / span)
                positions[i] = -max(0.1, conv)
            # Neutral → 0
    else:
        positions = np.array([
            1.0  if d == DIRECTION_UP
            else -1.0 if d == DIRECTION_DOWN
            else  0.0
            for d in predicted_directions
        ])

    strat_returns = positions * r
    n = len(strat_returns)

    # Cumulative return
    cum_return = float(np.expm1(np.sum(strat_returns)))

    # Annualised return
    ann_return = float(np.expm1(np.mean(strat_returns) * periods_per_year))

    # Annualised volatility
    ann_vol = float(np.std(strat_returns, ddof=1) * np.sqrt(periods_per_year))

    # Sharpe ratio (excess over risk-free)
    daily_rf   = risk_free_rate / periods_per_year
    excess     = strat_returns - daily_rf
    sharpe     = _safe_div(
        float(np.mean(excess)) * periods_per_year,
        float(np.std(excess, ddof=1) * np.sqrt(periods_per_year)),
    )

    # Maximum drawdown
    equity_curve = np.exp(np.cumsum(strat_returns))
    running_max  = np.maximum.accumulate(equity_curve)
    drawdowns    = (equity_curve - running_max) / (running_max + 1e-12)
    max_drawdown = float(np.min(drawdowns))

    # Win rate (fraction of non-zero-position periods with positive return)
    active_mask = positions != 0.0
    if active_mask.sum() == 0:
        win_rate = 0.0
    else:
        win_rate = float(np.mean(strat_returns[active_mask] > 0))

    return {
        "cumulative_return":    cum_return,
        "annualised_return":    ann_return,
        "annualised_volatility": ann_vol,
        "sharpe_ratio":         sharpe,
        "max_drawdown":         max_drawdown,
        "win_rate":             win_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. All-in-one evaluator
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_all(
    y_true_directions:    Sequence[str],
    y_pred_directions:    Sequence[str],
    M_scores:             np.ndarray,
    actual_returns:       np.ndarray,
    risk_free_rate:       float = 0.02,
    periods_per_year:     int   = 252,
    tau_up:               Optional[float] = None,
    tau_down:             Optional[float] = None,
) -> Dict[str, float]:
    """
    Run all three evaluation tiers and return a flat metric dictionary.

    Parameters
    ----------
    y_true_directions : ground-truth direction labels ('Up'/'Down'/'Neutral').
    y_pred_directions : predicted direction labels.
    M_scores          : (T,) market direction scores from Layer 2.
    actual_returns    : (T,) actual next-period index log-returns.
    tau_up, tau_down  : thresholds for conviction-weighted position sizing.
    """
    yt = encode_directions(list(y_true_directions))
    yp = encode_directions(list(y_pred_directions))

    results: Dict[str, float] = {}
    results.update(stat_metrics(yt, yp))
    results.update(return_fit_metrics(M_scores, actual_returns))
    results.update(economic_metrics(
        y_pred_directions, actual_returns,
        risk_free_rate, periods_per_year,
        M_scores=M_scores,
        tau_up=tau_up,
        tau_down=tau_down,
    ))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6. Formatting helper
# ─────────────────────────────────────────────────────────────────────────────

def format_metrics_table(metrics: Dict[str, float]) -> str:
    """Return a human-readable table of evaluation results."""
    lines = [
        "┌──────────────────────────────────────────┐",
        "│          EVALUATION RESULTS               │",
        "├──────────────────────────────────────────┤",
        "│  TIER 1 — Statistical Direction Accuracy  │",
        "├──────────────────────────────────────────┤",
    ]
    tier1_keys = [
        "directional_accuracy", "precision_macro", "recall_macro",
        "f1_macro", "balanced_accuracy", "mcc",
    ]
    tier2_keys = ["rmse", "mae"]
    tier3_keys = [
        "cumulative_return", "annualised_return", "annualised_volatility",
        "sharpe_ratio", "max_drawdown", "win_rate",
    ]

    def _row(k, v):
        label = k.replace("_", " ").title()
        return f"│  {label:<28} {v:>8.4f}  │"

    for k in tier1_keys:
        if k in metrics:
            lines.append(_row(k, metrics[k]))

    lines += [
        "├──────────────────────────────────────────┤",
        "│  TIER 2 — Return Fit                      │",
        "├──────────────────────────────────────────┤",
    ]
    for k in tier2_keys:
        if k in metrics:
            lines.append(_row(k, metrics[k]))

    lines += [
        "├──────────────────────────────────────────┤",
        "│  TIER 3 — Economic / Trading Performance  │",
        "├──────────────────────────────────────────┤",
    ]
    for k in tier3_keys:
        if k in metrics:
            lines.append(_row(k, metrics[k]))

    lines.append("└──────────────────────────────────────────┘")
    return "\n".join(lines)
