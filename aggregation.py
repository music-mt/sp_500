"""
aggregation.py
--------------
Layer 2 of the two-layer framework: weighted aggregation of stock-level
INTERCLASS-nB classification signals into a market-direction score for
the S&P 500 index.

Market direction score
~~~~~~~~~~~~~~~~~~~~~~
    M_t = Σ_{j=1}^{N_t}  ω_{j,t} · g_{j,t}

where
    g_{j,t}  =  s(c_{j,t}) · u_{j,t}   (direction score × credibility)
    ω_{j,t}  =  aggregation weight for stock j at period t

Three weighting schemes
~~~~~~~~~~~~~~~~~~~~~~~
    1. equal            ω_{j,t} = 1 / N_t
    2. index_weight     ω_{j,t} = market-cap weight  (as in the S&P 500)
    3. credibility_adj  ω_{j,t}* = ω_{j,t} · u_{j,t} / Σ_k ω_{k,t} · u_{k,t}

Index direction prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~
    ŷ_{t+1} = "Up"      if  M_t > τ_U
             "Down"     if  M_t < τ_D
             "Neutral"  otherwise

τ_U and τ_D are calibrated on the training sample.
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Tuple, Optional, Literal


# ─────────────────────────────────────────────────────────────────────────────
# 1. Weight computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_weights(
    method:        Literal["equal", "index_weight", "credibility_adjusted"],
    n_stocks:      int,
    index_weights: Optional[np.ndarray] = None,
    credibilities: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute normalised aggregation weights  ω_{j,t}.

    Parameters
    ----------
    method        : one of  'equal', 'index_weight', 'credibility_adjusted'.
    n_stocks      : N_t, number of constituent stocks at time t.
    index_weights : (N_t,) array of market-cap weights (required for
                    'index_weight' and 'credibility_adjusted' methods).
    credibilities : (N_t,) array of  u_{j,t}  from INTERCLASS-nB
                    (required for 'credibility_adjusted').

    Returns
    -------
    weights : (N_t,) normalised weights that sum to 1.
    """
    if method == "equal":
        w = np.ones(n_stocks, dtype=float) / n_stocks

    elif method == "index_weight":
        if index_weights is None:
            raise ValueError("index_weights required for 'index_weight' method.")
        w = np.asarray(index_weights, dtype=float)
        w = w / (w.sum() + 1e-12)

    elif method == "credibility_adjusted":
        if index_weights is None or credibilities is None:
            raise ValueError(
                "Both index_weights and credibilities required for "
                "'credibility_adjusted' method."
            )
        w0  = np.asarray(index_weights, dtype=float)
        u   = np.asarray(credibilities, dtype=float)
        w0u = w0 * u
        denom = w0u.sum() + 1e-12
        w = w0u / denom

    else:
        raise ValueError(f"Unknown aggregation method: '{method}'.")

    return w


# ─────────────────────────────────────────────────────────────────────────────
# 2. Market direction score
# ─────────────────────────────────────────────────────────────────────────────

def market_direction_score(
    direction_scores: np.ndarray,
    credibilities:    np.ndarray,
    weights:          np.ndarray,
    use_credibility_in_signal: bool = True,
) -> float:
    """
    Compute  M_t  = Σ ω_{j,t} · g_{j,t}.

    Parameters
    ----------
    direction_scores         : (N,) array of  s(c_{j,t})  ∈ {−2,−1,0,+1,+2}.
    credibilities            : (N,) array of  u_{j,t}  ∈ [0, 1].
    weights                  : (N,) normalised aggregation weights.
    use_credibility_in_signal: if True,  g_{j,t} = s · u;
                               if False, g_{j,t} = s  (pure class label).

    Returns
    -------
    M_t : scalar market direction score.
    """
    s = np.asarray(direction_scores, dtype=float)
    u = np.asarray(credibilities,    dtype=float)
    w = np.asarray(weights,          dtype=float)

    g = s * u if use_credibility_in_signal else s
    return float(np.dot(w, g))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Threshold calibration on training sample
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_thresholds(
    M_train:       np.ndarray,
    Y_train:       np.ndarray,
    quantile_lo:   float = 0.33,
    quantile_hi:   float = 0.67,
    optimize:      bool  = True,
) -> Tuple[float, float]:
    """
    Calibrate direction thresholds (τ_D, τ_U) on training-window scores.

    Two strategies:
      1. (optimize=False) Simple quantile split at tertiles.
      2. (optimize=True)  Grid search over quantile pairs to maximise
         in-sample Sharpe ratio of the direction-trading strategy.

    Parameters
    ----------
    M_train    : (T_train,) market direction scores on training data.
    Y_train    : (T_train,) actual index returns.
    quantile_lo: default lower quantile for fallback (0.33).
    quantile_hi: default upper quantile for fallback (0.67).
    optimize   : if True, run Sharpe-maximising grid search.

    Returns
    -------
    (tau_down, tau_up) — direction thresholds.
    """
    M = np.asarray(M_train, dtype=float)
    R = np.asarray(Y_train, dtype=float)

    if not optimize or len(M) < 10:
        tau_down = float(np.nanquantile(M, quantile_lo))
        tau_up   = float(np.nanquantile(M, quantile_hi))
        return tau_down, tau_up

    # Grid search: try quantile pairs and pick the one that maximises
    # in-sample Sharpe of the long/short/flat strategy.
    best_sharpe = -np.inf
    best_pair   = (quantile_lo, quantile_hi)
    q_grid      = np.arange(0.15, 0.86, 0.05)

    for q_lo in q_grid:
        tau_d = float(np.nanquantile(M, q_lo))
        for q_hi in q_grid:
            if q_hi <= q_lo + 0.05:
                continue
            tau_u = float(np.nanquantile(M, q_hi))
            if tau_u <= tau_d + 1e-8:
                continue

            # Simulate strategy
            positions = np.where(M > tau_u, 1.0,
                        np.where(M < tau_d, -1.0, 0.0))
            strat_ret = positions * R

            active = positions != 0.0
            if active.sum() < 3:
                continue

            mean_r = np.mean(strat_ret)
            std_r  = np.std(strat_ret, ddof=1)
            if std_r < 1e-12:
                continue

            sharpe = mean_r / std_r
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_pair   = (q_lo, q_hi)

    tau_down = float(np.nanquantile(M, best_pair[0]))
    tau_up   = float(np.nanquantile(M, best_pair[1]))
    return tau_down, tau_up


# ─────────────────────────────────────────────────────────────────────────────
# 4. Index direction prediction
# ─────────────────────────────────────────────────────────────────────────────

DIRECTION_UP      = "Up"
DIRECTION_DOWN    = "Down"
DIRECTION_NEUTRAL = "Neutral"

# Numeric encoding for metrics computation
DIRECTION_ENCODING = {
    DIRECTION_UP:      1,
    DIRECTION_NEUTRAL: 0,
    DIRECTION_DOWN:   -1,
}


def predict_direction(
    M:        float,
    tau_up:   float,
    tau_down: float,
) -> str:
    """
    Map market direction score to a discrete  Up / Neutral / Down  label.

        ŷ = Up      if  M > τ_U
            Down    if  M < τ_D
            Neutral otherwise
    """
    if M > tau_up:
        return DIRECTION_UP
    elif M < tau_down:
        return DIRECTION_DOWN
    else:
        return DIRECTION_NEUTRAL


def predict_directions_batch(
    scores:   np.ndarray,
    tau_up:   float,
    tau_down: float,
) -> List[str]:
    """Apply predict_direction to a vector of scores."""
    return [predict_direction(float(m), tau_up, tau_down) for m in scores]


def encode_directions(labels: List[str]) -> np.ndarray:
    """Convert string direction labels to integer codes {−1, 0, +1}."""
    return np.array([DIRECTION_ENCODING[l] for l in labels], dtype=int)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Aggregator  (single-period convenience wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class MarketAggregator:
    """
    One-stop aggregation object for Layer 2.

    Example
    -------
    agg = MarketAggregator(method="credibility_adjusted",
                           tau_up=0.3, tau_down=-0.3)
    result = agg.aggregate(
        direction_scores, credibilities, index_weights)
    # result = {"M": float, "direction": str, "weights": ndarray}
    """

    def __init__(
        self,
        method:                    str   = "index_weight",
        tau_up:                    float = 0.30,
        tau_down:                  float = -0.30,
        use_credibility_in_signal: bool  = True,
    ):
        self.method                    = method
        self.tau_up                    = tau_up
        self.tau_down                  = tau_down
        self.use_credibility_in_signal = use_credibility_in_signal

    # ------------------------------------------------------------------
    def aggregate(
        self,
        direction_scores: np.ndarray,
        credibilities:    np.ndarray,
        index_weights:    Optional[np.ndarray] = None,
    ) -> dict:
        """
        Run the full Layer-2 aggregation for one time period.

        Returns
        -------
        dict with keys:
            M         : market direction score (float)
            direction : 'Up' / 'Neutral' / 'Down' (str)
            weights   : normalised aggregation weights (ndarray)
        """
        n = len(direction_scores)
        w = compute_weights(
            method        = self.method,
            n_stocks      = n,
            index_weights = index_weights,
            credibilities = credibilities,
        )
        M = market_direction_score(
            direction_scores           = direction_scores,
            credibilities              = credibilities,
            weights                    = w,
            use_credibility_in_signal  = self.use_credibility_in_signal,
        )
        direction = predict_direction(M, self.tau_up, self.tau_down)

        return {
            "M":         M,
            "direction": direction,
            "weights":   w,
        }

    # ------------------------------------------------------------------
    def calibrate(
        self,
        M_train: np.ndarray,
        Y_train: np.ndarray,
    ) -> "MarketAggregator":
        """Update τ_U, τ_D using training-window data."""
        self.tau_down, self.tau_up = calibrate_thresholds(M_train, Y_train)
        return self
