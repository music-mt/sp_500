"""
config.py
---------
Global parameters for the two-layer INTERCLASS-nB / S&P 500 direction
prediction framework.

Layer 1  →  INTERCLASS-nB  (stock-level multicriteria ordinal classification)
Layer 2  →  Weighted aggregation  (market direction score → index Up/Down/Neutral)

Parameters follow the original Fernández et al. (2021) study as the baseline.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# 1. INTERCLASS-nB core parameters
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class InterclassParams:
    # Credibility threshold  (δ) — minimum credibility to accept outranking
    delta: float = 0.51

    # Strong-majority threshold (λ) — can be a scalar (midpoint) or an interval
    # Original paper uses λ ∈ [0.51, 0.66]; midpoint = 0.585
    lambda_val: float = 0.585
    lambda_range: Tuple[float, float] = (0.51, 0.66)

    # Indifference threshold  q_i  (same for every criterion here)
    # Original paper: q ∈ [0, 0.1]  → midpoint 0.05
    q: float = 0.05
    q_range: Tuple[float, float] = (0.0, 0.10)

    # Preference threshold  p_i
    # Original paper: p ∈ [0.1, 0.2]  → midpoint 0.15
    p: float = 0.15
    p_range: Tuple[float, float] = (0.10, 0.20)

    # Veto threshold  v_i
    # Original paper: v ∈ [0.5, 0.7]  → midpoint 0.60
    v: float = 0.60
    v_range: Tuple[float, float] = (0.50, 0.70)

    # Criterion weights  w_i  (equal weights → 1/6 each)
    n_criteria: int = 6
    weights: List[float] = field(
        default_factory=lambda: [1 / 6] * 6
    )

    # --- Interval number pessimism coefficient α
    # ρ_final = α * ρ_optimistic + (1 − α) * ρ_pessimistic
    # α = 0.5  →  neutral (midpoint credibility)
    alpha_interval: float = 0.5


# ─────────────────────────────────────────────────────────────────────────────
# 2. Class schema  (expanded from original 2-class to 5-class)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClassSchema:
    """Defines ordered classes and their direction scores."""

    n_classes: int = 5

    names: List[str] = field(default_factory=lambda: [
        "C1_BearishStrong",   # 明確看跌
        "C2_BearishMild",     # 中性偏跌
        "C3_Neutral",         # 中性
        "C4_BullishMild",     # 中性偏多
        "C5_BullishStrong",   # 明確看多
    ])

    # s(c_{j,t}) scores mapped onto integers {−2, −1, 0, +1, +2}
    direction_scores: Dict[int, int] = field(default_factory=lambda: {
        1: -2,
        2: -1,
        3:  0,
        4: +1,
        5: +2,
    })

    # Boundary profiles between consecutive class pairs
    # Each profile is a 6-element list:
    #   [RoA, PtE, PtB, PtS, RoE, ForecastedReturn]
    # The first 5 criteria are normalised to [0,1].
    # ForecastedReturn is an interval [lo, hi].
    #
    # For 5 classes we need 4 boundaries  b1…b4  where  b_k  separates  C_k / C_{k+1}.
    # Values are linearly interpolated from the original paper's 3-profile design
    # (anti-ideal, mid-profile, ideal).
    boundary_profiles: List[List] = field(default_factory=lambda: [
        # b1  (C1 | C2)  — low quality threshold
        [0.20, 0.20, 0.20, 0.20, 0.20, [-0.060, -0.020]],
        # b2  (C2 | C3)  — below-average quality threshold
        [0.40, 0.40, 0.40, 0.40, 0.40, [-0.010,  0.010]],
        # b3  (C3 | C4)  — above-average quality threshold
        [0.60, 0.60, 0.60, 0.60, 0.60, [ 0.020,  0.060]],
        # b4  (C4 | C5)  — high quality threshold
        [0.80, 0.80, 0.80, 0.80, 0.80, [ 0.050,  0.100]],
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 3. Criteria definition
# ─────────────────────────────────────────────────────────────────────────────

CRITERIA_NAMES = ["RoA", "PtE", "PtB", "PtS", "RoE", "ForecastedReturn"]

# Higher is better for all criteria (after normalisation)
CRITERIA_DIRECTION = {
    "RoA":              "maximize",
    "PtE":              "maximize",   # higher relative earnings power is better
    "PtB":              "maximize",
    "PtS":              "maximize",
    "RoE":              "maximize",
    "ForecastedReturn": "maximize",   # handled as an interval number
}

# Index of the interval-number criterion
INTERVAL_CRITERION_IDX = 5   # ForecastedReturn


# ─────────────────────────────────────────────────────────────────────────────
# 4. Sliding-window / back-testing settings
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    training_window: int = 60   # periods used to compute criteria & train thresholds
    test_periods: int  = 30     # rolling periods for out-of-sample prediction
    # Forecast return: μ ± 3σ over training window
    forecast_sigma_multiplier: float = 3.0


# ─────────────────────────────────────────────────────────────────────────────
# 5. Layer-2 aggregation settings
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AggregationConfig:
    # Market direction score  M_t = Σ ω_{j,t} · g_{j,t}
    # Three weighting schemes compared:
    methods: List[str] = field(default_factory=lambda: [
        "equal",               # ω_{j,t} = 1 / N_t
        "index_weight",        # ω_{j,t} = market-cap weight of stock j in the index
        "credibility_adjusted",# ω_{j,t}* = ω_{j,t} · u_{j,t} / Σ ω_{k,t} · u_{k,t}
    ])

    # Thresholds τ_U, τ_D  (calibrated on training sample by default)
    tau_up:   float = 0.30    # M_t > τ_U  →  predict "Up"
    tau_down: float = -0.30   # M_t < τ_D  →  predict "Down"
    # M_t in [τ_D, τ_U]  →  predict "Neutral"

    # When True, τ_U and τ_D are re-calibrated per rolling window
    calibrate_thresholds: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# 6. Evaluation settings
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalConfig:
    # Statistical direction-accuracy metrics
    stat_metrics: List[str] = field(default_factory=lambda: [
        "directional_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "balanced_accuracy",
        "mcc",
    ])

    # Return-fit metrics
    return_metrics: List[str] = field(default_factory=lambda: [
        "rmse",
        "mae",
    ])

    # Economic / portfolio metrics
    econ_metrics: List[str] = field(default_factory=lambda: [
        "cumulative_return",
        "annualised_return",
        "annualised_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
    ])

    risk_free_rate: float = 0.02   # 2 % p.a.
    periods_per_year: int  = 252   # trading days


# ─────────────────────────────────────────────────────────────────────────────
# 7. Convenience: single top-level config bundle
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameworkConfig:
    interclass: InterclassParams   = field(default_factory=InterclassParams)
    schema:     ClassSchema        = field(default_factory=ClassSchema)
    backtest:   BacktestConfig     = field(default_factory=BacktestConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    evaluation:  EvalConfig        = field(default_factory=EvalConfig)


# Default global instance — import this in other modules
CFG = FrameworkConfig()
