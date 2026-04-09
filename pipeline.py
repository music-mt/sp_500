"""
pipeline.py
-----------
Main orchestration of the two-layer INTERCLASS-nB prediction framework.

Architecture
~~~~~~~~~~~~
    ┌─────────────────────────────────────────────────────────────┐
    │  INPUT: S&P 500 constituent data                            │
    │  (fundamentals, prices, market-cap weights)                 │
    └───────────────────┬─────────────────────────────────────────┘
                        │
              Data cleaning & sliding-window sampling
                        │
             ┌──────────▼───────────┐
             │   LAYER 1            │
             │   CriteriaBuilder    │  RoA, PtE, PtB, PtS, RoE  →  [0,1]
             │   + ForecastReturn   │  μ ± 3σ  →  interval number
             │                      │
             │   INTERCLASS-nB      │  → class ∈ {C1…C5}
             │                      │    direction score s ∈ {−2…+2}
             │                      │    credibility  u ∈ [0,1]
             └──────────┬───────────┘
                        │
             ┌──────────▼───────────┐
             │   LAYER 2            │
             │   MarketAggregator   │  M_t = Σ ω_{j,t} · g_{j,t}
             │                      │  ŷ_{t+1} = Up / Neutral / Down
             └──────────┬───────────┘
                        │
             ┌──────────▼───────────┐
             │   EVALUATION         │
             │   Tiers 1, 2, 3      │
             └──────────────────────┘
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Optional, Tuple

from config import CFG, FrameworkConfig
from interclass_nb import InterclassNB
from criteria import CriteriaBuilder
from aggregation import (
    MarketAggregator,
    DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL,
    calibrate_thresholds, predict_direction, encode_directions,
)
from evaluation import evaluate_all, format_metrics_table


# ─────────────────────────────────────────────────────────────────────────────
# 1. Single-period inference
# ─────────────────────────────────────────────────────────────────────────────

class PeriodResult:
    """
    Holds all intermediate and final outputs for one rolling window.

    Attributes
    ----------
    t              : period index.
    stock_results  : list of per-stock dicts from InterclassNB.classify().
    M              : market direction score.
    predicted_dir  : 'Up' / 'Neutral' / 'Down'.
    actual_ret     : actual next-period index log-return.
    actual_dir     : ground-truth direction label.
    weights_used   : (N,) aggregation weights.
    """

    __slots__ = [
        "t", "stock_results", "M",
        "predicted_dir", "actual_ret", "actual_dir",
        "weights_used",
    ]

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Full rolling-window pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TwoLayerPipeline:
    """
    End-to-end two-layer rolling-window back-test.

    Parameters
    ----------
    config          : FrameworkConfig (uses CFG by default).
    aggregation_method : one of 'equal', 'index_weight', 'credibility_adjusted'.
    use_credibility : if True, g_{j,t} = s · u;  if False, g_{j,t} = s.
    calibrate_tau   : if True, re-calibrate thresholds on each training window.

    Example
    -------
    from data_utils import SyntheticMarket, SyntheticMarketConfig
    market = SyntheticMarket(SyntheticMarketConfig(n_stocks=50, n_periods=120))
    pipe = TwoLayerPipeline()
    results = pipe.run(market)
    print(pipe.summary())
    """

    def __init__(
        self,
        config:              FrameworkConfig | None = None,
        aggregation_method:  str   = "index_weight",
        use_credibility:     bool  = True,
        calibrate_tau:       bool  = True,
    ):
        self.config             = config or CFG
        self.aggregation_method = aggregation_method
        self.use_credibility    = use_credibility
        self.calibrate_tau      = calibrate_tau

        # Instantiate core components
        self.classifier = InterclassNB(
            params = self.config.interclass,
            schema = self.config.schema,
        )
        self.criteria_builder = CriteriaBuilder(
            training_window = self.config.backtest.training_window,
            sigma_mult      = self.config.backtest.forecast_sigma_multiplier,
        )
        self.aggregator = MarketAggregator(
            method                    = aggregation_method,
            tau_up                    = self.config.aggregation.tau_up,
            tau_down                  = self.config.aggregation.tau_down,
            use_credibility_in_signal = use_credibility,
        )

        # Results storage
        self.period_results: List[PeriodResult] = []
        self.eval_metrics:   Dict[str, float]   = {}

    # ------------------------------------------------------------------
    def _run_one_period(
        self,
        fundamentals:   Dict[str, np.ndarray],
        price_matrix:   np.ndarray,
        index_weights:  np.ndarray,
        t:              int,
        actual_ret:     float,
        actual_dir:     str,
    ) -> PeriodResult:
        """Execute both layers for a single rolling window."""

        # ── Layer 1: criteria construction ──────────────────────────
        scalar_mat, interval_mat = self.criteria_builder.fit_transform(
            fundamentals, price_matrix
        )

        # ── Adaptive boundary profiles from current data ───────────
        adaptive_bp = self.criteria_builder.adaptive_boundaries(
            scalar_mat, interval_mat, self.config.schema.n_classes
        )
        self.classifier.schema.boundary_profiles = adaptive_bp

        X_list = self.criteria_builder.to_criterion_list(scalar_mat, interval_mat)

        # ── Layer 1: INTERCLASS-nB classification ───────────────────
        stock_results = self.classifier.classify(X_list)

        direction_scores = np.array(
            [r["direction_score"] for r in stock_results], dtype=float
        )
        credibilities = np.array(
            [r["credibility"]     for r in stock_results], dtype=float
        )
        # NaN safety: replace NaN credibilities with 0 (no signal contribution)
        credibilities = np.nan_to_num(credibilities, nan=0.0)
        direction_scores = np.nan_to_num(direction_scores, nan=0.0)

        # ── Layer 2: weighted aggregation ───────────────────────────
        agg_result = self.aggregator.aggregate(
            direction_scores = direction_scores,
            credibilities    = credibilities,
            index_weights    = index_weights,
        )

        return PeriodResult(
            t             = t,
            stock_results = stock_results,
            M             = agg_result["M"],
            predicted_dir = agg_result["direction"],
            actual_ret    = actual_ret,
            actual_dir    = actual_dir,
            weights_used  = agg_result["weights"],
        )

    # ------------------------------------------------------------------
    def run(self, market) -> List[PeriodResult]:
        """
        Run the full rolling back-test against a SyntheticMarket (or any
        object that provides .get_window(), .index_ret, .index_direction).

        The first training_window periods are consumed for warm-up;
        predictions start at t = training_window.

        Parameters
        ----------
        market : SyntheticMarket instance or duck-typed equivalent.
        """
        tw  = self.config.backtest.training_window
        T   = market.prices.shape[0] - 1   # total periods
        t_test_start = tw

        print(
            f"[Pipeline] Starting rolling back-test: "
            f"T={T}, training_window={tw}, "
            f"test_periods={T - tw}, "
            f"method={self.aggregation_method}"
        )

        self.period_results = []

        # ── Calibration burn-in period ────────────────────────────────
        # Use first `calib_n` test windows to collect M scores, then
        # calibrate thresholds from their quantile distribution.
        calib_n = min(20, max(5, (T - tw) // 5)) if self.calibrate_tau else 0

        # ── Rolling prediction loop ───────────────────────────────────
        M_calib = []
        for t in range(tw, T):
            try:
                window = market.get_window(t, training_window=tw)
            except ValueError:
                break

            actual_ret = float(market.index_ret[t])
            actual_dir = str(market.index_direction[t])

            pr = self._run_one_period(
                fundamentals  = window["fundamentals"],
                price_matrix  = window["price_matrix"],
                index_weights = window["index_weight"],
                t             = t,
                actual_ret    = actual_ret,
                actual_dir    = actual_dir,
            )

            # ── Calibrate thresholds after burn-in ────────────────────
            if self.calibrate_tau and len(M_calib) < calib_n:
                M_calib.append(pr.M)
                if len(M_calib) == calib_n:
                    M_arr = np.array(M_calib)
                    tau_d, tau_u = calibrate_thresholds(
                        M_arr, market.index_ret[tw:tw + calib_n]
                    )
                    self.aggregator.tau_down = tau_d
                    self.aggregator.tau_up   = tau_u
                    print(
                        f"[Pipeline] Calibrated thresholds after {calib_n} "
                        f"burn-in periods: τ_D={tau_d:.4f}, τ_U={tau_u:.4f}"
                    )
                    # Re-predict direction for all burn-in periods
                    for bpr in self.period_results:
                        bpr.predicted_dir = predict_direction(
                            bpr.M, tau_d, tau_u
                        )
                    pr.predicted_dir = predict_direction(
                        pr.M, tau_d, tau_u
                    )

            self.period_results.append(pr)

        print(
            f"[Pipeline] Completed {len(self.period_results)} test periods."
        )

        # ── Evaluation ───────────────────────────────────────────────
        self._evaluate()
        return self.period_results

    # ------------------------------------------------------------------
    def _evaluate(self):
        """Compute all evaluation metrics from period_results."""
        if not self.period_results:
            return

        y_pred = [pr.predicted_dir for pr in self.period_results]
        y_true = [pr.actual_dir    for pr in self.period_results]
        M_arr  = np.array([pr.M            for pr in self.period_results])
        r_arr  = np.array([pr.actual_ret   for pr in self.period_results])

        self.eval_metrics = evaluate_all(
            y_true_directions = y_true,
            y_pred_directions = y_pred,
            M_scores          = M_arr,
            actual_returns    = r_arr,
            risk_free_rate    = self.config.evaluation.risk_free_rate,
            periods_per_year  = self.config.evaluation.periods_per_year,
            tau_up            = self.aggregator.tau_up,
            tau_down          = self.aggregator.tau_down,
        )

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Return a formatted evaluation summary."""
        if not self.eval_metrics:
            return "No results — run the pipeline first."
        lines = [
            f"\n{'='*44}",
            f"  Two-Layer INTERCLASS-nB Pipeline Results",
            f"  Aggregation: {self.aggregation_method}",
            f"  Use credibility in signal: {self.use_credibility}",
            f"  Test periods: {len(self.period_results)}",
            f"{'='*44}",
        ]
        lines.append(format_metrics_table(self.eval_metrics))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def get_period_df(self):
        """Return period-level results as a pandas DataFrame (if available)."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for get_period_df().")

        rows = []
        for pr in self.period_results:
            rows.append({
                "t":            pr.t,
                "M":            pr.M,
                "predicted":    pr.predicted_dir,
                "actual_dir":   pr.actual_dir,
                "actual_ret":   pr.actual_ret,
                "correct":      pr.predicted_dir == pr.actual_dir,
            })
        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Multi-method comparison runner
# ─────────────────────────────────────────────────────────────────────────────

def compare_methods(
    market,
    methods: List[str] | None = None,
    config:  FrameworkConfig | None = None,
) -> Dict[str, Dict[str, float]]:
    """
    Run all aggregation methods and return a comparative metrics dict.

    Parameters
    ----------
    market  : SyntheticMarket or real-data equivalent.
    methods : list of method names to compare (default: all three).
    config  : optional custom FrameworkConfig.

    Returns
    -------
    dict mapping method_name → evaluation metrics dict.
    """
    if methods is None:
        methods = ["equal", "index_weight", "credibility_adjusted"]

    results = {}
    for method in methods:
        print(f"\n{'─'*50}")
        print(f"  Running: {method}")
        pipe = TwoLayerPipeline(
            config             = config,
            aggregation_method = method,
            use_credibility    = True,
            calibrate_tau      = True,
        )
        pipe.run(market)
        results[method] = pipe.eval_metrics
        print(pipe.summary())

    return results
