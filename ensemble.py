"""
ensemble.py
-----------
Multi-timeframe ensemble pipeline for improved directional accuracy (MCC).

Combines three INTERCLASS-nB pipelines with different training windows
(tw=20, 40, 60) and applies:
    1. Majority vote across timeframes
    2. Delta-M mean-reversion filter

Architecture
~~~~~~~~~~~~
    ┌─────────────────────────────────────────────────┐
    │  For each test period t:                         │
    │                                                  │
    │  Pipeline(tw=20)  → M_short, dir_short           │
    │  Pipeline(tw=40)  → M_mid,   dir_mid             │
    │  Pipeline(tw=60)  → M_long,  dir_long            │
    │                                                  │
    │  ── Majority vote ───────────────────────────    │
    │  2+ agree on Up    → candidate = Up              │
    │  2+ agree on Down  → candidate = Down            │
    │  no majority       → candidate = Neutral         │
    │                                                  │
    │  ── Delta-M filter (mean-reversion) ─────────    │
    │  candidate=Up   AND delta_M > 0 → Neutral        │
    │  candidate=Down AND delta_M < 0 → Neutral        │
    │  else → keep candidate                           │
    │                                                  │
    │  Final M = weighted average of 3 M scores        │
    └─────────────────────────────────────────────────┘
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Optional
from collections import Counter

from config import CFG, FrameworkConfig, BacktestConfig
from pipeline import TwoLayerPipeline, PeriodResult
from aggregation import (
    calibrate_thresholds, predict_direction,
    DIRECTION_UP, DIRECTION_DOWN, DIRECTION_NEUTRAL,
)
from evaluation import evaluate_all, format_metrics_table


# Timeframe weights (longer = more weight in the M average)
TF_WINDOWS = [20, 40, 60]
TF_WEIGHTS = [0.20, 0.30, 0.50]   # sum to 1


class EnsemblePipeline:
    """
    Multi-timeframe ensemble with delta-M mean-reversion filter.

    Parameters
    ----------
    aggregation_method : weighting scheme for each sub-pipeline.
    use_delta_filter   : if True, apply delta-M mean-reversion filter.
    windows            : list of training window sizes (default [20, 40, 60]).
    tf_weights         : relative weights for M-score averaging.
    """

    def __init__(
        self,
        aggregation_method: str   = "credibility_adjusted",
        use_delta_filter:   bool  = True,
        windows:            List[int] | None = None,
        tf_weights:         List[float] | None = None,
    ):
        self.aggregation_method = aggregation_method
        self.use_delta_filter   = use_delta_filter
        self.windows            = windows or TF_WINDOWS
        self.tf_weights         = tf_weights or TF_WEIGHTS

        assert len(self.windows) == len(self.tf_weights)

        # Create sub-pipelines with different training windows
        self.pipes: List[TwoLayerPipeline] = []
        for tw in self.windows:
            cfg = FrameworkConfig(
                backtest=BacktestConfig(training_window=tw),
            )
            pipe = TwoLayerPipeline(
                config=cfg,
                aggregation_method=aggregation_method,
                use_credibility=True,
                calibrate_tau=False,  # we calibrate per-timeframe below
            )
            self.pipes.append(pipe)

        # Results
        self.period_results: List[PeriodResult] = []
        self.eval_metrics: Dict[str, float] = {}

    # ------------------------------------------------------------------
    def run(self, market) -> List[PeriodResult]:
        """
        Run the multi-timeframe ensemble back-test.
        """
        max_tw = max(self.windows)
        T = market.prices.shape[0] - 1
        calib_n = 20

        print(
            f"[Ensemble] Starting: windows={self.windows}, "
            f"T={T}, test_start={max_tw}, "
            f"method={self.aggregation_method}"
        )

        self.period_results = []

        # Per-timeframe M history for calibration
        M_histories = {tw: [] for tw in self.windows}
        R_history = []

        # Previous-period ensemble M for delta-M filter
        prev_M_ensemble = None

        for t in range(max_tw, T):
            actual_ret = float(market.index_ret[t])
            actual_dir = str(market.index_direction[t])

            # ── Run all sub-pipelines for this period ─────────────
            sub_results = {}
            for i, (tw, pipe) in enumerate(zip(self.windows, self.pipes)):
                try:
                    window = market.get_window(t, training_window=tw)
                    pr = pipe._run_one_period(
                        fundamentals=window["fundamentals"],
                        price_matrix=window["price_matrix"],
                        index_weights=window["index_weight"],
                        t=t,
                        actual_ret=actual_ret,
                        actual_dir=actual_dir,
                    )
                    sub_results[tw] = pr
                    M_histories[tw].append(pr.M)
                except (ValueError, IndexError):
                    pass

            if not sub_results:
                continue

            R_history.append(actual_ret)

            # ── Calibrate thresholds per timeframe after burn-in ──
            n_collected = len(R_history)
            if n_collected == calib_n:
                for tw, pipe in zip(self.windows, self.pipes):
                    if len(M_histories[tw]) >= calib_n:
                        M_arr = np.array(M_histories[tw][-calib_n:])
                        R_arr = np.array(R_history[-calib_n:])
                        tau_d, tau_u = calibrate_thresholds(
                            M_arr, R_arr, optimize=True
                        )
                        pipe.aggregator.tau_down = tau_d
                        pipe.aggregator.tau_up = tau_u

                # Re-predict direction for burn-in periods
                for bpr in self.period_results:
                    # Use the primary (longest window) pipeline thresholds
                    primary = self.pipes[-1]
                    bpr.predicted_dir = predict_direction(
                        bpr.M, primary.aggregator.tau_up, primary.aggregator.tau_down
                    )

            # Re-predict sub-results with calibrated thresholds
            for tw, pipe in zip(self.windows, self.pipes):
                if tw in sub_results:
                    pr = sub_results[tw]
                    pr.predicted_dir = predict_direction(
                        pr.M, pipe.aggregator.tau_up, pipe.aggregator.tau_down
                    )

            # ── Weighted-average M score ──────────────────────────
            M_vals = []
            w_vals = []
            for i, tw in enumerate(self.windows):
                if tw in sub_results:
                    M_vals.append(sub_results[tw].M)
                    w_vals.append(self.tf_weights[i])

            w_arr = np.array(w_vals)
            w_arr = w_arr / (w_arr.sum() + 1e-12)
            M_ensemble = float(np.dot(w_arr, M_vals))

            # ── Majority vote ─────────────────────────────────────
            directions = [
                sub_results[tw].predicted_dir
                for tw in self.windows if tw in sub_results
            ]
            vote_counts = Counter(directions)
            majority_threshold = len(directions) / 2.0

            if vote_counts.get(DIRECTION_UP, 0) > majority_threshold:
                candidate = DIRECTION_UP
            elif vote_counts.get(DIRECTION_DOWN, 0) > majority_threshold:
                candidate = DIRECTION_DOWN
            else:
                candidate = DIRECTION_NEUTRAL

            # ── Delta-M mean-reversion filter ─────────────────────
            final_dir = candidate
            if self.use_delta_filter and prev_M_ensemble is not None:
                delta_M = M_ensemble - prev_M_ensemble
                if candidate == DIRECTION_UP and delta_M > 0:
                    final_dir = DIRECTION_NEUTRAL  # M rising → mean-revert, don't chase
                elif candidate == DIRECTION_DOWN and delta_M < 0:
                    final_dir = DIRECTION_NEUTRAL  # M falling → mean-revert, don't short

            prev_M_ensemble = M_ensemble

            # ── Build ensemble PeriodResult ────────────────────────
            # Use primary pipeline's stock_results for detail
            primary_tw = self.windows[-1]
            primary_pr = sub_results.get(primary_tw, list(sub_results.values())[0])

            ensemble_pr = PeriodResult(
                t=t,
                stock_results=primary_pr.stock_results,
                M=M_ensemble,
                predicted_dir=final_dir,
                actual_ret=actual_ret,
                actual_dir=actual_dir,
                weights_used=primary_pr.weights_used,
            )
            self.period_results.append(ensemble_pr)

        print(
            f"[Ensemble] Completed {len(self.period_results)} test periods."
        )

        self._evaluate()
        return self.period_results

    # ------------------------------------------------------------------
    def _evaluate(self):
        """Compute evaluation metrics."""
        if not self.period_results:
            return

        y_pred = [pr.predicted_dir for pr in self.period_results]
        y_true = [pr.actual_dir    for pr in self.period_results]
        M_arr  = np.array([pr.M          for pr in self.period_results])
        r_arr  = np.array([pr.actual_ret for pr in self.period_results])

        # Use primary pipeline's thresholds for conviction sizing
        primary = self.pipes[-1]

        self.eval_metrics = evaluate_all(
            y_true_directions=y_true,
            y_pred_directions=y_pred,
            M_scores=M_arr,
            actual_returns=r_arr,
            risk_free_rate=CFG.evaluation.risk_free_rate,
            periods_per_year=CFG.evaluation.periods_per_year,
            tau_up=primary.aggregator.tau_up,
            tau_down=primary.aggregator.tau_down,
        )

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Return formatted summary."""
        if not self.eval_metrics:
            return "No results — run the pipeline first."
        lines = [
            f"\n{'='*44}",
            f"  Ensemble Pipeline Results",
            f"  Timeframes: {self.windows}",
            f"  Aggregation: {self.aggregation_method}",
            f"  Delta-M filter: {self.use_delta_filter}",
            f"  Test periods: {len(self.period_results)}",
            f"{'='*44}",
        ]
        lines.append(format_metrics_table(self.eval_metrics))
        return "\n".join(lines)
