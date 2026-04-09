"""
criteria.py
-----------
Construct the six evaluation criteria used in Layer 1 of the two-layer
INTERCLASS-nB framework, exactly following the original paper's design:

    Criteria 1–5 (scalar, normalised to [0,1]):
        RoA, PtE, PtB, PtS, RoE

    Criterion 6 (interval number):
        ForecastedReturn = [μ̄ − 3σ,  μ̄ + 3σ]
        where μ̄ and σ are computed over the most recent 60 training periods.

Normalisation is min-max across all stocks in each training window,
consistent with the coherent-family-of-criteria requirement
(non-redundancy, completeness, consistency).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# 1. Normalisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def minmax_normalise(
    values: np.ndarray,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    clip: bool = True,
) -> np.ndarray:
    """
    Min-max normalise a 1-D array to [0, 1].

    Parameters
    ----------
    values : 1-D NumPy array of raw criterion scores.
    lo, hi : optional pre-specified min/max (use training-window stats for
             out-of-sample normalisation to avoid look-ahead bias).
    clip   : clip out-of-range values to [0, 1].
    """
    lo = float(np.nanmin(values)) if lo is None else lo
    hi = float(np.nanmax(values)) if hi is None else hi
    span = hi - lo
    if span < 1e-12:
        return np.zeros_like(values, dtype=float)
    normed = (values.astype(float) - lo) / span
    return np.clip(normed, 0.0, 1.0) if clip else normed


# ─────────────────────────────────────────────────────────────────────────────
# 2. Forecasted-return interval  (criterion 6)
# ─────────────────────────────────────────────────────────────────────────────

def compute_forecast_return_intervals(
    price_matrix: np.ndarray,
    training_window: int = 60,
    sigma_mult: float = 3.0,
) -> np.ndarray:
    """
    Compute interval-number forecasted returns for each stock.

    Parameters
    ----------
    price_matrix   : (T, N)  — T periods × N stocks, closing prices.
    training_window: number of most-recent periods used for μ̄ and σ.
    sigma_mult     : multiplier for standard deviation  (paper uses 3).

    Returns
    -------
    intervals : (N, 2)  — each row is  [μ̄ − k·σ,  μ̄ + k·σ].
    """
    if price_matrix.shape[0] < training_window + 1:
        raise ValueError(
            f"Need at least {training_window + 1} price observations; "
            f"got {price_matrix.shape[0]}."
        )

    # Log returns over the training window
    prices = price_matrix[-training_window - 1:]
    log_rets = np.diff(np.log(prices + 1e-12), axis=0)  # (training_window, N)

    mu    = np.nanmean(log_rets, axis=0)   # (N,)
    sigma = np.nanstd(log_rets,  axis=0, ddof=1)   # (N,)

    lo = mu - sigma_mult * sigma
    hi = mu + sigma_mult * sigma

    return np.stack([lo, hi], axis=1)   # (N, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Build the full 6-criterion performance matrix for one period
# ─────────────────────────────────────────────────────────────────────────────

class CriteriaBuilder:
    """
    Assemble the 6-criterion evaluation matrix for a snapshot of N stocks.

    Input financial data (raw, not normalised) is normalised against
    the training-window min/max to prevent look-ahead bias.

    Parameters
    ----------
    training_window  : number of periods used for price-based statistics.
    sigma_mult       : σ multiplier for forecasted-return interval.
    """

    def __init__(
        self,
        training_window: int  = 60,
        sigma_mult:      float = 3.0,
    ):
        self.training_window = training_window
        self.sigma_mult      = sigma_mult

        # Stored min/max from fitting on training data
        self._fitted = False
        self._lo: dict = {}
        self._hi: dict = {}

    # ------------------------------------------------------------------
    def fit(self, fundamentals: dict[str, np.ndarray]) -> "CriteriaBuilder":
        """
        Fit normalisation parameters from training-window fundamentals.

        Parameters
        ----------
        fundamentals : dict with keys  'RoA', 'PtE', 'PtB', 'PtS', 'RoE',
                       each a 1-D array of N stocks' values.
        """
        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            arr = np.asarray(fundamentals[key], dtype=float)
            self._lo[key] = float(np.nanmin(arr))
            self._hi[key] = float(np.nanmax(arr))
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def transform(
        self,
        fundamentals: dict[str, np.ndarray],
        price_matrix: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build the normalised criteria matrix for the current evaluation period.

        Parameters
        ----------
        fundamentals : dict of 1-D arrays (N,) for each of the 5 scalar criteria.
                       Values are from the most recent quarterly report.
        price_matrix : (T, N) closing-price matrix, where T ≥ training_window + 1.

        Returns
        -------
        scalar_matrix : (N, 5)  — normalised RoA, PtE, PtB, PtS, RoE ∈ [0,1].
        interval_matrix : (N, 2) — [lo, hi] forecasted-return intervals.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit() before .transform().")

        N = len(fundamentals["RoA"])
        scalar_parts = []

        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            arr = np.asarray(fundamentals[key], dtype=float)
            normed = minmax_normalise(
                arr,
                lo=self._lo.get(key),
                hi=self._hi.get(key),
            )
            scalar_parts.append(normed)

        scalar_matrix = np.column_stack(scalar_parts)   # (N, 5)

        interval_matrix = compute_forecast_return_intervals(
            price_matrix,
            training_window=self.training_window,
            sigma_mult=self.sigma_mult,
        )   # (N, 2)

        assert scalar_matrix.shape == (N, 5)
        assert interval_matrix.shape == (N, 2)

        return scalar_matrix, interval_matrix

    # ------------------------------------------------------------------
    def fit_transform(
        self,
        fundamentals: dict[str, np.ndarray],
        price_matrix: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit and transform in one step (for in-sample / training use)."""
        return self.fit(fundamentals).transform(fundamentals, price_matrix)

    # ------------------------------------------------------------------
    @staticmethod
    def adaptive_boundaries(
        scalar_matrix:   np.ndarray,
        interval_matrix: np.ndarray,
        n_classes:       int = 5,
    ) -> list:
        """
        Compute data-adaptive boundary profiles from actual criterion
        distributions, replacing the hardcoded 0.20/0.40/0.60/0.80 thresholds.

        For 5 classes, uses the 20th/40th/60th/80th percentile of each
        criterion as boundary values. Interval boundaries use corresponding
        quantiles of lo and hi separately.

        Parameters
        ----------
        scalar_matrix   : (N, 5) normalised scalar criteria.
        interval_matrix : (N, 2) forecast return intervals.
        n_classes       : number of classes (default 5).

        Returns
        -------
        list of boundary profiles  [[c1,c2,c3,c4,c5,[lo,hi]], ...].
        """
        n_bounds = n_classes - 1
        # Quantile positions: e.g. for 5 classes → [0.20, 0.40, 0.60, 0.80]
        quantiles = [(k + 1) / n_classes for k in range(n_bounds)]

        profiles = []
        for q in quantiles:
            scalars = [
                float(np.nanquantile(scalar_matrix[:, i], q))
                for i in range(scalar_matrix.shape[1])
            ]
            int_lo = float(np.nanquantile(interval_matrix[:, 0], q))
            int_hi = float(np.nanquantile(interval_matrix[:, 1], q))
            profiles.append(scalars + [[int_lo, int_hi]])

        return profiles

    # ------------------------------------------------------------------
    @staticmethod
    def to_criterion_list(
        scalar_matrix:   np.ndarray,
        interval_matrix: np.ndarray,
    ) -> list:
        """
        Convert (N,5) + (N,2) arrays into a list of N criterion vectors,
        each of the form  [RoA, PtE, PtB, PtS, RoE, [lo, hi]].
        This is the input format expected by InterclassNB.classify().
        """
        N = scalar_matrix.shape[0]
        result = []
        for j in range(N):
            row = list(scalar_matrix[j]) + [list(interval_matrix[j])]
            result.append(row)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. Quick validation helper
# ─────────────────────────────────────────────────────────────────────────────

def validate_criteria_matrix(
    scalar_matrix:   np.ndarray,
    interval_matrix: np.ndarray,
) -> None:
    """Assert that criterion matrices have valid shapes and value ranges."""
    N = scalar_matrix.shape[0]
    assert scalar_matrix.shape == (N, 5), \
        f"scalar_matrix shape {scalar_matrix.shape} ≠ ({N}, 5)"
    assert interval_matrix.shape == (N, 2), \
        f"interval_matrix shape {interval_matrix.shape} ≠ ({N}, 2)"
    assert np.all(scalar_matrix >= -1e-6) and np.all(scalar_matrix <= 1 + 1e-6), \
        "Scalar criteria should be in [0, 1] after normalisation."
    assert np.all(interval_matrix[:, 0] <= interval_matrix[:, 1]), \
        "Interval lower bounds must be ≤ upper bounds."
