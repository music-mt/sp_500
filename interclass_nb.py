"""
interclass_nb.py
----------------
Core implementation of the INTERCLASS-nB multicriteria ordinal classification
method, following:

    Fernández, E., Figueira, J.R., Navarro, J. (2020).
    Interval-based extensions of two outranking methods for multi-criteria
    ordinal classification. Omega, 95, 102065.

Extended here to 5 ordered classes for market-direction signal generation.

Key concepts
~~~~~~~~~~~~
* Interval numbers  r = [r⁻, r⁺]  represent imprecise values.
* Partial concordance  c_i(x, b)  ∈ [0, 1]  measures how well
  alternative x outranks profile b on criterion i.
* Partial discordance (veto)  d_i(x, b)  ∈ [0, 1].
* Global credibility  ρ(x, b)  combines concordance and veto.
* Two sorting procedures (pseudo-conjunctive / pseudo-disjunctive)
  yield two class assignments; their midpoint is returned as the
  final class.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Union

from config import InterclassParams, ClassSchema, INTERVAL_CRITERION_IDX

# Type alias: a criterion value is either a scalar or a 2-element list/tuple
CritVal = Union[float, List[float], np.ndarray]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers for interval-number arithmetic
# ─────────────────────────────────────────────────────────────────────────────

def _midpoint(v: CritVal) -> float:
    """Return the midpoint of a scalar or [lo, hi] interval."""
    if hasattr(v, "__len__"):
        return float(np.mean(v))
    return float(v)


def _lo(v: CritVal) -> float:
    """Return the lower bound (pessimistic value for x, optimistic for y)."""
    if hasattr(v, "__len__"):
        return float(v[0])
    return float(v)


def _hi(v: CritVal) -> float:
    """Return the upper bound."""
    if hasattr(v, "__len__"):
        return float(v[1])
    return float(v)


# ─────────────────────────────────────────────────────────────────────────────
# Partial concordance and discordance (interval-aware)
# ─────────────────────────────────────────────────────────────────────────────

def partial_concordance(
    gx: CritVal,
    gy: CritVal,
    q: float,
    p: float,
    alpha: float = 0.5,
) -> float:
    """
    Compute the partial concordance index  c_i(x, y)  ∈ [0, 1].

    Measures the degree to which "x is at least as good as y" on one criterion.

    Parameters
    ----------
    gx    : performance of alternative x (scalar or interval).
    gy    : performance of boundary/profile y (scalar or interval).
    q     : indifference threshold.
    p     : preference threshold  (p > q).
    alpha : pessimism weight for interval numbers
            (0 = fully optimistic, 1 = fully pessimistic, 0.5 = neutral).

    Returns
    -------
    c ∈ [0, 1]
    """
    # Optimistic scenario: x achieves its upper bound; y its lower bound
    diff_opt  = _lo(gy) - _hi(gx)
    # Pessimistic scenario: x achieves its lower bound; y its upper bound
    diff_pess = _hi(gy) - _lo(gx)

    def _c(diff: float) -> float:
        if diff <= q:
            return 1.0
        elif diff >= p:
            return 0.0
        else:
            return (p - diff) / (p - q + 1e-12)

    c_opt  = _c(diff_opt)
    c_pess = _c(diff_pess)

    return (1.0 - alpha) * c_opt + alpha * c_pess


def partial_discordance(
    gx: CritVal,
    gy: CritVal,
    p: float,
    v: float,
    alpha: float = 0.5,
) -> float:
    """
    Compute the partial discordance (veto) index  d_i(x, y)  ∈ [0, 1].

    Measures the degree to which "y is so much better than x on criterion i
    that x cannot reasonably claim to outrank y."

    Parameters
    ----------
    gx    : performance of x.
    gy    : performance of y (profile).
    p     : preference threshold.
    v     : veto threshold  (v > p).
    alpha : pessimism weight.
    """
    # Pessimistic (worst-case for x): y at upper bound, x at lower bound
    diff_pess = _hi(gy) - _lo(gx)
    # Optimistic (best-case for x): y at lower bound, x at upper bound
    diff_opt  = _lo(gy) - _hi(gx)

    def _d(diff: float) -> float:
        if diff <= p:
            return 0.0
        elif diff >= v:
            return 1.0
        else:
            return (diff - p) / (v - p + 1e-12)

    d_opt  = _d(diff_opt)
    d_pess = _d(diff_pess)

    return (1.0 - alpha) * d_opt + alpha * d_pess


def credibility_index(
    gx:      List[CritVal],
    gy:      List[CritVal],
    weights: List[float],
    q:       float,
    p:       float,
    v:       float,
    alpha:   float = 0.5,
) -> Tuple[float, float]:
    """
    Compute the credibility index  ρ(x, y)  that "x outranks y".

    ρ(x, y) = C(x, y) × ∏_{i: d_i > C} (1 − d_i) / (1 − C)

    Returns
    -------
    (rho, classification_strength)
        rho                    : scalar credibility in [0, 1]
        classification_strength: global concordance C(x, y) ∈ [0, 1]
    """
    n = len(gx)
    # --- global concordance
    C = sum(
        weights[i] * partial_concordance(gx[i], gy[i], q, p, alpha)
        for i in range(n)
    )

    # --- veto product
    product = 1.0
    for i in range(n):
        d_i = partial_discordance(gx[i], gy[i], p, v, alpha)
        if d_i > C + 1e-12:
            product *= (1.0 - d_i) / (1.0 - C + 1e-12)

    rho = C * product
    return float(np.clip(rho, 0.0, 1.0)), float(np.clip(C, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Main classifier
# ─────────────────────────────────────────────────────────────────────────────

class InterclassNB:
    """
    INTERCLASS-nB multicriteria ordinal classifier.

    Usage
    -----
    clf = InterclassNB(params, schema)
    results = clf.classify(X)
    # results is a list of dicts with keys:
    #   class_pconj  : class from pseudo-conjunctive procedure
    #   class_pdisj  : class from pseudo-disjunctive procedure
    #   class_final  : rounded midpoint (recommended)
    #   direction_score : s(c) ∈ {−2, −1, 0, +1, +2}
    #   credibility  : classification strength u_{j,t}
    #   rho_profile  : list of ρ(x, b_k) for each boundary
    """

    def __init__(
        self,
        params: InterclassParams | None = None,
        schema: ClassSchema     | None = None,
    ):
        from config import InterclassParams, ClassSchema
        self.params = params or InterclassParams()
        self.schema = schema or ClassSchema()
        self._validate()

    # ------------------------------------------------------------------
    def _validate(self):
        p = self.params
        s = self.schema
        assert p.p > p.q, "Preference threshold must exceed indifference threshold"
        assert p.v > p.p, "Veto threshold must exceed preference threshold"
        assert len(s.boundary_profiles) == s.n_classes - 1, (
            f"Need exactly {s.n_classes - 1} boundary profiles for {s.n_classes} classes."
        )
        assert abs(sum(p.weights) - 1.0) < 1e-6, "Criterion weights must sum to 1"

    # ------------------------------------------------------------------
    def _rho_pair(
        self,
        gx: List[CritVal],
        gy: List[CritVal],
    ) -> Tuple[float, float]:
        """Shortcut: compute ρ(x, y) and concordance C(x, y)."""
        return credibility_index(
            gx, gy,
            weights=self.params.weights,
            q=self.params.q,
            p=self.params.p,
            v=self.params.v,
            alpha=self.params.alpha_interval,
        )

    # ------------------------------------------------------------------
    def _pseudo_conjunctive(
        self,
        gx: List[CritVal],
        rho_xb: List[float],
    ) -> int:
        """
        Pseudo-conjunctive (optimistic) procedure.

        Compare x upward from b_1 to b_{K-1}.
        Stop at the first profile b_k where x does NOT outrank b_k.
        Assign x to class C_k  (the class just below b_k).
        If x outranks all profiles → assign to highest class C_K.
        """
        lam = self.params.lambda_val
        K = self.schema.n_classes

        assigned = 1  # default: lowest class
        for k, rho in enumerate(rho_xb, start=1):
            # x outranks b_k  ⟺  ρ(x, b_k) ≥ λ
            if rho >= lam:
                assigned = k + 1   # x goes to at least class k+1
        return int(np.clip(assigned, 1, K))

    # ------------------------------------------------------------------
    def _pseudo_disjunctive(
        self,
        gx: List[CritVal],
        rho_bx: List[float],
    ) -> int:
        """
        Pseudo-disjunctive (pessimistic) procedure.

        Compare b_{K-1} downward to b_1.
        Find the FIRST profile b_k (from the top) that does NOT outrank x.
        Assign x to class C_{k+2}  (0-indexed k).
        If ALL profiles outrank x → assign to lowest class C_1.

        This implements the standard INTERCLASS-nB disjunctive rule:
        a low-quality alternative that is dominated by every boundary
        profile must end up in C_1.
        """
        lam = self.params.lambda_val
        K = self.schema.n_classes

        # Default: C_1 — all profiles outrank x (pessimistic worst case)
        assigned = 1
        for k in range(len(rho_bx) - 1, -1, -1):
            # b_{k+1} does NOT outrank x  ⟺  ρ(b_{k+1}, x) < λ
            if rho_bx[k] < lam:
                assigned = k + 2   # 0-indexed k → class C_{k+2}
                break
        return int(np.clip(assigned, 1, K))

    # ------------------------------------------------------------------
    def classify_one(self, gx: List[CritVal]) -> dict:
        """
        Classify a single alternative.

        Parameters
        ----------
        gx : list of 6 criterion values.
              The forecasted-return criterion (index 5) may be an interval
              [lo, hi]; others should be floats in [0, 1].

        Returns
        -------
        dict with keys: class_pconj, class_pdisj, class_final,
                        direction_score, credibility, rho_profile
        """
        profiles = self.schema.boundary_profiles

        rho_xb = []   # ρ(x, b_k)  — credibility x outranks b_k
        rho_bx = []   # ρ(b_k, x)  — credibility b_k outranks x
        concordance_list = []

        for bk in profiles:
            r_xb, c_xb = self._rho_pair(gx, bk)
            r_bx, _    = self._rho_pair(bk, gx)
            rho_xb.append(r_xb)
            rho_bx.append(r_bx)
            concordance_list.append(c_xb)

        # --- two sorting procedures
        c_conj = self._pseudo_conjunctive(gx, rho_xb)
        c_disj = self._pseudo_disjunctive(gx, rho_bx)

        # --- final class: rounded midpoint of the two
        c_final = int(round((c_conj + c_disj) / 2.0))
        c_final = int(np.clip(c_final, 1, self.schema.n_classes))

        # --- direction score
        d_score = self.schema.direction_scores[c_final]

        # --- classification strength  u_{j,t}
        # Use the credibility of x vs the boundary just below its final class
        # (i.e. how decisively x cleared the lower boundary).
        boundary_below = c_final - 1   # 0-indexed boundary below final class
        if boundary_below >= 1:
            u = rho_xb[boundary_below - 1]
        elif boundary_below == 0 and rho_xb:
            u = 1.0 - rho_bx[0]   # how much b_1 fails to dominate x
        else:
            u = 1.0

        u = float(np.clip(u, 0.0, 1.0))

        return {
            "class_pconj":     c_conj,
            "class_pdisj":     c_disj,
            "class_final":     c_final,
            "direction_score": d_score,
            "credibility":     u,
            "rho_profile":     rho_xb,
            "concordance":     concordance_list,
        }

    # ------------------------------------------------------------------
    def classify(self, X: List[List[CritVal]]) -> List[dict]:
        """
        Classify a list of alternatives.

        Parameters
        ----------
        X : shape (N, 6)  — N stocks × 6 criteria.

        Returns
        -------
        List of result dicts (one per stock).
        """
        return [self.classify_one(gx) for gx in X]

    # ------------------------------------------------------------------
    def classify_batch(
        self,
        X: np.ndarray,
        forecasted_returns: np.ndarray | None = None,
    ) -> List[dict]:
        """
        Classify a NumPy array of scalar criteria plus optional
        forecasted-return intervals.

        Parameters
        ----------
        X                  : (N, 5) array — scalar criteria [RoA,PtE,PtB,PtS,RoE]
                             already normalised to [0, 1].
        forecasted_returns : (N, 2) array — [μ−3σ, μ+3σ] intervals per stock.
                             If None, the 6th column of X is used as a scalar.
        """
        n = X.shape[0]
        rows = []
        for j in range(n):
            if forecasted_returns is not None:
                gx = list(X[j, :5]) + [list(forecasted_returns[j])]
            else:
                gx = list(X[j, :])
            rows.append(gx)
        return self.classify(rows)
