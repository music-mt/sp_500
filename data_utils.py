"""
data_utils.py
-------------
Synthetic data generation and loading utilities for the two-layer
INTERCLASS-nB framework.

When real S&P 500 data (from capitaliq.com or similar) is not available,
the synthetic generator produces data consistent with the original paper's
design:

    * N stocks over T periods
    * 5 fundamental indicators per stock per period (RoA, PtE, PtB, PtS, RoE)
    * Daily closing prices for forecasted-return interval construction
    * Index-level returns for back-test evaluation
    * Market-cap weights (log-normal distribution)

The synthetic market is latent-factor driven:
    r_{j,t} ~ β_j · F_t + ε_{j,t}
where F_t is the common market factor (simulates the index return).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic market generator
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SyntheticMarketConfig:
    n_stocks:           int   = 100      # number of S&P 500 constituents
    n_periods:          int   = 120      # total periods (60 train + 30+ test)
    market_vol:         float = 0.01     # daily volatility of the index factor
    idiosyncratic_vol:  float = 0.015    # stock-specific daily volatility
    beta_mean:          float = 1.0      # average beta to the market
    beta_std:           float = 0.3      # dispersion of betas
    random_seed:        int   = 42


class SyntheticMarket:
    """
    Generate a synthetic S&P 500-like dataset for back-testing.

    Attributes
    ----------
    prices    : (T+1, N)  — closing prices.
    returns   : (T,   N)  — log returns.
    index_ret : (T,)      — market-factor log returns.
    fundamentals : dict   — RoA, PtE, PtB, PtS, RoE each (T, N).
    weights   : (N,)      — market-cap weights summing to 1.
    """

    def __init__(self, cfg: SyntheticMarketConfig | None = None):
        self.cfg = cfg or SyntheticMarketConfig()
        self._rng = np.random.default_rng(self.cfg.random_seed)
        self._generate()

    # ------------------------------------------------------------------
    def _generate(self):
        cfg  = self.cfg
        rng  = self._rng
        N, T = cfg.n_stocks, cfg.n_periods

        # --- Market factor (common to all stocks)
        self.index_ret = rng.normal(0.0003, cfg.market_vol, size=T)   # slight upward drift

        # --- Stock betas
        betas = np.clip(
            rng.normal(cfg.beta_mean, cfg.beta_std, size=N),
            0.3, 2.5,
        )

        # --- Stock-level log returns
        eps = rng.normal(0.0, cfg.idiosyncratic_vol, size=(T, N))
        self.returns = (
            betas[np.newaxis, :] * self.index_ret[:, np.newaxis] + eps
        )   # (T, N)

        # --- Price paths  (start at 100)
        self.prices = np.zeros((T + 1, N))
        self.prices[0] = 100.0
        for t in range(T):
            self.prices[t + 1] = self.prices[t] * np.exp(self.returns[t])

        # --- Fundamental indicators  (slowly varying, positively correlated
        #     with the stock's average excess return over the period)
        quality_scores = np.clip(
            rng.beta(2.0, 2.0, size=N), 0.01, 0.99
        )   # proxy for underlying stock quality

        self.fundamentals = {}
        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            # Base quality + small time variation + noise
            time_variation = rng.normal(0.0, 0.05, size=(T, N))
            base = quality_scores[np.newaxis, :] * np.ones((T, N))
            raw  = np.clip(base + time_variation, 0.01, 0.99)
            self.fundamentals[key] = raw   # (T, N), already roughly in [0,1]

        # --- Market-cap weights  (log-normal, fat-tailed)
        cap  = rng.lognormal(mean=0.0, sigma=1.0, size=N)
        self.weights = cap / cap.sum()

        # --- Ground-truth direction labels for each period
        # (based on the sign of the index return the following period)
        self.index_direction = np.where(
            self.index_ret >  0.001, "Up",
            np.where(self.index_ret < -0.001, "Down", "Neutral")
        )

    # ------------------------------------------------------------------
    def get_window(
        self,
        t_start:         int,
        training_window: int = 60,
    ) -> dict:
        """
        Extract a training window ending at t_start.

        Returns a dict with:
            price_matrix    : (training_window+1, N) — for return interval calc.
            fundamentals    : dict of (N,) arrays — snapshot at t_start.
            train_prices    : (training_window, N) — training-period prices.
            index_ret_train : (training_window,) — index returns for calibration.
        """
        t_end    = t_start
        t_begin  = t_start - training_window

        if t_begin < 0:
            raise ValueError(
                f"Not enough history: t_start={t_start}, "
                f"training_window={training_window}."
            )

        price_matrix = self.prices[t_begin : t_end + 1]  # (training_window+1, N)

        fundamentals_snap = {
            k: self.fundamentals[k][t_start]   # (N,) at this moment
            for k in self.fundamentals
        }

        return {
            "price_matrix":     price_matrix,
            "fundamentals":     fundamentals_snap,
            "index_ret_train":  self.index_ret[t_begin:t_end],
            "index_weight":     self.weights,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. RealMarket — adapter from DataManager cache to pipeline interface
# ─────────────────────────────────────────────────────────────────────────────

class RealMarket:
    """
    Wraps DataManager cached data into the duck-typed interface that
    TwoLayerPipeline.run() expects (same as SyntheticMarket).

    Attributes
    ----------
    prices          : (T+1, N) ndarray — closing prices for N common stocks.
    returns         : (T,   N) ndarray — log returns.
    index_ret       : (T,)     ndarray — market-cap-weighted index log returns.
    index_direction : (T,)     ndarray — 'Up' / 'Neutral' / 'Down'.
    weights         : (N,)     ndarray — market-cap weights summing to 1.
    tickers         : list[str]        — ordered ticker symbols.
    dates           : list             — ordered trading dates.
    fundamentals    : dict             — RoA/PtE/PtB/PtS/RoE each (N,).

    Parameters
    ----------
    cache_dir       : path to the DataManager cache directory.
    direction_threshold : absolute return threshold separating Neutral from
                          Up/Down (default 0.001, same as SyntheticMarket).
    """

    def __init__(self, cache_dir: str, direction_threshold: float = 0.001):
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from data_manager import DataManager

        dm = DataManager(cache_dir)
        price_df = dm.load_prices()
        fund_df  = dm.load_fundamentals()

        # ── Common tickers (have both price and fundamental data) ──
        common = sorted(set(price_df.columns) & set(fund_df.index))
        if len(common) == 0:
            raise ValueError("No common tickers between price and fundamental data.")

        self.dates = list(price_df.index)

        # ── Price matrix — forward/back-fill, then drop stocks still NaN ──
        import pandas as pd
        price_sub = price_df[common].ffill().bfill()

        # Drop stocks where >10% of prices are still NaN after fill
        nan_ratio = price_sub.isna().mean()
        valid_mask = nan_ratio <= 0.10
        valid_tickers = [t for t, ok in zip(common, valid_mask) if ok]
        dropped = len(common) - len(valid_tickers)
        if dropped > 0:
            print(f"  [RealMarket] Dropped {dropped} stocks with >10% NaN prices.")

        self.tickers = valid_tickers
        price_mat = price_sub[valid_tickers].values.astype(float)
        # Any remaining NaN after ffill/bfill → fill with column mean
        col_means = np.nanmean(price_mat, axis=0)
        for j in range(price_mat.shape[1]):
            mask = np.isnan(price_mat[:, j])
            if mask.any():
                price_mat[mask, j] = col_means[j]

        self.prices = price_mat          # (T_total, N) where T_total = T+1
        T = price_mat.shape[0] - 1

        # ── Log returns (T, N) ──
        self.returns = np.log(price_mat[1:] / price_mat[:-1])  # (T, N)
        self.returns = np.nan_to_num(self.returns, 0.0)

        # ── Market-cap weights ──
        caps = fund_df.loc[valid_tickers, "market_cap"].values.astype(float)
        caps = np.where(np.isnan(caps), 0.0, caps)
        total = caps.sum()
        self.weights = caps / (total + 1e-12)  # (N,)

        # ── Index-level log returns (market-cap weighted) ──
        self.index_ret = (self.returns * self.weights[np.newaxis, :]).sum(axis=1)  # (T,)

        # ── Direction labels ──
        thr = direction_threshold
        self.index_direction = np.where(
            self.index_ret > thr, "Up",
            np.where(self.index_ret < -thr, "Down", "Neutral"),
        )

        # ── Fundamentals snapshot (static, latest available) ──
        self.fundamentals_snap = {}
        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            arr = fund_df.loc[valid_tickers, key].values.astype(float)
            self.fundamentals_snap[key] = np.nan_to_num(arr, nan=0.5)

    # ------------------------------------------------------------------
    @staticmethod
    def _compute_rolling_fundamentals(price_matrix: np.ndarray) -> dict:
        """
        Compute time-varying fundamental proxies from a price window.

        Parameters
        ----------
        price_matrix : (T+1, N) closing prices over the training window.

        Returns
        -------
        dict with keys RoA, PtE, PtB, PtS, RoE — each (N,) raw values.
        These will be min-max normalised to [0,1] by CriteriaBuilder.
        """
        T_plus_1, N = price_matrix.shape
        log_rets = np.diff(np.log(price_matrix + 1e-12), axis=0)  # (T, N)
        T = log_rets.shape[0]

        # Lookback for short-term stats (capped at available data)
        lb = min(20, T)

        recent_rets = log_rets[-lb:]  # (lb, N)

        # RoA proxy: rolling mean return (profitability)
        roa = np.nanmean(recent_rets, axis=0)  # (N,)

        # PtE proxy: current price / cumulative return over full window
        # Higher = more "expensive" relative to earnings growth
        cum_ret = np.nansum(log_rets, axis=0)  # (N,)
        cum_ret_safe = np.where(np.abs(cum_ret) < 1e-8, 1e-8, cum_ret)
        pte = price_matrix[-1] / (price_matrix[0] * np.abs(cum_ret_safe) + 1e-8)

        # PtB proxy: current price / mean price (price-to-"book")
        mean_price = np.nanmean(price_matrix, axis=0)  # (N,)
        ptb = price_matrix[-1] / (mean_price + 1e-8)

        # PtS proxy: recent momentum — cumulative return over last lb days
        pts = np.nansum(recent_rets, axis=0)  # (N,)

        # RoE proxy: risk-adjusted return (Sharpe-like ratio)
        recent_std = np.nanstd(recent_rets, axis=0, ddof=1)  # (N,)
        recent_std = np.where(recent_std < 1e-8, 1e-8, recent_std)
        roe = np.nanmean(recent_rets, axis=0) / recent_std  # (N,)

        return {
            "RoA": np.nan_to_num(roa, nan=0.0),
            "PtE": np.nan_to_num(pte, nan=1.0),
            "PtB": np.nan_to_num(ptb, nan=1.0),
            "PtS": np.nan_to_num(pts, nan=0.0),
            "RoE": np.nan_to_num(roe, nan=0.0),
        }

    # ------------------------------------------------------------------
    def get_window(
        self,
        t_start:         int,
        training_window: int = 60,
    ) -> dict:
        """
        Extract a training window ending at t_start.

        Returns dict with:
            price_matrix   : (training_window+1, N)
            fundamentals   : dict of (N,) arrays — rolling proxies from prices
            index_ret_train: (training_window,)
            index_weight   : (N,)
        """
        t_end   = t_start
        t_begin = t_start - training_window

        if t_begin < 0:
            raise ValueError(
                f"Not enough history: t_start={t_start}, "
                f"training_window={training_window}."
            )

        price_matrix = self.prices[t_begin : t_end + 1]  # (tw+1, N)

        # Time-varying fundamentals derived from this window's prices
        fundamentals = self._compute_rolling_fundamentals(price_matrix)

        return {
            "price_matrix":    price_matrix,
            "fundamentals":    fundamentals,
            "index_ret_train": self.index_ret[t_begin:t_end],
            "index_weight":    self.weights,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Real-data loading helpers (stubs for capitaliq / yfinance format)
# ─────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Thin wrapper to load real S&P 500 data from CSV or parquet files
    into the format expected by the CriteriaBuilder.

    Expected CSV columns (one row per stock per date):
        ticker, date, close, RoA, PtE, PtB, PtS, RoE, market_cap

    Example
    -------
    loader = DataLoader("sp500_data.csv")
    fundamentals, prices, weights = loader.get_snapshot("2021-07-14")
    """

    def __init__(self, filepath: str):
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for DataLoader.")
        self.filepath = filepath
        self.df = pd.read_csv(filepath, parse_dates=["date"])
        self.df.sort_values(["ticker", "date"], inplace=True)

    # ------------------------------------------------------------------
    def get_snapshot(
        self,
        eval_date:       str,
        training_days:   int = 60,
    ) -> Tuple[Dict, np.ndarray, np.ndarray]:
        """
        Return data for one evaluation snapshot.

        Parameters
        ----------
        eval_date      : ISO date string of the evaluation period.
        training_days  : number of preceding trading days for price history.

        Returns
        -------
        fundamentals   : dict of (N,) arrays for the 5 scalar criteria.
        price_matrix   : (training_days+1, N) closing-price array.
        index_weights  : (N,) market-cap weights.
        """
        import pandas as pd

        eval_dt = pd.Timestamp(eval_date)
        dates   = sorted(self.df["date"].unique())

        # Find position of eval_date
        if eval_dt not in dates:
            raise ValueError(f"Date {eval_date} not in dataset.")
        pos = dates.index(eval_dt)

        if pos < training_days:
            raise ValueError(
                f"Not enough history before {eval_date} "
                f"(need {training_days} days)."
            )

        window_dates = dates[pos - training_days : pos + 1]
        tickers      = sorted(self.df["ticker"].unique())
        N            = len(tickers)

        # Price matrix (training_days+1, N)
        price_matrix = np.full((len(window_dates), N), np.nan)
        for j, tick in enumerate(tickers):
            sub = self.df[self.df["ticker"] == tick].set_index("date")
            for i, d in enumerate(window_dates):
                if d in sub.index:
                    price_matrix[i, j] = sub.loc[d, "close"]

        # Fundamentals snapshot at eval_date
        snap = self.df[self.df["date"] == eval_dt].set_index("ticker")
        fundamentals = {}
        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            fundamentals[key] = np.array([
                snap.loc[t, key] if t in snap.index else np.nan
                for t in tickers
            ], dtype=float)

        # Index weights
        total_cap   = snap["market_cap"].sum()
        index_weights = np.array([
            snap.loc[t, "market_cap"] / total_cap if t in snap.index else 0.0
            for t in tickers
        ], dtype=float)

        return fundamentals, price_matrix, index_weights
