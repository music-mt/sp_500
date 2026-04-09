"""
data_manager.py
---------------
真實資料與即時資料更新的專責維護模組。

功能涵蓋：
    1. 本地快取管理（parquet 格式，分股票 × 分資料類型）
    2. yfinance 價格資料自動抓取與增量更新
    3. 基本面指標（RoA, PtE, PtB, PtS, RoE）自動計算
    4. S&P 500 成分股清單維護（含市值權重）
    5. 快取版本管控與資料完整性檢查
    6. 每日排程更新（可搭配 cron / Windows Task Scheduler）

依賴：
    pip install yfinance pandas numpy requests

使用範例：
    dm = DataManager(cache_dir="./sp500_cache")
    dm.update()                             # 增量更新至今日
    snap = dm.get_snapshot("2024-07-14")    # 取一個評估日快照
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# 常數
# ─────────────────────────────────────────────────────────────────────────────

CACHE_VERSION = "1.0"
PRICE_FILE    = "prices.parquet"
FUND_FILE     = "fundamentals.parquet"
META_FILE     = "meta.json"
WEIGHTS_FILE  = "weights.parquet"

# S&P 500 成分股清單（從 Wikipedia 自動抓取）
SP500_WIKI_URL = (
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 成分股清單取得
# ─────────────────────────────────────────────────────────────────────────────

def fetch_sp500_tickers() -> pd.DataFrame:
    """
    從 Wikipedia 抓取最新 S&P 500 成分股清單。

    Returns
    -------
    DataFrame: columns = [Symbol, Security, GICS Sector, Date added]
    """
    try:
        resp = requests.get(
            SP500_WIKI_URL,
            headers={"User-Agent": "Mozilla/5.0 (sp500-pipeline)"},
            timeout=30,
        )
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        df = tables[0]
        df.columns = [c.strip() for c in df.columns]
        df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)
        logger.info(f"成分股清單抓取完成，共 {len(df)} 支。")
        return df[["Symbol", "Security", "GICS Sector"]].copy()
    except Exception as e:
        logger.error(f"成分股清單抓取失敗：{e}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 2. 價格資料抓取
# ─────────────────────────────────────────────────────────────────────────────

def fetch_prices(
    tickers:    List[str],
    start_date: str,
    end_date:   str,
    batch_size: int = 50,
    sleep_sec:  float = 1.0,
) -> pd.DataFrame:
    """
    透過 yfinance 批次抓取收盤價。

    Parameters
    ----------
    tickers    : 股票代碼清單。
    start_date : 'YYYY-MM-DD' 格式起始日。
    end_date   : 'YYYY-MM-DD' 格式結束日。
    batch_size : 每批抓取數量（避免單次請求過大）。
    sleep_sec  : 批次間隔秒數（避免被限速）。

    Returns
    -------
    DataFrame: index = date, columns = tickers（只保留 Adj Close）。
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("請先安裝 yfinance：pip install yfinance")

    all_frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        logger.info(
            f"抓取價格 batch {i//batch_size + 1}/"
            f"{(len(tickers) - 1)//batch_size + 1} ..."
        )
        try:
            raw = yf.download(
                batch,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
            )
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"]
            else:
                close = raw[["Close"]].rename(columns={"Close": batch[0]})
            all_frames.append(close)
        except Exception as e:
            logger.warning(f"Batch {batch[:3]}... 抓取失敗：{e}")
        time.sleep(sleep_sec)

    if not all_frames:
        raise RuntimeError("所有批次抓取均失敗，請檢查網路連線。")

    prices = pd.concat(all_frames, axis=1)
    prices.index = pd.to_datetime(prices.index).normalize()
    prices.sort_index(inplace=True)
    logger.info(
        f"價格資料整理完成：{prices.shape[0]} 個交易日 × {prices.shape[1]} 支股票"
    )
    return prices


# ─────────────────────────────────────────────────────────────────────────────
# 3. 基本面指標計算（由 yfinance info 及 financials）
# ─────────────────────────────────────────────────────────────────────────────

def fetch_fundamentals_single(ticker: str) -> Dict[str, float]:
    """
    抓取單一股票的最新一季基本面指標。

    Returns
    -------
    dict: {RoA, PtE, PtB, PtS, RoE, market_cap}
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("請先安裝 yfinance：pip install yfinance")

    info = yf.Ticker(ticker).info
    result = {
        "RoA":        info.get("returnOnAssets",  np.nan),
        "PtE":        info.get("trailingPE",       np.nan),
        "PtB":        info.get("priceToBook",      np.nan),
        "PtS":        info.get("priceToSalesTrailing12Months", np.nan),
        "RoE":        info.get("returnOnEquity",   np.nan),
        "market_cap": info.get("marketCap",        np.nan),
    }
    return result


def fetch_fundamentals_batch(
    tickers:   List[str],
    sleep_sec: float = 0.5,
) -> pd.DataFrame:
    """
    批次抓取基本面指標，回傳 DataFrame（index = ticker）。
    """
    rows = {}
    for i, t in enumerate(tickers):
        try:
            rows[t] = fetch_fundamentals_single(t)
        except Exception as e:
            logger.warning(f"  {t}: 基本面抓取失敗 → {e}")
            rows[t] = {
                k: np.nan
                for k in ("RoA", "PtE", "PtB", "PtS", "RoE", "market_cap")
            }
        if i % 20 == 19:
            logger.info(f"  基本面進度：{i+1}/{len(tickers)}")
            time.sleep(sleep_sec)

    return pd.DataFrame(rows).T


# ─────────────────────────────────────────────────────────────────────────────
# 4. 主資料管理器
# ─────────────────────────────────────────────────────────────────────────────

class DataManager:
    """
    S&P 500 資料的本地快取管理與增量更新中心。

    快取目錄結構
    ─────────────
    cache_dir/
        meta.json          快取版本、最後更新時間、成分股清單
        prices.parquet     (date × ticker) 收盤價
        fundamentals.parquet  (ticker × [RoA,PtE,PtB,PtS,RoE,market_cap])
        weights.parquet    (ticker × date → 市值權重，依快照日期計算)

    Parameters
    ----------
    cache_dir       : 本地快取路徑。
    history_days    : 初始化時抓取的歷史天數（預設 500 天，約兩年）。
    auto_create     : 若目錄不存在則自動建立。
    """

    def __init__(
        self,
        cache_dir:    str  = "./sp500_cache",
        history_days: int  = 500,
        auto_create:  bool = True,
    ):
        self.cache_dir    = Path(cache_dir)
        self.history_days = history_days

        if auto_create:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._meta:          dict              = self._load_meta()
        self._prices:        Optional[pd.DataFrame] = None
        self._fundamentals:  Optional[pd.DataFrame] = None
        self._tickers:       Optional[List[str]]    = None

    # ── 內部工具 ──────────────────────────────────────────────────────────

    def _meta_path(self)  -> Path: return self.cache_dir / META_FILE
    def _price_path(self) -> Path: return self.cache_dir / PRICE_FILE
    def _fund_path(self)  -> Path: return self.cache_dir / FUND_FILE

    def _load_meta(self) -> dict:
        p = self._meta_path()
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {"version": CACHE_VERSION, "last_update": None, "tickers": []}

    def _save_meta(self):
        with open(self._meta_path(), "w", encoding="utf-8") as f:
            json.dump(self._meta, f, ensure_ascii=False, indent=2)

    def _is_initialised(self) -> bool:
        return (
            self._price_path().exists()
            and self._fund_path().exists()
            and bool(self._meta.get("tickers"))
        )

    # ── 成分股清單 ────────────────────────────────────────────────────────

    def get_tickers(self, force_refresh: bool = False) -> List[str]:
        """取得當前 S&P 500 成分股代碼清單。"""
        if self._tickers and not force_refresh:
            return self._tickers
        if self._meta.get("tickers") and not force_refresh:
            self._tickers = self._meta["tickers"]
            return self._tickers
        df = fetch_sp500_tickers()
        self._tickers = df["Symbol"].tolist()
        self._meta["tickers"] = self._tickers
        self._save_meta()
        return self._tickers

    # ── 價格快取 ──────────────────────────────────────────────────────────

    def load_prices(self) -> pd.DataFrame:
        """從快取讀取價格資料。"""
        if self._prices is not None:
            return self._prices
        if not self._price_path().exists():
            raise FileNotFoundError("價格快取不存在，請先執行 initialise() 或 update()。")
        self._prices = pd.read_parquet(self._price_path())
        return self._prices

    def _save_prices(self, df: pd.DataFrame):
        df.to_parquet(self._price_path())
        self._prices = df

    # ── 基本面快取 ────────────────────────────────────────────────────────

    def load_fundamentals(self) -> pd.DataFrame:
        """從快取讀取基本面資料（最新一期）。"""
        if self._fundamentals is not None:
            return self._fundamentals
        if not self._fund_path().exists():
            raise FileNotFoundError("基本面快取不存在，請先執行 initialise() 或 update()。")
        self._fundamentals = pd.read_parquet(self._fund_path())
        return self._fundamentals

    def _save_fundamentals(self, df: pd.DataFrame):
        df.to_parquet(self._fund_path())
        self._fundamentals = df

    # ── 初始化（首次建立快取）────────────────────────────────────────────

    def initialise(self) -> "DataManager":
        """
        首次初始化：抓取成分股清單、歷史價格、最新基本面。
        首次執行約需 10–30 分鐘（視網速及 rate limit）。
        """
        if self._is_initialised():
            logger.info("快取已存在，跳過初始化。請使用 update() 增量更新。")
            return self

        logger.info("▶ 開始初始化 S&P 500 資料快取...")

        # 1. 成分股清單
        tickers = self.get_tickers(force_refresh=True)
        logger.info(f"  成分股數量：{len(tickers)}")

        # 2. 歷史價格
        end_dt   = date.today().strftime("%Y-%m-%d")
        start_dt = (date.today() - timedelta(days=self.history_days)).strftime("%Y-%m-%d")
        prices = fetch_prices(tickers, start_dt, end_dt)
        self._save_prices(prices)

        # 3. 基本面
        logger.info("  抓取基本面指標（耗時較長）...")
        fund = fetch_fundamentals_batch(tickers)
        self._save_fundamentals(fund)

        # 4. 更新 meta
        self._meta["last_update"] = datetime.now().isoformat()
        self._meta["price_start"] = start_dt
        self._meta["price_end"]   = end_dt
        self._save_meta()

        logger.info("▶ 初始化完成。")
        return self

    # ── 增量更新 ──────────────────────────────────────────────────────────

    def update(
        self,
        refresh_fundamentals: bool = True,
        refresh_tickers:      bool = False,
    ) -> "DataManager":
        """
        增量更新至今日。

        Parameters
        ----------
        refresh_fundamentals : 是否同步更新基本面（建議每週執行一次）。
        refresh_tickers      : 是否重新抓取成分股清單（指數成分每季調整）。
        """
        if not self._is_initialised():
            logger.info("快取尚未初始化，執行 initialise()...")
            return self.initialise()

        logger.info("▶ 開始增量更新...")

        # 1. 判斷缺口
        prices   = self.load_prices()
        last_dt  = prices.index.max()
        today_dt = pd.Timestamp(date.today())

        if last_dt.date() >= date.today():
            logger.info("  價格資料已是最新，無需更新。")
        else:
            start_dt = (last_dt + timedelta(days=1)).strftime("%Y-%m-%d")
            end_dt   = today_dt.strftime("%Y-%m-%d")

            # 2. 可選：刷新成分股清單
            if refresh_tickers:
                tickers = self.get_tickers(force_refresh=True)
            else:
                tickers = self.get_tickers()

            # 3. 抓取缺口價格
            logger.info(f"  補抓價格：{start_dt} → {end_dt}")
            new_prices = fetch_prices(tickers, start_dt, end_dt)

            # 4. 合併並去重
            merged = pd.concat([prices, new_prices]).loc[
                ~pd.concat([prices, new_prices]).index.duplicated(keep="last")
            ].sort_index()
            self._save_prices(merged)
            logger.info(f"  價格更新完成，總計 {len(merged)} 個交易日。")

        # 5. 基本面更新（重新全量抓取，因 yfinance 不提供歷史基本面）
        if refresh_fundamentals:
            logger.info("  更新基本面指標...")
            fund = fetch_fundamentals_batch(self.get_tickers())
            self._save_fundamentals(fund)
            logger.info("  基本面更新完成。")

        self._meta["last_update"] = datetime.now().isoformat()
        self._save_meta()
        logger.info("▶ 增量更新完成。")
        return self

    # ── 快照取得（供 CriteriaBuilder 使用）───────────────────────────────

    def get_snapshot(
        self,
        eval_date:       str,
        training_window: int = 60,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """
        取得指定評估日的資料快照，直接對接 CriteriaBuilder.fit_transform()。

        Parameters
        ----------
        eval_date       : 評估日 'YYYY-MM-DD'。
        training_window : 訓練視窗大小（期數）。

        Returns
        -------
        fundamentals   : dict，keys = RoA/PtE/PtB/PtS/RoE，各為 (N,) array。
        price_matrix   : (training_window+1, N) 收盤價矩陣。
        index_weights  : (N,) 市值權重（正規化至 1）。
        """
        prices = self.load_prices()
        fund   = self.load_fundamentals()

        # 找評估日在價格資料中的位置
        eval_ts = pd.Timestamp(eval_date)
        trading_dates = prices.index[prices.index <= eval_ts].sort_values()

        if len(trading_dates) < training_window + 1:
            raise ValueError(
                f"評估日 {eval_date} 前的交易日不足 {training_window + 1} 天。"
            )

        window_dates = trading_dates[-(training_window + 1):]

        # 取出共同股票（同時有價格和基本面的）
        common_tickers = sorted(
            set(prices.columns) & set(fund.index)
        )
        N = len(common_tickers)
        if N == 0:
            raise ValueError("價格資料與基本面資料無共同股票，請重新更新快取。")

        # 價格矩陣
        price_matrix = prices.loc[window_dates, common_tickers].values  # (tw+1, N)

        # 基本面快照（用最新一期，yfinance 不提供歷史基本面）
        fundamentals = {}
        for key in ("RoA", "PtE", "PtB", "PtS", "RoE"):
            arr = fund.loc[common_tickers, key].values.astype(float)
            fundamentals[key] = arr

        # 市值權重
        caps = fund.loc[common_tickers, "market_cap"].values.astype(float)
        caps = np.where(np.isnan(caps), 0.0, caps)
        total_cap = caps.sum()
        index_weights = caps / (total_cap + 1e-12)

        logger.info(
            f"快照 {eval_date}：{N} 支股票，"
            f"訓練視窗 {len(window_dates)-1} 個交易日。"
        )
        return fundamentals, price_matrix, index_weights

    # ── 狀態查詢 ──────────────────────────────────────────────────────────

    def status(self) -> str:
        """回傳快取狀態報告字串。"""
        lines = ["=" * 50, "  DataManager 快取狀態", "=" * 50]

        if not self._is_initialised():
            lines.append("  ✗  快取尚未初始化。請執行 dm.initialise()")
            return "\n".join(lines)

        prices = self.load_prices()
        fund   = self.load_fundamentals()

        lines += [
            f"  快取路徑    : {self.cache_dir}",
            f"  最後更新    : {self._meta.get('last_update', '未知')}",
            f"  成分股數量  : {len(self.get_tickers())}",
            f"  價格時間範圍: {prices.index.min().date()} → {prices.index.max().date()}",
            f"  交易日數    : {len(prices)}",
            f"  基本面股票數: {len(fund)}",
            f"  基本面欄位  : {list(fund.columns)}",
            f"  NaN 比例    : "
            f"價格 {prices.isna().mean().mean():.2%} / "
            f"基本面 {fund.isna().mean().mean():.2%}",
        ]
        lines.append("=" * 50)
        return "\n".join(lines)

    # ── 資料品質檢查 ──────────────────────────────────────────────────────

    def check_integrity(self) -> Dict[str, object]:
        """
        執行資料完整性檢查，回傳問題清單。

        Checks
        ------
        1. 價格資料是否有連續缺口（超過 5 個交易日）
        2. 基本面是否有超過 30% NaN 的股票
        3. 市值為 0 或 NaN 的股票
        4. 快取版本是否與當前版本一致
        """
        issues = []
        prices = self.load_prices()
        fund   = self.load_fundamentals()

        # 1. 價格缺口
        gaps = prices.index.to_series().diff().dt.days.dropna()
        large_gaps = gaps[gaps > 7]
        if len(large_gaps) > 0:
            issues.append({
                "type":    "price_gap",
                "detail":  f"發現 {len(large_gaps)} 個超過 7 日的價格缺口",
                "dates":   large_gaps.index.tolist()[:5],
            })

        # 2. 基本面 NaN
        nan_ratio = fund.isna().mean(axis=1)
        bad_stocks = nan_ratio[nan_ratio > 0.3].index.tolist()
        if bad_stocks:
            issues.append({
                "type":   "fundamentals_nan",
                "detail": f"{len(bad_stocks)} 支股票基本面 NaN > 30%",
                "tickers": bad_stocks[:10],
            })

        # 3. 市值問題
        if "market_cap" in fund.columns:
            zero_cap = fund[fund["market_cap"].fillna(0) <= 0].index.tolist()
            if zero_cap:
                issues.append({
                    "type":    "zero_market_cap",
                    "detail":  f"{len(zero_cap)} 支股票市值為 0 或缺失",
                    "tickers": zero_cap[:10],
                })

        # 4. 版本檢查
        if self._meta.get("version") != CACHE_VERSION:
            issues.append({
                "type":   "version_mismatch",
                "detail": f"快取版本 {self._meta.get('version')} ≠ 當前版本 {CACHE_VERSION}",
            })

        return {
            "status":     "OK" if not issues else "WARNING",
            "n_issues":   len(issues),
            "issues":     issues,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 5. 排程輔助（可搭配 cron / Windows Task Scheduler）
# ─────────────────────────────────────────────────────────────────────────────

def daily_update_job(cache_dir: str = "./sp500_cache"):
    """
    每日排程任務進入點。
    建議設定於每個交易日 18:00 後執行（美股收盤後）。

    cron 範例（每週一至五 18:30 執行）：
        30 18 * * 1-5 python /path/to/data_manager.py

    Windows Task Scheduler：
        Action: python C:\\path\\data_manager.py
        Trigger: Daily, 18:30
    """
    logger.info("=== 每日排程更新啟動 ===")
    dm = DataManager(cache_dir=cache_dir)

    # 週五更新基本面，其餘只更新價格
    today_weekday = date.today().weekday()  # 0=Monday, 4=Friday
    refresh_fund  = (today_weekday == 4)

    dm.update(refresh_fundamentals=refresh_fund)

    report = dm.check_integrity()
    if report["status"] != "OK":
        logger.warning(f"資料品質警告：{report['n_issues']} 個問題")
        for issue in report["issues"]:
            logger.warning(f"  [{issue['type']}] {issue['detail']}")

    logger.info(f"=== 排程更新完成：{datetime.now().strftime('%Y-%m-%d %H:%M')} ===")
    print(dm.status())


# ─────────────────────────────────────────────────────────────────────────────
# 6. 與 pipeline.py 的整合橋接
# ─────────────────────────────────────────────────────────────────────────────

class LivePipelineBridge:
    """
    將 DataManager 的即時快照直接橋接至 TwoLayerPipeline。

    使用範例
    --------
    bridge = LivePipelineBridge(cache_dir="./sp500_cache")
    bridge.update()
    result = bridge.predict_today()
    print(result)
    # {'date': '2024-07-15', 'M': 0.42, 'direction': 'Up', ...}
    """

    def __init__(
        self,
        cache_dir:           str  = "./sp500_cache",
        aggregation_method:  str  = "index_weight",
        training_window:     int  = 60,
    ):
        self.dm                 = DataManager(cache_dir=cache_dir)
        self.aggregation_method = aggregation_method
        self.training_window    = training_window

        # 延遲載入，避免循環依賴
        self._pipe = None

    def _get_pipe(self):
        if self._pipe is None:
            from pipeline import TwoLayerPipeline
            self._pipe = TwoLayerPipeline(
                aggregation_method = self.aggregation_method,
                use_credibility    = True,
                calibrate_tau      = False,   # 即時預測用固定門檻
            )
        return self._pipe

    def update(self) -> "LivePipelineBridge":
        """更新快取至最新。"""
        self.dm.update(refresh_fundamentals=True)
        return self

    def predict(self, eval_date: Optional[str] = None) -> dict:
        """
        對指定日期（或今日）執行完整的兩層預測。

        Parameters
        ----------
        eval_date : 'YYYY-MM-DD' 格式，預設為今日。

        Returns
        -------
        dict: date, M, direction, tau_up, tau_down, n_stocks
        """
        from criteria import CriteriaBuilder
        from aggregation import MarketAggregator

        if eval_date is None:
            eval_date = date.today().strftime("%Y-%m-%d")

        fundamentals, price_matrix, index_weights = self.dm.get_snapshot(
            eval_date, training_window=self.training_window
        )

        builder = CriteriaBuilder(
            training_window = self.training_window,
            sigma_mult      = 3.0,
        )
        from interclass_nb import InterclassNB
        clf = InterclassNB()

        sm, im = builder.fit_transform(fundamentals, price_matrix)
        X_list = builder.to_criterion_list(sm, im)
        stock_results = clf.classify(X_list)

        direction_scores = np.array([r["direction_score"] for r in stock_results])
        credibilities    = np.array([r["credibility"]     for r in stock_results])

        pipe = self._get_pipe()
        agg  = pipe.aggregator
        result = agg.aggregate(direction_scores, credibilities, index_weights)

        return {
            "date":      eval_date,
            "M":         result["M"],
            "direction": result["direction"],
            "tau_up":    agg.tau_up,
            "tau_down":  agg.tau_down,
            "n_stocks":  len(stock_results),
        }

    def predict_today(self) -> dict:
        """今日預測的快捷方法。"""
        return self.predict(eval_date=None)


# ─────────────────────────────────────────────────────────────────────────────
# 命令列入口（作為排程腳本直接執行）
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    cache = sys.argv[1] if len(sys.argv) > 1 else "./sp500_cache"
    daily_update_job(cache_dir=cache)
