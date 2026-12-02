"""Fetch gold and market context from Yahoo Finance, with a local last-known fallback."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from data_store import load_cached_data, save_cached_data

TICKERS = {"gold": "GC=F", "dxy": "DX-Y.NYB", "nasdaq": "^IXIC", "vix": "^VIX"}


def _history(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    frame = yf.download(ticker, period="3mo", interval="1d", auto_adjust=False,
                        progress=False, threads=False, timeout=8)
    if frame is None or frame.empty:
        raise ValueError(f"No data returned for {ticker}")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    return frame.dropna(how="all")


def _close(frame: pd.DataFrame) -> pd.Series:
    series = frame["Close"]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return pd.to_numeric(series, errors="coerce").dropna()


def _change(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods or not float(series.iloc[-periods - 1]):
        return None
    return float(series.iloc[-1] / series.iloc[-periods - 1] - 1)


def fetch_live_data(force_refresh: bool = False) -> dict[str, Any] | None:
    """Fetch current data; if unavailable, return the repository's cached snapshot."""
    del force_refresh
    try:
        series: dict[str, pd.Series] = {}
        for name, ticker in TICKERS.items():
            series[name] = _close(_history(ticker))
        gold = series["gold"]
        if gold.empty:
            raise ValueError("Gold price history is empty")
        returns = gold.pct_change().dropna()
        g1 = _change(gold, 1) or 0.0
        result: dict[str, Any] = {
            "current_price": float(gold.iloc[-1]), "price_change": g1,
            "gold_change_1d": _change(gold, 1), "gold_change_5d": _change(gold, 5),
            "gold_change_20d": _change(gold, 20),
            "gold_volatility_10d": float(returns.tail(10).std()) if len(returns) >= 3 else 0.006,
            "gold_history_available": len(gold) >= 6,
            "dxy_change": _change(series["dxy"], 5) or 0.0,
            "sp500_change_5d": _change(series["nasdaq"], 5) or 0.0,
            "vix": float(series["vix"].iloc[-1]),
            "gold_equity_corr": 0.0, "gold_ai_correlation": 0.0,
            "volume_spike": 1.0, "tip_change": 0.0, "cpi_change": 0.0,
            "fed_stance": 0.0, "algo_intensity": 0.5, "open_interest_ratio": 1.0,
            "etf_outflow_ratio": 0.0, "ai_bubble_score": 0.0,
            "ai_earnings_surprise": 0.0, "ipo_sentiment": 0.0,
            "data_source": "Yahoo Finance", "data_quality": "live",
            "data_warnings": [], "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        save_cached_data(result)
        return result
    except Exception as exc:
        cached = load_cached_data()
        if cached is None:
            return None
        cached["data_quality"] = "cached"
        cached["storage_status"] = "cached"
        cached["data_source"] = f"لقطة محلية سابقة · {cached.get('data_source', 'غير معروف')}"
        cached.setdefault("data_warnings", []).append(f"تعذر التحديث الحي: {exc}")
        return cached
