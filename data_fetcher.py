"""Fetch gold and market context with multi-source fallback and local cache."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from data_store import load_cached_data, save_cached_data

GOLD_TICKERS = ["GC=F", "XAUUSD=X"]
CONTEXT_TICKERS = {
    "dxy": "DX-Y.NYB",
    "nasdaq": "^IXIC",
    "vix": "^VIX",
}
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def _download_close_series(ticker: str, period: str = "3mo", timeout: int = 8) -> pd.Series:
    import yfinance as yf

    frame = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=timeout,
    )
    if frame is None or frame.empty:
        raise ValueError(f"No data returned for {ticker}")

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    if "Close" not in frame.columns:
        raise ValueError(f"Missing Close column for {ticker}")

    series = frame["Close"]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]

    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        raise ValueError(f"All Close values are NaN for {ticker}")
    return clean


def _change(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    prev_val = float(series.iloc[-periods - 1])
    last_val = float(series.iloc[-1])
    if prev_val == 0.0:
        return None
    return (last_val / prev_val) - 1.0


def _fetch_gold_from_yfinance(warnings: list[str]) -> tuple[pd.Series, str] | None:
    for ticker in GOLD_TICKERS:
        try:
            gold = _download_close_series(ticker, period="3mo", timeout=8)
            if float(gold.iloc[-1]) > 0:
                return gold, f"Yahoo Finance ({ticker})"
        except Exception as exc:
            warnings.append(f"فشل جلب الذهب من {ticker}: {exc}")
    return None


def _fetch_gold_from_rest_api(warnings: list[str]) -> float | None:
    """Optional REST fallback using requests via Streamlit secrets if configured."""
    try:
        import streamlit as st

        api_url = st.secrets.get("GOLD_API_URL") if hasattr(st, "secrets") else None
        api_key = st.secrets.get("GOLD_API_KEY") if hasattr(st, "secrets") else None
    except Exception:
        api_url, api_key = None, None

    if not api_url:
        return None

    headers = {**DEFAULT_HEADERS}
    if api_key:
        headers["x-access-token"] = str(api_key)
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.get(str(api_url), headers=headers, timeout=8)
        resp.raise_for_status()
        payload = resp.json()
        for key in ("price", "gold_price", "xau_price", "rate"):
            if key in payload and payload[key] is not None:
                val = float(payload[key])
                if val > 0:
                    return val
    except Exception as exc:
        warnings.append(f"فشل المصدر البديل (REST API): {exc}")
    return None


def _fetch_context_series(warnings: list[str]) -> dict[str, pd.Series]:
    loaded: dict[str, pd.Series] = {}
    for name, ticker in CONTEXT_TICKERS.items():
        try:
            loaded[name] = _download_close_series(ticker, period="3mo", timeout=6)
        except Exception as exc:
            warnings.append(f"تعذر جلب مؤشر {name} ({ticker}): {exc}")
    return loaded


def fetch_live_data(force_refresh: bool = False) -> dict[str, Any] | None:
    """Fetch current data; if unavailable, return the repository's cached snapshot."""
    _ = force_refresh
    warnings: list[str] = []

    yf_gold = _fetch_gold_from_yfinance(warnings)
    context = _fetch_context_series(warnings)

    if yf_gold is not None:
        gold_series, source_name = yf_gold
        current_price = float(gold_series.iloc[-1])
        returns = gold_series.pct_change().dropna()
        g1 = _change(gold_series, 1)
        g5 = _change(gold_series, 5)
        g20 = _change(gold_series, 20)
        vol_10d = float(returns.tail(10).std()) if len(returns) >= 3 else 0.006
        history_ok = len(gold_series) >= 6
    else:
        rest_price = _fetch_gold_from_rest_api(warnings)
        if rest_price is None:
            cached = load_cached_data()
            if cached is None:
                return None
            fallback_copy = dict(cached)
            existing_warnings = list(fallback_copy.get("data_warnings") or [])
            for w in warnings[-3:]:
                if w not in existing_warnings:
                    existing_warnings.append(w)
            fallback_copy["data_quality"] = "cached"
            fallback_copy["storage_status"] = "cached"
            fallback_copy["data_source"] = (
                f"لقطة محلية سابقة · {cached.get('data_source', 'غير معروف')}"
            )
            fallback_copy["data_warnings"] = existing_warnings
            return fallback_copy

        source_name = "REST API"
        current_price = rest_price
        g1 = 0.0
        g5 = None
        g20 = None
        vol_10d = 0.006
        history_ok = False
        warnings.append("تم جلب السعر الفوري من مصدر بديل؛ السلاسل التاريخية غير متاحة.")

    dxy_series = context.get("dxy")
    nasdaq_series = context.get("nasdaq")
    vix_series = context.get("vix")

    quality = "live" if not warnings else "partial"
    result: dict[str, Any] = {
        "current_price": current_price,
        "price_change": g1 or 0.0,
        "gold_change_1d": g1,
        "gold_change_5d": g5,
        "gold_change_20d": g20,
        "gold_volatility_10d": vol_10d,
        "gold_history_available": history_ok,
        "dxy_change": (_change(dxy_series, 5) or 0.0) if dxy_series is not None else 0.0,
        "sp500_change_5d": (_change(nasdaq_series, 5) or 0.0) if nasdaq_series is not None else 0.0,
        "vix": float(vix_series.iloc[-1]) if vix_series is not None else 0.0,
        "gold_equity_corr": 0.0,
        "gold_ai_correlation": 0.0,
        "volume_spike": 1.0,
        "tip_change": 0.0,
        "cpi_change": 0.0,
        "fed_stance": 0.0,
        "algo_intensity": 0.5,
        "open_interest_ratio": 1.0,
        "etf_outflow_ratio": 0.0,
        "ai_bubble_score": 0.0,
        "ai_earnings_surprise": 0.0,
        "ipo_sentiment": 0.0,
        "data_source": source_name,
        "data_quality": quality,
        "data_warnings": warnings,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    save_cached_data(result)
    return result
