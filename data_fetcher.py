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
        warnings: list[str] = []
        source_by_name: dict[str, str] = {}
        for name, ticker in TICKERS.items():
            try:
                series[name] = _close(_history(ticker))
                if series[name].empty:
                    raise ValueError(f"No valid closes for {ticker}")
                source_by_name[name] = f"Yahoo Finance {ticker}"
            except Exception as exc:
                series[name] = pd.Series(dtype="float64")
                if name == "gold":
                    raise ValueError(f"Gold source unavailable: {exc}") from exc
                warnings.append(f"تعذر تحديث مؤشر {name} من Yahoo Finance؛ استُخدمت قيمة احتياطية.")
        gold = series["gold"]
        if gold.empty:
            raise ValueError("Gold price history is empty")
        returns = gold.pct_change().dropna()
        g1 = _change(gold, 1) or 0.0
        dxy_change = _change(series["dxy"], 5)
        nasdaq_change = _change(series["nasdaq"], 5)
        vix_value = float(series["vix"].iloc[-1]) if not series["vix"].empty else None
        if dxy_change is None:
            warnings.append("لم يتوفر سجل كافٍ للدولار؛ استُخدمت قيمة التغير الاحتياطية 0.0.")
        if nasdaq_change is None:
            warnings.append("لم يتوفر سجل كافٍ لناسداك؛ استُخدمت قيمة التغير الاحتياطية 0.0.")
        if vix_value is None:
            warnings.append("لم تتوفر قراءة VIX؛ استُخدمت القيمة الاحتياطية 20.0.")
        dxy_source = source_by_name.get("dxy", "احتياطي ثابت: 0.0") if dxy_change is not None else "احتياطي ثابت: 0.0 (سجل غير كافٍ)"
        nasdaq_source = source_by_name.get("nasdaq", "احتياطي ثابت: 0.0") if nasdaq_change is not None else "احتياطي ثابت: 0.0 (سجل غير كافٍ)"
        live_sources = {
            "current_price": "Yahoo Finance GC=F futures",
            "price_change": "Yahoo Finance GC=F futures",
            "gold_change_1d": "Yahoo Finance GC=F futures",
            "gold_change_5d": "Yahoo Finance GC=F futures",
            "gold_change_20d": "Yahoo Finance GC=F futures",
            "gold_volatility_10d": "Yahoo Finance GC=F futures",
            "dxy_change": dxy_source,
            "sp500_change_5d": nasdaq_source,
            "vix": source_by_name.get("vix", "احتياطي ثابت: 20.0"),
            "gold_equity_corr": nasdaq_source,
        }
        quality = "live" if all(
            live_sources[key].startswith("Yahoo Finance")
            for key in ("current_price", "dxy_change", "sp500_change_5d", "vix")
        ) else "partial"
        if quality == "partial":
            warnings.append("سعر الذهب محدث، لكن بعض المؤشرات الثانوية احتياطية أو غير مكتملة.")
        result: dict[str, Any] = {
            "current_price": float(gold.iloc[-1]), "price_change": g1,
            "gold_change_1d": _change(gold, 1), "gold_change_5d": _change(gold, 5),
            "gold_change_20d": _change(gold, 20),
            "gold_volatility_10d": float(returns.tail(10).std()) if len(returns) >= 3 else 0.006,
            "gold_history_available": len(gold) >= 6,
            "dxy_change": dxy_change if dxy_change is not None else 0.0,
            "sp500_change_5d": nasdaq_change if nasdaq_change is not None else 0.0,
            "vix": vix_value if vix_value is not None else 20.0,
            "gold_equity_corr": 0.0, "gold_ai_correlation": 0.0,
            "volume_spike": 1.0, "tip_change": 0.0, "cpi_change": 0.0,
            "fed_stance": 0.0, "algo_intensity": 0.5, "open_interest_ratio": 1.0,
            "etf_outflow_ratio": 0.0, "ai_bubble_score": 0.0,
            "ai_earnings_surprise": 0.0, "ipo_sentiment": 0.0,
            "data_source": "Yahoo Finance" if quality == "live" else "Yahoo Finance GC=F + fallback indicators",
            "data_sources": live_sources, "data_quality": quality,
            "data_warnings": warnings, "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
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
