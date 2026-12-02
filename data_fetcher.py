"""Fetch gold and market context from Yahoo Finance, with a local last-known fallback."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from data_store import load_cached_data, save_cached_data

TICKERS = {"gold": "GC=F", "dxy": "DX-Y.NYB", "nasdaq": "^IXIC", "vix": "^VIX"}
SECONDARY_DEFAULTS = {"dxy_change": 0.0, "sp500_change_5d": 0.0, "vix": 20.0}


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
        gold = _close(_history(TICKERS["gold"]))
        if gold.empty:
            raise ValueError("Gold price history is empty")

        warnings: list[str] = []
        data_sources = {"gold": "Yahoo Finance · GC=F (عقد آجل مستمر)"}
        secondary: dict[str, pd.Series | None] = {}
        for name in ("dxy", "nasdaq", "vix"):
            try:
                secondary[name] = _close(_history(TICKERS[name]))
                if secondary[name].empty:
                    raise ValueError("empty series")
                data_sources[name] = f"Yahoo Finance · {TICKERS[name]}"
            except Exception as exc:
                secondary[name] = None
                data_sources[name] = "قيمة احتياطية — تعذر تحديث المصدر"
                warnings.append(f"تعذر تحديث {name} من Yahoo Finance؛ استُخدمت قيمة احتياطية معلنة ({type(exc).__name__}).")

        returns = gold.pct_change().dropna()
        g1 = _change(gold, 1) or 0.0
        dxy_change = _change(secondary["dxy"], 5) if secondary["dxy"] is not None else None
        nasdaq_change = _change(secondary["nasdaq"], 5) if secondary["nasdaq"] is not None else None
        vix_series = secondary["vix"]
        vix_value = float(vix_series.iloc[-1]) if vix_series is not None and not vix_series.empty else None

        for name, value in (("dxy", dxy_change), ("nasdaq", nasdaq_change), ("vix", vix_value)):
            if value is None and secondary[name] is not None:
                secondary_key = "sp500_change_5d" if name == "nasdaq" else "dxy_change" if name == "dxy" else "vix"
                warnings.append(f"لا تتوفر قراءة كافية لـ {name}؛ استُخدمت القيمة الاحتياطية {SECONDARY_DEFAULTS[secondary_key]}.")
                data_sources[name] = "قيمة احتياطية — سجل غير كافٍ"

        gold_history = [
            {"date": pd.Timestamp(date).date().isoformat(), "close": float(value)}
            for date, value in gold.tail(120).items()
        ]
        observation_date = pd.Timestamp(gold.index[-1]).date().isoformat()
        complete = dxy_change is not None and nasdaq_change is not None and vix_value is not None
        result: dict[str, Any] = {
            "current_price": float(gold.iloc[-1]), "price_change": g1,
            "gold_change_1d": _change(gold, 1), "gold_change_5d": _change(gold, 5),
            "gold_change_20d": _change(gold, 20),
            "gold_volatility_10d": float(returns.tail(10).std()) if len(returns) >= 3 else 0.006,
            "gold_history_available": len(gold) >= 6,
            "gold_history": gold_history,
            "gold_observation_date": observation_date,
            "dxy_change": dxy_change if dxy_change is not None else SECONDARY_DEFAULTS["dxy_change"],
            "sp500_change_5d": nasdaq_change if nasdaq_change is not None else SECONDARY_DEFAULTS["sp500_change_5d"],
            "vix": vix_value if vix_value is not None else SECONDARY_DEFAULTS["vix"],
            "gold_equity_corr": 0.0, "gold_ai_correlation": 0.0,
            "volume_spike": 1.0, "tip_change": 0.0, "cpi_change": 0.0,
            "fed_stance": 0.0, "algo_intensity": 0.5, "open_interest_ratio": 1.0,
            "etf_outflow_ratio": 0.0, "ai_bubble_score": 0.0,
            "ai_earnings_surprise": 0.0, "ipo_sentiment": 0.0,
            "data_source": "Yahoo Finance" if complete else "Yahoo Finance · بعض المؤشرات احتياطية",
            "data_sources": data_sources,
            "data_quality": "live" if complete else "partial",
            "data_warnings": warnings,
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        save_cached_data(result)
        return result
    except Exception:
        cached = load_cached_data()
        if cached is None:
            return None
        cached["data_quality"] = "cached"
        cached["storage_status"] = "cached"
        cached["data_source"] = f"لقطة محلية سابقة · {cached.get('data_source', 'غير معروف')}"
        cached.setdefault("data_warnings", []).append("تعذر تحديث سعر الذهب من المصدر الحي؛ عُرضت آخر لقطة محفوظة.")
        cached.setdefault("data_sources", {"gold": "لقطة محلية محفوظة", "dxy": "لقطة محلية محفوظة", "nasdaq": "لقطة محلية محفوظة", "vix": "لقطة محلية محفوظة"})
        return cached
