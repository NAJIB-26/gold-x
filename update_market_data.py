"""Validate live Yahoo Finance data and atomically publish app/chart snapshots."""
from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from data_fetcher import fetch_live_data
from data_store import data_file_path

ROOT = Path(__file__).resolve().parent
TICKER = "GC=F"
MAX_SESSIONS = 500
MIN_SESSIONS = 450
REQUIRED_INPUTS = (
    "current_price", "price_change", "gold_change_1d", "gold_change_5d",
    "gold_change_20d", "gold_volatility_10d", "gold_history_available",
    "dxy_change", "sp500_change_5d", "vix",
)
OHLC = ("Open", "High", "Low", "Close")


def download_gold_history() -> pd.DataFrame:
    """Download two years of daily GC=F OHLC directly from Yahoo Finance."""
    import yfinance as yf

    frame = yf.download(
        TICKER, period="2y", interval="1d", auto_adjust=False,
        progress=False, threads=False, timeout=20,
    )
    if frame is None or frame.empty:
        raise ValueError("Yahoo Finance returned no GC=F history")
    return frame


def _normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("History is not a non-empty DataFrame")
    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        selected_level = None
        for level in range(data.columns.nlevels):
            labels = {str(label).strip().lower() for label in data.columns.get_level_values(level)}
            if {name.lower() for name in OHLC}.issubset(labels):
                selected_level = level
                break
        if selected_level is None:
            raise ValueError("Could not identify OHLC columns in Yahoo response")
        data.columns = data.columns.get_level_values(selected_level)
    data.columns = [str(column).strip().title() for column in data.columns]
    if any(name not in data.columns for name in OHLC):
        raise ValueError("History must contain Open, High, Low, and Close")
    data = data.loc[:, list(OHLC)].apply(pd.to_numeric, errors="coerce")
    data = data.dropna(subset=list(OHLC))
    if data.empty:
        raise ValueError("History contains no complete OHLC rows")
    return data


def _chart_payload(frame: pd.DataFrame, now: datetime) -> dict[str, Any]:
    data = _normalize_ohlc(frame)
    dates: list[str] = []
    for raw_date in data.index:
        stamp = pd.Timestamp(raw_date)
        if pd.isna(stamp):
            raise ValueError("History contains an invalid date")
        if stamp.tzinfo is not None:
            stamp = stamp.tz_convert("UTC")
        dates.append(stamp.date().isoformat())
    if len(set(dates)) != len(dates):
        raise ValueError("History contains duplicate trading dates")
    if any(date.fromisoformat(day) > now.date() + timedelta(days=1) for day in dates):
        raise ValueError("History contains a future trading date")
    oldest_allowed = now.date() - timedelta(days=740)
    if any(date.fromisoformat(day) < oldest_allowed for day in dates):
        raise ValueError("History extends beyond the requested two-year window")

    data = data.assign(_date=dates).sort_values("_date", kind="stable")
    if len(data) < MIN_SESSIONS:
        raise ValueError(f"History is too short: expected at least {MIN_SESSIONS} daily sessions")
    if date.fromisoformat(str(data["_date"].iloc[-1])) < now.date() - timedelta(days=10):
        raise ValueError("Latest GC=F session is stale; refusing to publish cached or old data")
    data = data.tail(MAX_SESSIONS)

    for field in OHLC:
        values = [float(value) for value in data[field].tolist()]
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(f"History contains an invalid {field} price")
    for _, row in data.iterrows():
        op, high, low, close = (float(row[key]) for key in OHLC)
        if low > min(op, close) or high < max(op, close) or low > high:
            raise ValueError(f"Invalid OHLC ordering on {row['_date']}")
    columns = {
        field.lower(): [float(value) for value in data[field].tolist()]
        for field in OHLC
    }
    return {
        "ticker": TICKER,
        "instrument": "Gold futures (GC=F), not spot XAU/USD",
        "source": "Yahoo Finance",
        "updated_at_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "dates": data["_date"].tolist(),
        "open": columns["open"],
        "high": columns["high"],
        "low": columns["low"],
        "close": columns["close"],
    }


def _finite_json(value: Any, location: str = "data") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _finite_json(child, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _finite_json(child, f"{location}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite number at {location}")


def _validate_snapshot(snapshot: Any) -> dict[str, Any]:
    if not isinstance(snapshot, dict):
        raise ValueError("fetch_live_data() did not return a snapshot")
    quality = snapshot.get("data_quality")
    if quality not in {"live", "partial"}:
        raise ValueError("Snapshot is cached/fixture data, not a fresh live response")
    source = str(snapshot.get("data_source", "")).lower()
    if "yahoo" not in source:
        raise ValueError("Snapshot source is not Yahoo Finance")
    data_sources = snapshot.get("data_sources")
    if not isinstance(data_sources, dict):
        raise ValueError("Snapshot is missing per-field source metadata")
    gold_source = str(data_sources.get("current_price", "")).lower()
    if "yahoo finance" not in gold_source or "gc=f" not in gold_source:
        raise ValueError("Gold price must be a fresh Yahoo Finance GC=F value")
    for key in REQUIRED_INPUTS:
        if key not in snapshot:
            raise ValueError(f"Snapshot is missing model input {key}")
    for key in REQUIRED_INPUTS:
        value = snapshot[key]
        if key == "gold_history_available":
            if not isinstance(value, bool):
                raise ValueError("gold_history_available must be boolean")
        elif value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Snapshot input {key} is invalid")
    if float(snapshot["current_price"]) <= 0 or float(snapshot["vix"]) < 0:
        raise ValueError("Snapshot prices are outside valid ranges")
    clean = json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
    sources = dict(clean.pop("data_sources"))
    gold_fields = ("price_change", "gold_change_1d", "gold_change_5d", "gold_change_20d", "gold_volatility_10d")
    for key in gold_fields:
        sources.setdefault(key, gold_source)
    sources.setdefault("dxy_change", "غير متاح")
    sources.setdefault("sp500_change_5d", "غير متاح")
    sources.setdefault("vix", "غير متاح")
    sources.update({
        "quality": quality,
        "model_assumption_features": "قيم افتراضية ثابتة في data_fetcher.py؛ ليست بيانات سوق مباشرة",
        "chart": "Yahoo Finance GC=F futures",
    })
    clean["sources"] = sources
    return clean


def _atomic_write_many(payloads: dict[Path, bytes]) -> None:
    originals = {path: path.read_bytes() if path.exists() else None for path in payloads}
    staged: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for path, content in payloads.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
                staged[path] = Path(handle.name)
        for path, temporary in staged.items():
            os.replace(temporary, path)
            replaced.append(path)
    except Exception:
        for path in reversed(replaced):
            previous = originals[path]
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                restore = path.with_name(f".{path.name}.restore")
                restore.write_bytes(previous)
                os.replace(restore, path)
        raise
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def refresh_files(
    fetch_fn: Callable[[], Any] | None = None,
    history_fn: Callable[[], pd.DataFrame] | None = None,
    root: Path = ROOT,
) -> dict[str, Path]:
    """Build and publish all three data files; preserve previous files on any failure."""
    fetch_fn = fetch_fn or (lambda: fetch_live_data(force_refresh=True))
    history_fn = history_fn or download_gold_history
    cache_path = data_file_path()
    previous_cache = cache_path.read_bytes() if cache_path.exists() else None

    try:
        raw_snapshot = fetch_fn()
    finally:
        # fetch_live_data() writes data/market_data.json itself before chart validation.
        # Undo that side effect now; only publish it after every output validates.
        if previous_cache is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            restore = cache_path.with_name(f".{cache_path.name}.restore")
            restore.write_bytes(previous_cache)
            os.replace(restore, cache_path)

    now = datetime.now(timezone.utc)
    snapshot = _validate_snapshot(raw_snapshot)
    if snapshot["data_quality"] == "live":
        snapshot["data_source"] = "Yahoo Finance GC=F futures + Yahoo Finance indicators"
    else:
        snapshot["data_source"] = "Yahoo Finance GC=F futures; some secondary indicators use fallback values"
    snapshot["sources"]["chart"] = "Yahoo Finance GC=F futures"
    snapshot["updated_at"] = now.astimezone().isoformat(timespec="seconds")
    snapshot["updated_at_utc"] = now.isoformat(timespec="seconds").replace("+00:00", "Z")
    chart = _chart_payload(history_fn(), now)
    latest_close = chart["close"][-1]
    if abs(float(snapshot["current_price"]) - latest_close) / latest_close > 0.05:
        raise ValueError("Live snapshot price does not agree with the latest GC=F close")

    cache_document = {
        "schema_version": 1,
        "saved_at_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "data": snapshot,
    }
    output_paths = [root / "data.json", root / "chart_data.json", cache_path]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("Output paths overlap")
    documents = dict(zip(output_paths, (snapshot, chart, cache_document)))
    payloads = {
        path: (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        for path, document in documents.items()
    }
    _atomic_write_many(payloads)
    return {"data": root / "data.json", "chart": root / "chart_data.json", "cache": cache_path}


def main() -> int:
    try:
        paths = refresh_files()
        print("Updated validated market files:")
        for path in paths.values():
            print(f"- {path}")
        return 0
    except Exception as exc:
        print(f"Market data refresh failed; previous files preserved: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
