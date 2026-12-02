from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import data_fetcher
import update_market_data
from data_store import save_cached_data


SNAPSHOT = {
    "current_price": 2345.32,
    "price_change": 0.001,
    "gold_change_1d": 0.001,
    "gold_change_5d": 0.004,
    "gold_change_20d": 0.02,
    "gold_volatility_10d": 0.006,
    "gold_history_available": True,
    "dxy_change": -0.003,
    "sp500_change_5d": 0.002,
    "vix": 18.0,
    "data_source": "Yahoo Finance",
    "data_quality": "live",
    "data_sources": {
        "current_price": "Yahoo Finance GC=F futures",
        "dxy_change": "Yahoo Finance DX-Y.NYB",
        "sp500_change_5d": "Yahoo Finance ^IXIC",
        "vix": "Yahoo Finance ^VIX",
    },
}


def fake_history(rows: int = 520) -> pd.DataFrame:
    end = datetime.now(timezone.utc).date()
    dates = pd.bdate_range(end=end, periods=rows)
    base = [2200.0 + i * 0.28 for i in range(rows)]
    return pd.DataFrame({
        "Open": [price - 0.2 for price in base],
        "High": [price + 1.0 for price in base],
        "Low": [price - 1.0 for price in base],
        "Close": base,
    }, index=dates)


class UpdateMarketDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.root = Path(self.tempdir.name) / "repo"
        self.root.mkdir()
        self.cache_path = Path(self.tempdir.name) / "cache" / "market_data.json"
        self.env = patch.dict(os.environ, {"GOLD_X_DATA_FILE": str(self.cache_path)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def fake_fetch(self, snapshot=SNAPSHOT):
        # Emulate fetch_live_data()'s side effect without importing/calling yfinance.
        self.assertTrue(save_cached_data(dict(snapshot)))
        return dict(snapshot)

    def test_success_writes_flat_snapshot_and_aligned_sorted_chart(self) -> None:
        previous_cache = b"previous cache bytes\n"
        self.cache_path.parent.mkdir(parents=True)
        self.cache_path.write_bytes(previous_cache)
        update_market_data.refresh_files(
            fetch_fn=self.fake_fetch, history_fn=lambda: fake_history().iloc[::-1], root=self.root,
        )
        snapshot = json.loads((self.root / "data.json").read_text(encoding="utf-8"))
        chart = json.loads((self.root / "chart_data.json").read_text(encoding="utf-8"))
        cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        self.assertIn("current_price", snapshot)
        self.assertEqual(snapshot["data_quality"], "live")
        self.assertEqual(snapshot["sources"]["dxy_change"], "Yahoo Finance DX-Y.NYB")
        self.assertEqual(snapshot["sources"]["vix"], "Yahoo Finance ^VIX")
        self.assertEqual(snapshot["data_source"].split()[0], "Yahoo")
        self.assertIn("updated_at", snapshot)
        self.assertIn("updated_at_utc", snapshot)
        self.assertEqual(chart["ticker"], "GC=F")
        self.assertEqual(len(chart["dates"]), 500)
        self.assertEqual(chart["dates"], sorted(chart["dates"]))
        self.assertEqual(chart["close"], sorted(chart["close"]))
        self.assertEqual(len({len(chart[key]) for key in ("dates", "open", "high", "low", "close")}), 1)
        self.assertEqual(cache["data"]["current_price"], SNAPSHOT["current_price"])
        for path in (self.root / "data.json", self.root / "chart_data.json", self.cache_path):
            json.loads(path.read_text(encoding="utf-8"))

    def test_partial_snapshot_keeps_live_gold_and_marks_fallback_indicator(self) -> None:
        partial = dict(SNAPSHOT, data_quality="partial", data_source="Yahoo Finance GC=F + fallback indicators")
        partial["data_sources"] = dict(SNAPSHOT["data_sources"], dxy_change="احتياطي ثابت: 0.0")
        update_market_data.refresh_files(
            fetch_fn=lambda: self.fake_fetch(partial), history_fn=fake_history, root=self.root,
        )
        published = json.loads((self.root / "data.json").read_text(encoding="utf-8"))
        self.assertEqual(published["data_quality"], "partial")
        self.assertEqual(published["sources"]["dxy_change"], "احتياطي ثابت: 0.0")
        self.assertIn("fallback", published["data_source"])

    def test_bad_chart_preserves_every_previous_file(self) -> None:
        paths = [self.root / "data.json", self.root / "chart_data.json", self.cache_path]
        for index, path in enumerate(paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"previous-{index}\n".encode())
        old_bytes = {path: path.read_bytes() for path in paths}
        bad = fake_history()
        bad.iloc[-1, bad.columns.get_loc("High")] = 1.0
        with self.assertRaises(ValueError):
            update_market_data.refresh_files(
                fetch_fn=self.fake_fetch, history_fn=lambda: bad, root=self.root,
            )
        self.assertEqual({path: path.read_bytes() for path in paths}, old_bytes)

    def test_cached_snapshot_is_rejected_and_old_cache_is_restored(self) -> None:
        self.cache_path.parent.mkdir(parents=True)
        self.cache_path.write_text("old cache", encoding="utf-8")
        cached = dict(SNAPSHOT, data_quality="cached")
        with self.assertRaisesRegex(ValueError, "cached/fixture"):
            update_market_data.refresh_files(
                fetch_fn=lambda: self.fake_fetch(cached), history_fn=fake_history, root=self.root,
            )
        self.assertEqual(self.cache_path.read_text(encoding="utf-8"), "old cache")
        self.assertFalse((self.root / "data.json").exists())
        self.assertFalse((self.root / "chart_data.json").exists())


class PartialFetcherTests(unittest.TestCase):
    def test_secondary_failure_keeps_live_gold_and_marks_default_source(self) -> None:
        dates = pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=60)

        def mock_history(ticker: str) -> pd.DataFrame:
            if ticker == "DX-Y.NYB":
                raise RuntimeError("secondary Yahoo request failed")
            values = [2300.0 + index for index in range(60)]
            if ticker == "^VIX":
                values = [18.0 + index * 0.01 for index in range(60)]
            return pd.DataFrame({"Close": values}, index=dates)

        with patch("data_fetcher._history", side_effect=mock_history), patch(
            "data_fetcher.save_cached_data", return_value=True
        ):
            result = data_fetcher.fetch_live_data(force_refresh=True)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["data_quality"], "partial")
        self.assertEqual(result["current_price"], 2359.0)
        self.assertEqual(result["dxy_change"], 0.0)
        self.assertIn("احتياطي ثابت: 0.0", result["data_sources"]["dxy_change"])
        self.assertEqual(result["data_sources"]["current_price"], "Yahoo Finance GC=F futures")


if __name__ == "__main__":
    unittest.main()
