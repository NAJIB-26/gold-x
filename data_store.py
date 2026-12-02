"""Atomic local cache for the most recent valid market snapshot."""
from __future__ import annotations
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def data_file_path() -> Path:
    override = os.getenv("GOLD_X_DATA_FILE", "").strip()
    return Path(override).expanduser() if override else ROOT / "data" / "market_data.json"


def load_cached_data() -> dict[str, Any] | None:
    try:
        payload = json.loads(data_file_path().read_text(encoding="utf-8"))
        data = payload.get("data") if payload.get("schema_version") == 1 else None
        return data if isinstance(data, dict) and float(data.get("current_price", 0)) > 0 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def save_cached_data(data: dict[str, Any]) -> bool:
    path = data_file_path()
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        safe = json.loads(json.dumps(data, ensure_ascii=False, default=float, allow_nan=False))
        payload = {"schema_version": 1,
                   "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                   "data": safe}
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.replace(path)
        return True
    except (OSError, TypeError, ValueError):
        if temporary:
            temporary.unlink(missing_ok=True)
        return False
