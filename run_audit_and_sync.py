"""Standalone script to test data fetching, validate fields, and write a health report."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from data_fetcher import fetch_live_data

REPORT_PATH = Path("data_health_report.json")


def audit_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if not payload:
        return {
            "checked_at_utc": now_utc,
            "status": "FAILED",
            "reason": "No live or cached data returned",
            "current_price": None,
            "data_source": None,
            "data_quality": "missing",
            "warnings": ["تعذر الحصول على أي بيانات صالحة من المصادر أو الكاش."],
        }

    price = payload.get("current_price")
    valid_price = isinstance(price, (int, float)) and float(price) > 0

    warnings = list(payload.get("data_warnings") or [])
    if not valid_price:
        warnings.append("قيمة سعر الذهب الحالية غير صالحة أو صفرية.")

    return {
        "checked_at_utc": now_utc,
        "status": "OK" if valid_price else "WARNING",
        "current_price": float(price) if valid_price else price,
        "price_change": payload.get("price_change"),
        "data_source": payload.get("data_source"),
        "data_quality": payload.get("data_quality"),
        "updated_at_utc": payload.get("updated_at_utc"),
        "warnings": warnings,
    }


def main() -> None:
    raw_data = fetch_live_data(force_refresh=True)
    report = audit_payload(raw_data)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
