"""Optional context indicators. Missing data remains explicitly unavailable."""
from __future__ import annotations
from typing import Any


def fetch_optional_market_data() -> dict[str, float | None]:
    result: dict[str, float | None] = {"oil_change_5d": None, "btc_change_5d": None}
    try:
        import yfinance as yf
        for key, ticker in (("oil_change_5d", "BZ=F"), ("btc_change_5d", "BTC-USD")):
            try:
                frame = yf.download(ticker, period="1mo", auto_adjust=False,
                                    progress=False, threads=False, timeout=5)
                close = frame["Close"] if frame is not None and not frame.empty else None
                if hasattr(close, "columns"):
                    close = close.iloc[:, 0]
                close = close.dropna() if close is not None else []
                if len(close) > 5:
                    result[key] = float(close.iloc[-1] / close.iloc[-6] - 1)
            except Exception:
                continue
    except Exception:
        pass
    return result


def build_advanced_snapshot(data: dict[str, Any]) -> dict[str, Any]:
    quality = str(data.get("data_quality", "unknown"))
    oil, btc = data.get("oil_change_5d"), data.get("btc_change_5d")
    dxy = float(data.get("dxy_change") or 0)
    vix = float(data.get("vix") or 20)
    cpi = float(data.get("cpi_change") or 0)
    fed = float(data.get("fed_stance") or 0)
    clamp = lambda x: round(max(0.0, min(100.0, x)), 1)
    stagflation = clamp(50 + cpi * 1800 + (float(oil or 0) * 220) - fed * 8 + max(vix - 20, 0) * 1.2)
    contagion = clamp(max(0, -float(btc or 0)) * 700 + max(vix - 22, 0) * 2)
    structural = clamp(50 - dxy * 350 + (10 if quality == "live" else 0))
    return {"source_state": "مباشر" if quality == "live" else "جزئي / افتراضي",
            "stagflation_score": stagflation, "crypto_contagion_score": contagion,
            "structural_bias": structural, "oil_change_5d": oil, "btc_change_5d": btc,
            "notes": ["هذه مؤشرات تعليمية وليست بيانات اقتصادية كاملة.",
                      "المؤشرات غير المتاحة لا تُعرض كبيانات مباشرة."]}


def advanced_summary(snapshot: dict[str, Any]) -> str:
    score = snapshot["stagflation_score"]
    return ("إشارات ضغط مرتفعة وفق المدخلات المتاحة." if score >= 70 else
            "إشارات مختلطة؛ لا توجد قراءة حاسمة." if score >= 45 else
            "إشارات الضغط منخفضة وفق المدخلات الحالية.")
