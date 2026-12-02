"""GOLD-X forecasting logic. Educational only; not investment advice."""
from enum import Enum
from typing import Any


class MarketRegime(str, Enum):
    NORMAL = "NORMAL"
    STRESS = "STRESS"
    CRISIS = "CRISIS"


def gold_x_model(data: dict[str, Any]) -> dict[str, Any]:
    """Build a transparent, bounded heuristic snapshot from available market data."""
    vix = float(data.get("vix") or 20)
    sp = float(data.get("sp500_change_5d") or 0)
    dxy = float(data.get("dxy_change") or 0)
    gold_1d = float(data.get("gold_change_1d") or data.get("price_change") or 0)
    gold_5d = float(data.get("gold_change_5d") or 0)
    vol = max(float(data.get("gold_volatility_10d") or 0.006), 0.002)
    stress = int(vix > 25) + int(vix > 35) + int(sp < -0.02) + int(sp < -0.05)
    regime = MarketRegime.CRISIS if stress >= 4 else MarketRegime.STRESS if stress >= 2 else MarketRegime.NORMAL

    # Bounded illustrative estimate; deliberately does not claim statistical certainty.
    raw_change = 0.45 * gold_1d + 0.25 * gold_5d / 5 - 0.15 * dxy - 0.10 * sp
    change = max(-0.04, min(0.04, raw_change))
    price = float(data["current_price"])
    forecast = price * (1 + change)
    confidence = min(7.0, max(1.0, 3.0 + abs(change) / max(vol, 0.002)))
    expected_pct = change
    band = max(0.003, vol * 0.75)
    opening_gap = {
        "status": "ESTIMATE" if data.get("gold_history_available") else "INSUFFICIENT",
        "direction": "ارتفاع مرجح" if expected_pct > 0.0015 else "هبوط مرجح" if expected_pct < -0.0015 else "قريب من الإغلاق",
        "expected_pct": expected_pct,
        "lower_pct": max(-0.06, expected_pct - band),
        "upper_pct": min(0.06, expected_pct + band),
        "probability_up": min(0.85, max(0.15, 0.5 + expected_pct / max(vol * 3, 0.01))),
        "confidence": confidence * 10,
        "message": "تقدير توضيحي مبني على تغيرات وتقلبات حديثة؛ ليس توقعاً مضموناً.",
    }
    if not data.get("gold_history_available"):
        opening_gap.update(direction="غير متاح", expected_pct=None, lower_pct=None, upper_pct=None,
                           probability_up=None, message="السجل التاريخي غير كافٍ لعرض تقدير.")

    radar_score = int(vix > 30) * 2 + int(gold_1d < -0.02) * 2 + int(sp < -0.03) * 2
    radar_status = "CRITICAL" if radar_score >= 5 else "WARNING" if radar_score >= 3 else "CLEAR"
    radar_msg = {"CRITICAL": "ضغط سوق مرتفع؛ تحقق من البيانات والمخاطر.",
                 "WARNING": "توجد مؤشرات ضغط؛ راقب تقلبات السوق.",
                 "CLEAR": "لا تظهر المؤشرات المتاحة ضغطاً استثنائياً."}[radar_status]
    recommendation = "⚠️ حياد / انتظار؛ هذه قراءة آلية غير مخصصة للاستثمار."
    warnings = []
    if regime != MarketRegime.NORMAL:
        warnings.append("التقلب أو ضغط السوق مرتفع وفق المؤشرات المتاحة.")
    if data.get("data_quality") != "live":
        warnings.append("البيانات ليست كاملة ومباشرة؛ راجع المصدر ووقت التحديث.")
    return {
        "regime": regime.value, "change_pct": change, "predicted_price": forecast,
        "confidence": confidence, "recommendation": recommendation,
        "radar": {"status": radar_status, "score": radar_score, "msg": radar_msg},
        "opening_gap": opening_gap, "warnings": warnings,
        "breakdown": {"economic": -dxy, "flow": -max(0, -gold_1d), "ai": 0.0},
        "weights": {"economic": 0.6, "flow": 0.2, "ai": 0.2},
    }
