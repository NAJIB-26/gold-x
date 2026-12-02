"""GOLD-X Arabic Streamlit dashboard; runs independently of the static index.html."""
from __future__ import annotations
import json
import math
from datetime import date
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from advanced_layers import advanced_summary, build_advanced_snapshot, fetch_optional_market_data
from data_fetcher import fetch_live_data
from model import gold_x_model

st.set_page_config(page_title="GOLD-X 2.0 | تحليل الذهب", page_icon="🥇", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap');
.stApp {background:#0d1117;color:#e6edf3;font-family:'IBM Plex Sans Arabic',sans-serif}
.block-container{max-width:1180px;padding-top:2rem}
[data-testid="stMetric"]{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:1rem}
h1,h2,h3{color:#d4af37} [data-testid="stHeader"]{background:#0d1117}
</style><div dir="rtl"></div>
""", unsafe_allow_html=True)
st.title("🥇 GOLD-X 2.0")
st.caption("لوحة تحليلية عربية لأسعار الذهب · البيانات قد تتأخر أو تنقطع · ليست نصيحة استثمارية")

@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    return fetch_live_data()


def load_chart_data():
    """Load only a well-formed local GC=F chart; never invent fallback prices."""
    path = Path(__file__).resolve().parent / "chart_data.json"
    try:
        chart = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(chart, dict) or chart.get("ticker") != "GC=F":
            return None
        dates = chart.get("dates")
        arrays = [chart.get(name) for name in ("open", "high", "low", "close")]
        if not isinstance(dates, list) or len(dates) < 450 or len(dates) > 500:
            return None
        if any(not isinstance(values, list) or len(values) != len(dates) for values in arrays):
            return None
        parsed_dates = [date.fromisoformat(value) for value in dates]
        if parsed_dates != sorted(parsed_dates) or len(set(parsed_dates)) != len(parsed_dates):
            return None
        numeric = []
        for values in arrays:
            converted = [float(value) for value in values]
            if any(not math.isfinite(value) or value <= 0 for value in converted):
                return None
            numeric.append(converted)
        opens, highs, lows, closes = numeric
        if any(low > min(open_, close) or high < max(open_, close) or low > high
               for open_, high, low, close in zip(opens, highs, lows, closes)):
            return None
        chart.update({"dates": [value.isoformat() for value in parsed_dates],
                      "open": opens, "high": highs, "low": lows, "close": closes})
        return chart
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None

with st.sidebar:
    st.header("الإعدادات")
    if st.button("🔄 تحديث البيانات", use_container_width=True):
        load_data.clear()
        st.rerun()
    st.caption("يتم جلب البيانات من Yahoo Finance عند توفره. لا توجد مفاتيح مطلوبة.")

with st.spinner("جاري تحميل بيانات السوق..."):
    data = load_data()
if not data:
    st.error("تعذر جلب بيانات الذهب ولا توجد لقطة محلية صالحة. تحقق من الاتصال أو أعد المحاولة لاحقاً.")
    st.stop()

quality = data.get("data_quality", "unknown")
if quality == "live":
    st.success(f"بيانات مباشرة · {data.get('data_source')} · {data.get('updated_at_utc', '')}")
else:
    st.warning(f"بيانات احتياطية أو جزئية · {data.get('data_source')} · راجع وقت اللقطة قبل استخدامها.")
for warning in data.get("data_warnings", []):
    st.caption(f"تنبيه: {warning}")

result = gold_x_model(data)
a, b, c = st.columns(3)
a.metric("سعر الذهب الحالي", f"${data['current_price']:,.2f}", f"{float(data.get('price_change') or 0)*100:+.2f}%")
b.metric("تقدير توضيحي", f"${result['predicted_price']:,.2f}", f"{result['change_pct']*100:+.2f}%")
c.metric("حالة السوق", result["regime"])
st.info(result["recommendation"])

main, advanced, about = st.tabs(["📊 التحليل", "🧭 مؤشرات إضافية", "ℹ️ عن النظام"])
with main:
    st.subheader("السجل التاريخي لعقود الذهب GC=F")
    history = load_chart_data()
    if history:
        history_figure = go.Figure(go.Candlestick(
            x=history["dates"], open=history["open"], high=history["high"],
            low=history["low"], close=history["close"], name="GC=F",
            increasing_line_color="#2ecc71", decreasing_line_color="#e74c3c",
        ))
        history_figure.update_layout(
            height=430, paper_bgcolor="#161b22", plot_bgcolor="#161b22",
            font_color="#e6edf3", margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="التاريخ", yaxis_title="السعر (دولار/أونصة)",
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(history_figure, use_container_width=True, config={"displayModeBar": False})
        st.caption(f"المصدر: Yahoo Finance · GC=F عقود ذهب آجلة، وليست XAU/USD الفورية · آخر تحديث UTC: {history.get('updated_at_utc', 'غير متاح')}")
    else:
        st.info("السجل التاريخي المحلي غير متاح أو غير صالح حالياً؛ لم تُعرض أسعار بديلة أو تجريبية.")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("مساهمة المؤشرات (تقريبية)")
        values = result["breakdown"]
        chart = go.Figure(go.Bar(x=["اقتصادي", "تدفقات", "مؤشرات إضافية"],
                                 y=[values["economic"]*100, values["flow"]*100, values["ai"]*100],
                                 marker_color=["#d4af37", "#e67e22", "#3498db"]))
        chart.update_layout(height=320, paper_bgcolor="#161b22", plot_bgcolor="#161b22",
                            font_color="#e6edf3", margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    with right:
        st.subheader("رادار المخاطر")
        radar = result["radar"]
        st.write(f"**{radar['status']} · {radar['score']}/6**")
        st.write(radar["msg"])
        st.subheader("تقدير فجوة الافتتاح")
        gap = result["opening_gap"]
        if gap["status"] == "INSUFFICIENT":
            st.warning(gap["message"])
        else:
            st.write(f"{gap['direction']} · التغير التوضيحي {gap['expected_pct']*100:+.2f}%")
            st.write(f"نطاق تقريبي: {gap['lower_pct']*100:+.2f}% إلى {gap['upper_pct']*100:+.2f}%")
            st.caption("هذا تقدير تعليمي مبسط، وليس نموذجاً مُعايراً أو ضماناً للنتيجة.")
    if result["warnings"]:
        st.subheader("تنبيهات")
        for item in result["warnings"]:
            st.warning(item)
    with st.expander("المدخلات الخام"):
        st.json(data)
with advanced:
    snapshot = build_advanced_snapshot({**data, **fetch_optional_market_data()})
    x, y, z = st.columns(3)
    x.metric("مؤشر ركود تضخمي تعليمي", f"{snapshot['stagflation_score']:.1f}/100")
    y.metric("مؤشر عدوى رقمية تعليمي", f"{snapshot['crypto_contagion_score']:.1f}/100")
    z.metric("ميل هيكلي تقديري", f"{snapshot['structural_bias']:.1f}/100")
    st.write(advanced_summary(snapshot))
    st.write("تغير النفط خلال 5 أيام:", "غير متاح" if snapshot["oil_change_5d"] is None else f"{snapshot['oil_change_5d']*100:+.2f}%")
    st.write("تغير البيتكوين خلال 5 أيام:", "غير متاح" if snapshot["btc_change_5d"] is None else f"{snapshot['btc_change_5d']*100:+.2f}%")
    for note in snapshot["notes"]: st.caption(note)
with about:
    st.markdown("""هذا التطبيق منفصل عن صفحة `index.html` وعن سكربت الاختبار الرجعي `gold_x_system.py`.
    التقديرات هنا إرشادية وتعتمد على بيانات سوق خارجية، وقد تفشل أو تتأخر. لا تستخدمها كأوامر تداول.

    لتشغيل الواجهة: `pip install -r requirements.txt` ثم `streamlit run app.py`.
    لا تُرسل هذه النسخة بريداً آلياً ولا تنفذ عمليات تداول أو تغييرات في مستودعات أخرى.""")

st.divider()
st.caption("GOLD-X · أداة تعليمية للتحليل فقط. تحقق من المصدر والتوقيت، واستشر مختصاً قبل أي قرار مالي.")
