"""GOLD-X Arabic Streamlit dashboard; runs independently of the static index.html."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from advanced_layers import advanced_summary, build_advanced_snapshot, fetch_optional_market_data
from data_fetcher import fetch_live_data
from model import gold_x_model

st.set_page_config(page_title="GOLD-X 2.0 | تحليل الذهب", page_icon="🥇", layout="wide")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;600;700&display=swap');
    .stApp {
        background: #0d1117;
        color: #e6edf3;
        font-family: 'IBM Plex Sans Arabic', sans-serif;
        direction: rtl;
        text-align: right;
    }
    .block-container {max-width: 1180px; padding-top: 2rem;}
    [data-testid="stMetric"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 14px;
        padding: 1rem;
    }
    h1, h2, h3 {color: #d4af37;}
    [data-testid="stHeader"] {background: #0d1117;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🥇 GOLD-X 2.0")
st.caption("لوحة تحليلية عربية لأسعار الذهب · البيانات قد تتأخر أو تنقطع · ليست نصيحة استثمارية")


@st.cache_data(ttl=300, show_spinner=False)
def load_data():
    return fetch_live_data(force_refresh=True)


@st.cache_data(ttl=600, show_spinner=False)
def load_optional_data():
    return fetch_optional_market_data()


with st.sidebar:
    st.header("الإعدادات")
    if st.button("🔄 تحديث البيانات", width="stretch"):
        load_data.clear()
        load_optional_data.clear()
        st.rerun()
    st.caption("يتم جلب البيانات من Yahoo Finance عند توفره مع دعم مصدر REST اختياري ولقطة محلية.")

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
a.metric("سعر الذهب الحالي", f"${float(data.get('current_price') or 0):,.2f}", f"{float(data.get('price_change') or 0) * 100:+.2f}%")
b.metric("تقدير توضيحي", f"${float(result.get('predicted_price') or 0):,.2f}", f"{float(result.get('change_pct') or 0) * 100:+.2f}%")
c.metric("حالة السوق", str(result.get("regime", "غير محدد")))
st.info(str(result.get("recommendation", "")))

main, advanced, about = st.tabs(["📊 التحليل", "🧭 مؤشرات إضافية", "ℹ️ عن النظام"])

with main:
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("مساهمة المؤشرات (تقريبية)")
        values = result.get("breakdown") or {}
        chart = go.Figure(
            go.Bar(
                x=["اقتصادي", "تدفقات", "مؤشرات إضافية"],
                y=[
                    float(values.get("economic") or 0) * 100,
                    float(values.get("flow") or 0) * 100,
                    float(values.get("ai") or 0) * 100,
                ],
                marker_color=["#d4af37", "#e67e22", "#3498db"],
            )
        )
        chart.update_layout(
            height=320,
            paper_bgcolor="#161b22",
            plot_bgcolor="#161b22",
            font_color="#e6edf3",
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})

    with right:
        st.subheader("رادار المخاطر")
        radar = result.get("radar") or {}
        st.write(f"**{radar.get('status', 'غير متاح')} · {radar.get('score', 0)}/6**")
        st.write(str(radar.get("msg", "")))

        st.subheader("تقدير فجوة الافتتاح")
        gap = result.get("opening_gap") or {}
        if gap.get("status") == "INSUFFICIENT":
            st.warning(str(gap.get("message", "بيانات غير كافية")))
        else:
            st.write(f"{gap.get('direction', '')} · التغير التوضيحي {float(gap.get('expected_pct') or 0) * 100:+.2f}%")
            st.write(f"نطاق تقريبي: {float(gap.get('lower_pct') or 0) * 100:+.2f}% إلى {float(gap.get('upper_pct') or 0) * 100:+.2f}%")
            st.caption("هذا تقدير تعليمي مبسط، وليس نموذجاً مُعايراً أو ضماناً للنتيجة.")

    if result.get("warnings"):
        st.subheader("تنبيهات")
        for item in result["warnings"]:
            st.warning(item)

    with st.expander("المدخلات الخام"):
        st.json(data)

with advanced:
    optional_market = load_optional_data() or {}
    snapshot = build_advanced_snapshot({**data, **optional_market})
    x, y, z = st.columns(3)
    x.metric("مؤشر ركود تضخمي تعليمي", f"{float(snapshot.get('stagflation_score') or 0):.1f}/100")
    y.metric("مؤشر عدوى رقمية تعليمي", f"{float(snapshot.get('crypto_contagion_score') or 0):.1f}/100")
    z.metric("ميل هيكلي تقديري", f"{float(snapshot.get('structural_bias') or 0):.1f}/100")
    st.write(advanced_summary(snapshot))

    oil_5d = snapshot.get("oil_change_5d")
    btc_5d = snapshot.get("btc_change_5d")
    st.write("تغير النفط خلال 5 أيام:", "غير متاح" if oil_5d is None else f"{float(oil_5d) * 100:+.2f}%")
    st.write("تغير البيتكوين خلال 5 أيام:", "غير متاح" if btc_5d is None else f"{float(btc_5d) * 100:+.2f}%")
    for note in snapshot.get("notes") or []:
        st.caption(note)

with about:
    st.markdown(
        """هذا التطبيق منفصل عن صفحة `index.html` وعن سكربت الاختبار الرجعي `gold_x_system.py`.
        التقديرات هنا إرشادية وتعتمد على بيانات سوق خارجية، وقد تفشل أو تتأخر. لا تستخدمها كأوامر تداول.

        لتشغيل الواجهة: `pip install -r requirements.txt` ثم `streamlit run app.py`.
        لا تُرسل هذه النسخة بريداً آلياً ولا تنفذ عمليات تداول أو تغييرات في مستودعات أخرى."""
    )

st.divider()
st.caption("GOLD-X · أداة تعليمية للتحليل فقط. تحقق من المصدر والتوقيت، واستشر مختصاً قبل أي قرار مالي.")
