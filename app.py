"""GOLD-X Arabic Streamlit dashboard; runs independently of the static index.html."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from advanced_layers import advanced_summary, build_advanced_snapshot, fetch_optional_market_data
from data_fetcher import fetch_live_data
from model import gold_x_model


STALE_AFTER = timedelta(days=7)
DELAYED_AFTER = timedelta(hours=36)


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if text.endswith(" UTC"):
        text = text[:-4] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _freshness(data: dict[str, Any]) -> dict[str, Any]:
    observed = _parse_timestamp(data.get("gold_observation_date"))
    updated = _parse_timestamp(data.get("updated_at_utc"))
    reference = observed or updated
    if reference is None:
        return {"state": "unknown", "age": None, "label": "وقت اللقطة غير متاح", "expired": data.get("data_quality") in ("cached", "fallback")}

    age = max(timedelta(0), datetime.now(timezone.utc) - reference)
    if age > STALE_AFTER:
        state = "stale"
    elif age > DELAYED_AFTER:
        state = "delayed"
    else:
        state = "fresh"

    total_hours = int(age.total_seconds() // 3600)
    if total_hours < 1:
        relative = "أقل من ساعة"
    elif total_hours < 24:
        relative = "منذ ساعة" if total_hours == 1 else "منذ ساعتين" if total_hours == 2 else f"منذ {total_hours} ساعة"
    else:
        days = age.days
        relative = "منذ يوم" if days == 1 else "منذ يومين" if days == 2 else f"منذ {days} أيام"
    absolute = reference.strftime("%Y-%m-%d %H:%M UTC") if observed is None else reference.strftime("%Y-%m-%d")
    return {
        "state": state,
        "age": age,
        "label": f"{relative} · {absolute}",
        "expired": age > STALE_AFTER,
    }


def _source_state(source: Any, quality: str, freshness: dict[str, Any]) -> tuple[str, str]:
    text = str(source or "").lower()
    if "احتياطي" in text or "fallback" in text or "محلية" in text or "محفوظة" in text:
        return "🔴", "احتياطي / محفوظ"
    if freshness["state"] in ("stale", "unknown") or quality == "cached":
        return "🟡", "متأخر / لقطة محفوظة"
    if text:
        return "🟢", "متاح من المصدر"
    return "🟡", "المصدر غير محدد"


def _fmt_change(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "غير متاح"
    if pd.isna(number):
        return "غير متاح"
    return f"{number * 100:+.2f}%"


def _plot_history(history: Any) -> None:
    if not isinstance(history, list) or not history:
        st.info("لا يتوفر سجل أسعار تاريخي صالح للرسم في هذه اللقطة.")
        return
    rows = []
    for item in history:
        if not isinstance(item, dict):
            continue
        try:
            date = pd.to_datetime(item.get("date"), errors="raise")
            close = float(item.get("close"))
        except (TypeError, ValueError, OverflowError):
            continue
        if pd.notna(date) and pd.notna(close) and close > 0:
            rows.append((date, close))
    if len(rows) < 2:
        st.info("السجل التاريخي لا يحتوي على نقاط كافية للرسم.")
        return

    history_df = pd.DataFrame(rows, columns=["التاريخ", "السعر"])
    fig = go.Figure(go.Scatter(
        x=history_df["التاريخ"],
        y=history_df["السعر"],
        mode="lines",
        line=dict(color="#D4AF37", width=2),
        name="إغلاقات GC=F",
        hovertemplate="%{x|%Y-%m-%d}<br>$%{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        height=330,
        margin=dict(l=12, r=12, t=20, b=12),
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3", family="IBM Plex Sans Arabic"),
        xaxis=dict(title="التاريخ", gridcolor="#30363d"),
        yaxis=dict(title="السعر بالدولار / أونصة", gridcolor="#30363d"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _plot_price_comparison(current_price: float, estimate: float) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[current_price, estimate],
        mode="markers",
        marker=dict(
            size=[13, 18],
            color=["#8da1b9", "#FFD166"],
            symbol=["circle", "star"],
            line=dict(color="#FFFFFF", width=1),
        ),
        text=["آخر سعر متاح", "التقدير التوضيحي"],
        hovertemplate="%{text}<br>$%{y:,.2f}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=12, r=12, t=12, b=12),
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(color="#e6edf3", family="IBM Plex Sans Arabic"),
        xaxis=dict(
            tickmode="array",
            tickvals=[0, 1],
            ticktext=["آخر سعر متاح", "تقدير توضيحي · أفق غير محدد"],
            range=[-0.4, 1.4],
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(title="السعر بالدولار / أونصة", gridcolor="#30363d"),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


st.set_page_config(page_title="GOLD-X 2.0 | تحليل الذهب", page_icon="🥇", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
.stApp {background:#0d1117;color:#e6edf3;font-family:'IBM Plex Sans Arabic',sans-serif;direction:rtl}
.block-container {max-width:1180px;padding-top:1.5rem;padding-bottom:2.5rem}
[data-testid="stMetric"] {background:#161b22;border:1px solid #30363d;border-radius:14px;padding:1rem}
[data-testid="stMetricLabel"] {color:#b8c3d0}
[data-testid="stMetricValue"] {color:#f3f6fa}
h1,h2,h3 {color:#d4af37}
[data-testid="stHeader"] {background:#0d1117}
.small-note {color:#b8c3d0;font-size:.86rem;line-height:1.7}
</style>
""", unsafe_allow_html=True)
st.title("🥇 GOLD-X 2.0")
st.caption("لوحة تحليلية عربية للذهب · الأسعار من عقد GC=F الآجل المستمر وليست سعر السبوت · ليست نصيحة استثمارية")

@st.cache_data(ttl=300, show_spinner=False)
def load_data() -> dict[str, Any] | None:
    return fetch_live_data()

@st.cache_data(ttl=300, show_spinner=False)
def load_optional_data() -> dict[str, float | None]:
    return fetch_optional_market_data()

with st.spinner("جاري تحميل بيانات السوق..."):
    data = load_data()
if not data:
    st.error("تعذر جلب سعر الذهب ولا توجد لقطة محلية صالحة. تحقق من الاتصال ثم أعد المحاولة لاحقاً.")
    st.stop()

quality = str(data.get("data_quality", "unknown"))
freshness = _freshness(data)
expired = bool(freshness["expired"])
updated_at = data.get("updated_at_utc", "غير معروف")
observation_date = data.get("gold_observation_date")

if expired:
    st.error(f"بيانات اللقطة قديمة جداً ({freshness['label']}). نعرض السعر المحفوظ للتوثيق فقط، ونحجب التقدير والرادار كقراءات حالية.")
elif quality == "live" and freshness["state"] == "fresh":
    st.success(f"البيانات متاحة من المصادر · آخر جلب: {updated_at} · آخر تاريخ رصد للذهب: {observation_date or 'غير محدد'}")
elif quality == "partial":
    st.warning(f"بيانات جزئية · بعض المؤشرات احتياطية أو غير متاحة · عمر أحدث رصد للذهب: {freshness['label']}")
else:
    st.warning(f"لقطة محفوظة أو بيانات متأخرة · عمر أحدث رصد: {freshness['label']} · تحقق من المصدر قبل استخدام الأرقام.")

for warning in data.get("data_warnings", []):
    st.caption(f"تنبيه بيانات: {warning}")

result = None if expired else gold_x_model(data)

with st.sidebar:
    st.header("حالة البيانات")
    if st.button("🔄 تحديث البيانات", use_container_width=True):
        load_data.clear()
        load_optional_data.clear()
        st.rerun()
    st.caption(f"آخر جلب مسجل: {updated_at}")
    st.caption(f"آخر تاريخ رصد للذهب: {observation_date or 'غير متاح'}")
    st.markdown("---")
    st.subheader("المصادر لكل مؤشر")
    data_sources = data.get("data_sources", {})
    if not isinstance(data_sources, dict):
        data_sources = {}
    source_rows = [
        ("gold", "الذهب (GC=F)"),
        ("dxy", "الدولار"),
        ("nasdaq", "ناسداك"),
        ("vix", "VIX"),
    ]
    for key, label in source_rows:
        source = data_sources.get(key)
        if not source:
            source = "لقطة محلية محفوظة" if quality in ("cached", "fallback") else str(data.get("data_source", "غير محدد"))
        icon, status = _source_state(source, quality, freshness)
        st.markdown(f"{icon} **{label} — {status}**")
        st.caption(str(source))
    st.markdown("---")
    st.caption("يُحدّث التطبيق عند الطلب، ويخزن آخر لقطة ناجحة محلياً عند تعذر المصدر. لا توجد أوامر تداول آلية.")

if expired:
    price_col, source_col, estimate_col = st.columns(3)
    price_col.metric("آخر سعر محفوظ · GC=F", f"${float(data['current_price']):,.2f}")
    source_col.metric("تاريخ اللقطة", str(observation_date or updated_at))
    estimate_col.metric("تقدير حالي", "غير متاح")
    st.info("أعد المحاولة بعد عودة مصدر البيانات. لم نعرض التوقع أو درجة الإشارة أو حالة السوق من لقطة تجاوز عمرها سبعة أيام.")
else:
    col_price, col_estimate, col_regime, col_signal = st.columns(4)
    col_price.metric("آخر سعر متاح · GC=F", f"${float(data['current_price']):,.2f}", delta=_fmt_change(data.get("price_change")))
    col_estimate.metric("تقدير توضيحي", f"${result['predicted_price']:,.2f}", delta=_fmt_change(result["change_pct"]))
    col_regime.metric("حالة السوق", result["regime"])
    col_signal.metric("قوة الإشارة (داخلية)", f"{result['confidence']:.1f}/7")
    st.caption("أفق التقدير غير محدد في النموذج، والقوة مقياس داخلي غير مُعاير وليست احتمالاً أو ضماناً للدقة. لا نعرض نطاقاً إحصائياً غير مدعوم.")
    st.info("⏸️ حياد / انتظار — قراءة معلوماتية للنموذج وليست توصية استثمارية.")

main, advanced, about = st.tabs(["📊 التحليل والتوقع", "🧭 مؤشرات إضافية", "ℹ️ عن النظام"])
with main:
    if expired:
        st.subheader("سجل اللقطة التاريخية")
        _plot_history(data.get("gold_history"))
        with st.expander("البيانات الخام المحفوظة"):
            st.json(data)
    else:
        chart_col, risk_col = st.columns([1.2, 1])
        with chart_col:
            st.subheader("سجل أسعار الذهب")
            st.caption("إغلاقات يومية لعقد GC=F؛ لا تمثل أسعار الذهب الفورية.")
            _plot_history(data.get("gold_history"))
            st.subheader("مقارنة السعر والتقدير")
            _plot_price_comparison(float(data["current_price"]), float(result["predicted_price"]))
            st.caption("النقطة الصفراء تقدير توضيحي فقط؛ الرسم ليس مساراً زمنياً ولا يحدد موعداً متوقعاً للسعر.")
        with risk_col:
            st.subheader("رادار المخاطر")
            radar = result["radar"]
            st.write(f"**{radar['status']} · {radar['score']}/6**")
            st.write(radar["msg"])
            if result["warnings"]:
                st.subheader("تنبيهات")
                for item in result["warnings"]:
                    st.warning(item)
            with st.expander("تقدير استكشافي لفجوة الافتتاح"):
                gap = result["opening_gap"]
                if gap["status"] == "INSUFFICIENT":
                    st.write(gap["message"])
                else:
                    st.write(f"الاتجاه التقديري: **{gap['direction']}**")
                    st.metric("التغير التوضيحي", _fmt_change(gap.get("expected_pct")))
                    st.caption("هذا المكوّن غير معاير إحصائياً. لذلك لا نعرض نطاقه أو قيمة الاحتمال كأنها ثقة أو احتمال نجاح.")

        st.subheader("المدخلات التي يعتمد عليها التقدير")
        input_rows = [
            ("تغير الذهب ليوم واحد", _fmt_change(data.get("gold_change_1d")), "سجل الذهب"),
            ("تغير الذهب خلال 5 جلسات", _fmt_change(data.get("gold_change_5d")), "سجل الذهب"),
            ("تغير الدولار خلال 5 جلسات", _fmt_change(data.get("dxy_change")), str(data_sources.get("dxy", "غير محدد"))),
            ("تغير ناسداك خلال 5 جلسات", _fmt_change(data.get("sp500_change_5d")), str(data_sources.get("nasdaq", "غير محدد"))),
            ("VIX", f"{float(data.get('vix', 20)):.2f}", str(data_sources.get("vix", "غير محدد"))),
            ("تقلب الذهب (10 جلسات)", _fmt_change(data.get("gold_volatility_10d")), "محسوب من سجل الذهب"),
        ]
        input_columns = st.columns(2)
        for index, (label, value, source) in enumerate(input_rows):
            with input_columns[index % 2]:
                st.markdown(f"**{label}: {value}**  \nالمصدر/الحالة: {source}")
        with st.expander("البيانات الخام المستخدمة"):
            st.json(data)

with advanced:
    if expired:
        st.warning("اللقطة الأساسية أقدم من سبعة أيام؛ لن نعرض مؤشرات مشتقة منها بوصفها قراءات حالية.")
    else:
        optional = load_optional_data()
        advanced_data = {**data, **optional}
        snapshot = build_advanced_snapshot(advanced_data)
        st.subheader("مؤشرات سوق إضافية")
        oil_col, btc_col = st.columns(2)
        oil_value = snapshot["oil_change_5d"]
        btc_value = snapshot["btc_change_5d"]
        oil_col.metric("تغير النفط · 5 جلسات", "غير متاح" if oil_value is None else _fmt_change(oil_value))
        btc_col.metric("تغير البيتكوين · 5 جلسات", "غير متاح" if btc_value is None else _fmt_change(btc_value))
        st.caption("هذه المؤشرات سياق إضافي من Yahoo Finance، ولا تدخل في تقدير السعر الأساسي.")
        with st.expander("مؤشرات تعليمية تجريبية وغير معايرة"):
            st.warning("المؤشرات التالية تعتمد جزئياً على مدخلات ثابتة أو افتراضية؛ لا تمثل احتمالات إحصائية أو بيانات اقتصادية مكتملة.")
            a, b, c = st.columns(3)
            a.metric("مؤشر ركود تضخمي تعليمي", f"{snapshot['stagflation_score']:.1f}/100")
            b.metric("مؤشر عدوى رقمية تعليمي", f"{snapshot['crypto_contagion_score']:.1f}/100")
            c.metric("ميل هيكلي تقديري", f"{snapshot['structural_bias']:.1f}/100")
            st.write(advanced_summary(snapshot))
            for note in snapshot["notes"]:
                st.caption(note)

with about:
    st.subheader("حدود النظام ومصادره")
    st.markdown("""
    - سعر الذهب مأخوذ من **GC=F** في Yahoo Finance، وهو عقد آجل مستمر وليس سعر الذهب الفوري XAU/USD.
    - بعض المؤشرات الثانوية قد تستخدم قيمة احتياطية عند فشل المصدر؛ تظهر حالتها في الشريط الجانبي.
    - التقدير الأساسي توضيحي وغير معاير كاحتمال، كما أن أفقه الزمني غير محدد في النموذج.
    - اللقطة التي يتجاوز عمرها سبعة أيام لا تُستخدم لعرض توقع أو رادار على أنهما حاليان.
    - التطبيق لا ينفذ تداولاً أو يرسل بريداً ولا يجمع بيانات شخصية.
    """)
    st.caption("هذا التطبيق منفصل عن صفحة index.html وعن سكربت الاختبار الرجعي gold_x_system.py.")

st.divider()
st.caption("GOLD-X · أداة تعليمية للتحليل فقط. تحقق من المصدر والتوقيت، ولا تتعامل مع التقديرات كأوامر تداول أو ضمان للأداء.")
