# ================================
# Ijarah Risk Scoring App — PRO
# Single-file version: app.py
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import base64
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

# ================================
# CONFIG
# ================================
st.set_page_config(
    page_title="Ijarah Risk Scoring",
    page_icon="⚖️",
    layout="wide"
)

# ================================
# DESIGN
# ================================

PRIMARY = "#0A4E68"
ACCENT = "#00A6A6"
BG = "#F6FAFC"
TEXT = "#0D1B2A"

st.markdown(f"""
<style>

body, .stApp {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Dubai", sans-serif;
}}

h1, h2, h3 {{
    color: {PRIMARY};
}}

.card {{
    background: white;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.06);
}}

.header {{
    background: linear-gradient(90deg,{PRIMARY},{ACCENT});
    border-radius: 8px;
    padding: 14px 22px;
    color: white;
}}

.metric {{
    font-size: 26px;
    font-weight: 700;
    color: {ACCENT};
}}

.footer {{
    text-align:center;
    margin-top:50px;
    opacity:0.7;
    font-size:14px;
}}

</style>
""", unsafe_allow_html=True)

# ================================
# LOGO
# ================================
def load_logo(path="logo.png"):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

logo_data = load_logo()


# ================================
# HEADER
# ================================
c1, c2 = st.columns([7,3])
with c1:
    st.markdown(
        f"""
        <div class="header">
            <h2>⚖️ Ijarah Risk Scoring Application</h2>
            <small>Professional – Financial Risk + Sharia Compliance</small>
        </div>
        """,
        unsafe_allow_html=True
    )
with c2:
    if logo_data:
        st.image(f"data:image/png;base64,{logo_data}", width=120)


# ================================
# MODEL PATHS
# ================================
PD_MODEL = "pd_model.joblib"
LGD_MODEL = "lgd_model.joblib"
REPORT_CSV = "ijarah_reports.csv"


# ================================
# TRAINING
# ================================
def generate_data(n=3000):
    rng = np.random.default_rng(42)
    df = pd.DataFrame()
    df["asset_value"] = rng.normal(300000,90000,n).clip(20000,800000)
    df["lease_months"] = rng.choice([12,24,36,48,60], n)
    df["income"] = rng.normal(9000,3000,n).clip(1500,60000)
    df["debt"] = rng.normal(20000,16000,n).clip(0,150000)
    df["maintenance_pct"] = rng.choice([10,20,30,40,50], n)
    df["age"] = rng.integers(0,15,n)
    df["asset_type"] = rng.choice([0,1,2,3], n)

    base_pd = 0.03 + 0.000002*df["debt"] + 0.0007*df["age"]
    df["pd_event"] = (rng.random(n) < base_pd).astype(int)

    df["lgd"] = np.clip(
        0.2 + 0.02*df["age"] + rng.normal(0,0.05,n), 0.05, 0.95
    )
    return df


def train_models():
    df = generate_data()
    features = ["asset_value","lease_months","income","debt","maintenance_pct","age","asset_type"]

    X = df[features]

    # PD
    y_pd = df["pd_event"]
    Xtr, Xts, ytr, yts = train_test_split(X, y_pd, test_size=0.2)
    clf = RandomForestClassifier(n_estimators=250, max_depth=12)
    clf.fit(Xtr, ytr)
    joblib.dump(clf, PD_MODEL)

    # LGD
    y_lgd = df["lgd"]
    Xtr2, Xts2, ytr2, yts2 = train_test_split(X, y_lgd, test_size=0.2)
    reg = RandomForestRegressor(n_estimators=250, max_depth=14)
    reg.fit(Xtr2, ytr2)
    joblib.dump(reg, LGD_MODEL)


# auto-train if needed
if not os.path.exists(PD_MODEL) or not os.path.exists(LGD_MODEL):
    with st.spinner("⏳ Training models..."):
        train_models()
    st.success("✔ Models trained!")


# load models
model_pd = joblib.load(PD_MODEL)
model_lgd = joblib.load(LGD_MODEL)


# ================================
# TABS
# ================================
tab1, tab2 = st.tabs(["📋 عقد جديد", "📊 Dashboard"])


# ================================
# TAB 1 — NEW CONTRACT
# ================================
with tab1:

    st.subheader("🔧 بيانات العقد")

    # ---- Inputs ---
    c1, c2, c3 = st.columns(3)

    with c1:
        asset_value = st.number_input("💰 قيمة الأصل", value=350000, step=5000)
        income = st.number_input("💵 دخل المستأجر الشهري", value=12000, step=500)
        lease_months = st.selectbox("📅 مدة الإجارة (شهر)", [12,24,36,48,60], index=2)

    with c2:
        age = st.number_input("📆 عمر الأصل", value=1, min_value=0, max_value=30)
        debt = st.number_input("🧾 مديونية المستأجر", value=15000, step=500)
        maintenance_pct = st.slider("🛠 نسبة الصيانة على البنك (%)", 0,100,40)

    with c3:
        asset_type = st.selectbox("🏷️ نوع الأصل", ["🚗 سيارة","🏭 آلة","🏠 عقار","🛠 معدات"])
        guarantee = st.selectbox("🔐 نوع الضمان", ["بدون ضمان","رهن","كفيل","تأمين تكافلي"])

    st.write("---")

    if st.button("🔍 تقييم العقد", type="primary"):

        map_asset_type = {"🚗 سيارة":0,"🏭 آلة":1,"🏠 عقار":2,"🛠 معدات":3}
        at = map_asset_type[asset_type]

        X = pd.DataFrame([{
            "asset_value":asset_value,
            "lease_months":lease_months,
            "income":income,
            "debt":debt,
            "maintenance_pct":maintenance_pct,
            "age":age,
            "asset_type":at
        }])

        pd_prob = model_pd.predict_proba(X)[0][1]
        lgd = model_lgd.predict(X)[0]
        EAD = asset_value * 0.8
        EL = pd_prob * lgd * EAD
        score = float(np.clip(100 - (pd_prob*50 + lgd*30 + (EL/(asset_value+1))*20), 0, 100))

        # ---- Output ----
        st.subheader("📌 النتائج")

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"<div class='card'><div>PD</div><div class='metric'>{pd_prob:.2%}</div></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='card'><div>LGD</div><div class='metric'>{lgd:.2%}</div></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='card'><div>EAD</div><div class='metric'>{EAD:,.0f}</div></div>", unsafe_allow_html=True)
        m4.markdown(f"<div class='card'><div>EL</div><div class='metric'>{EL:,.0f}</div></div>", unsafe_allow_html=True)

        st.success(f"⭐ **Score = {score:.1f} / 100**")

        if score >= 70:
            st.success("✔ العقد منخفض المخاطر — ينصح بالموافقة")
        elif score >= 40:
            st.warning("⚠ متوسط المخاطر — يحتاج مراجعة")
        else:
            st.error("❌ مرتفع المخاطر — لا ينصح بالموافقة")

        # save
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "asset_value":asset_value,
            "lease_months":lease_months,
            "income":income,
            "debt":debt,
            "maintenance_pct":maintenance_pct,
            "age":age,
            "asset_type":asset_type,
            "guarantee":guarantee,
            "pd":pd_prob,
            "lgd":lgd,
            "EAD":EAD,
            "EL":EL,
            "score":score
        }
        if os.path.exists(REPORT_CSV):
            pd.DataFrame([row]).to_csv(REPORT_CSV, mode="a", header=False, index=False)
        else:
            pd.DataFrame([row]).to_csv(REPORT_CSV, index=False)


# ================================
# TAB 2 — DASHBOARD
# ================================
with tab2:
    st.subheader("📊 Dashboard")

    if os.path.exists(REPORT_CSV):
        df = pd.read_csv(REPORT_CSV)

        # KPIs
        k1,k2,k3,k4 = st.columns(4)
        k1.metric("عدد العقود", len(df))
        k2.metric("متوسط Score", f"{df['score'].mean():.1f}")
        k3.metric("متوسط PD", f"{df['pd'].mean():.2%}")
        k4.metric("متوسط LGD", f"{df['lgd'].mean():.2%}")

        st.write("---")

        # Table
        st.dataframe(df.sort_values("timestamp", ascending=False))

        st.write("---")

        # Plot
        st.line_chart(df.set_index("timestamp")["score"])

        st.write("---")

        if st.button("⬇️ تنزيل التقارير CSV"):
            st.download_button(
                "تنزيل الملف",
                df.to_csv(index=False).encode("utf-8"),
                "ijarah_reports.csv",
                "text/csv"
            )
    else:
        st.info("لا توجد بيانات بعد — قيّم عقدًا أولاً.")


# ================================
# FOOTER
# ================================

st.markdown("""
<div class="footer">
© 2025 — Ijarah Risk Scoring App  
نسخة تجريبية — غير معتمدة كإستشارة مالية رسمية
</div>
""", unsafe_allow_html=True)
