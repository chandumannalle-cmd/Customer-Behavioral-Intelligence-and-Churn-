import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Customer Behavioral Intelligence & Churn",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "data/customers.csv"

# Premium visual theme
BRAND = {
    "ink": "#0F172A",
    "muted": "#64748B",
    "primary": "#0F766E",
    "primary_dark": "#115E59",
    "accent": "#B45309",
    "surface": "#FFFFFF",
    "bg": "#F5F7FB",
    "danger": "#DC2626",
    "success": "#059669",
}
PLOTLY_COLORS = ["#0F766E", "#1D4ED8", "#B45309", "#DC2626", "#7C3AED", "#059669", "#0891B2"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PLOTLY_COLORS


def inject_premium_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --ink: #0F172A;
            --muted: #64748B;
            --primary: #0F766E;
            --primary-dark: #115E59;
            --surface: rgba(255,255,255,0.82);
            --surface-solid: #FFFFFF;
            --bg: #EEF3F8;
            --border: rgba(148, 163, 184, 0.22);
            --shadow: 0 20px 45px rgba(15, 23, 42, 0.10);
            --shadow-sm: 0 8px 24px rgba(15, 23, 42, 0.07);
            --radius: 18px;
        }

        html, body, [class*="css"], .stMarkdown, .stText, p, div, label, button, input {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 8% -5%, rgba(20, 184, 166, 0.16), transparent 60%),
                radial-gradient(800px 380px at 92% 0%, rgba(59, 130, 246, 0.14), transparent 58%),
                radial-gradient(700px 300px at 50% 100%, rgba(15, 118, 110, 0.08), transparent 60%),
                linear-gradient(180deg, #F7FAFC 0%, #EDF3F8 100%);
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
            max-width: 1600px;
        }

        /* Hide default Streamlit chrome for a cleaner SaaS feel */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: rgba(247, 250, 252, 0.55);
            backdrop-filter: blur(10px);
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(255,255,255,0.86) 0%, rgba(241,245,249,0.92) 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.20);
            backdrop-filter: blur(10px);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        .sidebar-brand {
            padding: 0.25rem 0 1rem 0;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #E6EAF2;
        }
        .brand-row {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .brand-logo {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, #0F766E 0%, #14B8A6 100%);
            box-shadow: 0 10px 20px rgba(15, 118, 110, 0.28);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: 800;
            font-size: 0.9rem;
            transform: perspective(600px) rotateX(8deg) rotateY(-8deg);
        }
        .sidebar-brand-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: var(--ink);
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }
        .sidebar-brand-sub {
            font-size: 0.72rem;
            color: var(--muted);
            margin-top: 0.2rem;
        }
        .sidebar-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            margin-top: 0.85rem;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            font-size: 0.68rem;
            font-weight: 700;
        }

        /* Hero */
        .hero {
            background: linear-gradient(135deg, #0B1F33 0%, #113B4A 38%, #0F766E 100%);
            color: #FFFFFF;
            padding: 1.8rem 2rem;
            border-radius: 26px;
            box-shadow: 0 25px 60px rgba(11, 31, 51, 0.28);
            margin-bottom: 1.1rem;
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.10);
            transform: perspective(1200px) rotateX(0.5deg);
        }
        .hero:before {
            content: "";
            position: absolute;
            top: -120px;
            right: -60px;
            width: 360px;
            height: 360px;
            border-radius: 50%;
            background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.24), rgba(255,255,255,0.0) 70%);
            pointer-events: none;
        }
        .hero:after {
            content: "";
            position: absolute;
            bottom: -140px;
            left: 18%;
            width: 340px;
            height: 340px;
            border-radius: 50%;
            background: radial-gradient(circle at 30% 30%, rgba(94, 234, 212, 0.22), rgba(255,255,255,0.0) 72%);
            pointer-events: none;
        }
        .hero-grid {
            position: absolute;
            inset: 0;
            background-image: linear-gradient(rgba(255,255,255,0.04) 1px, transparent 1px),
                              linear-gradient(90deg, rgba(255,255,255,0.04) 1px, transparent 1px);
            background-size: 28px 28px;
            mask-image: radial-gradient(circle at 70% 30%, black 0%, transparent 75%);
            pointer-events: none;
        }
        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 0.38rem 0.8rem;
            background: rgba(255,255,255,0.10);
            border: 1px solid rgba(255,255,255,0.16);
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #D9FBF6;
            margin-bottom: 0.9rem;
            backdrop-filter: blur(6px);
        }
        .hero h1 {
            margin: 0;
            font-size: 2.15rem;
            line-height: 1.15;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: #FFFFFF;
        }
        .hero p {
            margin: 0.7rem 0 0 0;
            font-size: 0.98rem;
            line-height: 1.7;
            color: rgba(236, 253, 250, 0.88);
            max-width: 920px;
        }
        .hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem 1.1rem;
            margin-top: 1.15rem;
            font-size: 0.77rem;
            color: rgba(236, 253, 250, 0.84);
        }
        .hero-meta span {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.3rem 0.6rem;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 999px;
        }
        .meta-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #5EEAD4;
            display: inline-block;
            box-shadow: 0 0 0 3px rgba(94, 234, 212, 0.12);
        }

        /* KPI cards */
        .kpi-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.92) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            padding: 1rem 1rem 0.95rem 1rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.06), 0 1px 0 rgba(255,255,255,0.8) inset;
            min-height: 118px;
            position: relative;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
            transform: perspective(900px) translateZ(0);
            backdrop-filter: blur(8px);
        }
        .kpi-card:hover {
            transform: perspective(900px) translateY(-4px) rotateX(2deg);
            box-shadow: 0 18px 35px rgba(15, 23, 42, 0.10), 0 1px 0 rgba(255,255,255,0.9) inset;
            border-color: rgba(15, 118, 110, 0.20);
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.45rem;
            line-height: 1.35;
            padding-right: 0.5rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--ink);
            line-height: 1.1;
            letter-spacing: -0.03em;
        }
        .kpi-note {
            margin-top: 0.55rem;
            font-size: 0.71rem;
            color: #7B8794;
            line-height: 1.45;
            min-height: 1.0rem;
        }
        .kpi-accent {
            position: absolute;
            top: 14px;
            right: 14px;
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }

        /* Section styling */
        .section-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: var(--ink);
            margin: 0.1rem 0 0.15rem 0;
            letter-spacing: -0.02em;
        }
        .section-sub {
            font-size: 0.86rem;
            color: var(--muted);
            margin-bottom: 0.75rem;
        }
        .panel {
            background: rgba(255,255,255,0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 20px;
            padding: 1rem 1rem 0.5rem 1rem;
            box-shadow: var(--shadow-sm);
            backdrop-filter: blur(10px);
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255,255,255,0.72);
            padding: 0.45rem;
            border-radius: 16px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 8px 20px rgba(15,23,42,0.04);
            backdrop-filter: blur(8px);
        }
        .stTabs [data-baseweb="tab"] {
            height: 44px;
            border-radius: 12px;
            padding: 0 16px;
            font-weight: 700;
            color: #475569;
            background: transparent;
            transition: all 0.15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(15, 118, 110, 0.05);
            color: #0F766E;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%) !important;
            color: #0F766E !important;
            box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06);
        }
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

        /* Inputs */
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
            border-radius: 12px;
            border-color: #DCE6EF;
            background: rgba(255,255,255,0.85);
        }
        .stDownloadButton button, .stButton button {
            border-radius: 12px;
            font-weight: 700;
            border: 1px solid #D7E2EA;
            min-height: 42px;
            transition: all 0.15s ease;
        }
        .stDownloadButton button {
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            color: #0F5F5A;
            box-shadow: 0 4px 10px rgba(15,23,42,0.04);
        }
        .stDownloadButton button:hover {
            border-color: #0F766E;
            color: #0F766E;
            transform: translateY(-1px);
        }

        /* Dataframes and containers */
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 8px 20px rgba(15,23,42,0.04);
            background: rgba(255,255,255,0.75);
        }
        div[data-testid="stPlotlyChart"] {
            background: linear-gradient(180deg, rgba(255,255,255,0.92) 0%, rgba(248,250,252,0.88) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 20px;
            padding: 0.4rem;
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.06);
            backdrop-filter: blur(8px);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        div[data-testid="stPlotlyChart"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 38px rgba(15, 23, 42, 0.09);
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            padding: 1rem;
            border-radius: 14px;
            border: 1px solid #E8EDF3;
        }

        /* General text */
        h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
        .small-muted { color: var(--muted); font-size: 0.85rem; }

        /* Alerts */
        div[data-testid="stAlert"] { border-radius: 14px; }

        /* Smooth scrolling */
        html { scroll-behavior: smooth; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ensure expected columns exist with safe defaults
    defaults = {
        "churned": 0,
        "monthly_revenue": 0.0,
        "tenure_months": 0,
        "sessions_last_30d": 0,
        "days_since_last_login": 0,
        "feature_adoption_score": 0,
        "support_tickets_90d": 0,
        "payment_failures_6m": 0,
        "csat_score": 0,
        "nps_score": 0,
        "competitor_offer_seen": 0,
        "competitor_mentions": 0,
        "price_sensitivity": 0.0,
        "churn_reason": "Not Churned",
        "plan": "Unknown",
        "region": "Unknown",
        "acquisition_channel": "Unknown",
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    # Types
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").fillna(0).astype(int)
    if "monthly_fee" in df.columns and "monthly_revenue" not in df.columns:
        df["monthly_revenue"] = pd.to_numeric(df["monthly_fee"], errors="coerce").fillna(0)
    df["monthly_revenue"] = pd.to_numeric(df["monthly_revenue"], errors="coerce").fillna(0.0)
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce").fillna(0)

    # Derived fields
    df["status"] = np.where(df["churned"] == 1, "Churned", "Active")
    df["tenure_bucket"] = pd.cut(
        df["tenure_months"],
        bins=[-1, 3, 6, 12, 24, 60, np.inf],
        labels=["0-3m", "4-6m", "7-12m", "13-24m", "25-60m", "60m+"],
    ).astype(str)

    # Engagement score (simple composite for display)
    # Normalize components defensively
    def minmax(series):
        s = pd.to_numeric(series, errors="coerce").fillna(0)
        rng = s.max() - s.min()
        if rng == 0:
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - s.min()) / rng

    sess = minmax(df.get("sessions_last_30d", 0))
    feat = minmax(df.get("feature_adoption_score", 0))
    recency_inv = 1 - minmax(df.get("days_since_last_login", 0))
    tx = minmax(df.get("monthly_transactions", 0))
    df["engagement_score"] = (0.35 * sess + 0.3 * feat + 0.2 * recency_inv + 0.15 * tx) * 100
    df["engagement_score"] = df["engagement_score"].round(1)

    # Risk label (heuristic, complements model)
    risk_points = (
        (pd.to_numeric(df.get("days_since_last_login", 0), errors="coerce").fillna(0) > 21).astype(int)
        + (pd.to_numeric(df.get("sessions_last_30d", 0), errors="coerce").fillna(0) < 5).astype(int)
        + (pd.to_numeric(df.get("support_tickets_90d", 0), errors="coerce").fillna(0) >= 3).astype(int)
        + (pd.to_numeric(df.get("payment_failures_6m", 0), errors="coerce").fillna(0) >= 2).astype(int)
        + (pd.to_numeric(df.get("csat_score", 100), errors="coerce").fillna(100) < 60).astype(int)
        + (pd.to_numeric(df.get("competitor_offer_seen", 0), errors="coerce").fillna(0) == 1).astype(int)
        + (pd.to_numeric(df.get("competitor_mentions", 0), errors="coerce").fillna(0) == 1).astype(int)
        + (pd.to_numeric(df.get("price_sensitivity", 0), errors="coerce").fillna(0) > 0.65).astype(int)
    )
    df["risk_points"] = risk_points
    df["risk_segment"] = pd.cut(risk_points, bins=[-1, 1, 3, 10], labels=["Low", "Medium", "High"]).astype(str)
    return df


def format_pct(value: float) -> str:
    if pd.isna(value):
        return "0.0%"
    return f"{value * 100:.1f}%"


def format_currency(value: float) -> str:
    if pd.isna(value):
        return "$0"
    return f"${value:,.0f}"


def kpi_card(label: str, value: str, note: str = "", accent: str = BRAND["primary"]):
    safe_note = (note or "").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-accent" style="background:{accent}; box-shadow: 0 0 0 4px {accent}1A;"></div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{safe_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def style_fig(fig, title: str = None, height: int = 390):
    fig.update_layout(
        title=dict(text=title or fig.layout.title.text, x=0.01, xanchor="left", font=dict(size=16, color=BRAND["ink"], family="Inter, sans-serif")),
        font=dict(family="Inter, sans-serif", color=BRAND["ink"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=58, b=20),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text="", bgcolor="rgba(255,255,255,0)"),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter, sans-serif", bordercolor="#E2E8F0"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE5EE", tickfont=dict(color="#475569"), title_font=dict(color="#475569"))
    fig.update_yaxes(showgrid=True, gridcolor="#EAF0F5", linecolor="#DCE5EE", tickfont=dict(color="#475569"), title_font=dict(color="#475569"), zeroline=False)
    return fig


def style_3d_fig(fig, title: str = None, height: int = 520):
    fig = style_fig(fig, title=title, height=height)
    fig.update_layout(
        margin=dict(l=10, r=10, t=58, b=10),
        scene=dict(
            bgcolor="rgba(248,250,252,0.0)",
            xaxis=dict(backgroundcolor="rgba(241,245,249,0.7)", gridcolor="#DCE5EE", zerolinecolor="#DCE5EE", showbackground=True, title_font=dict(color="#475569")),
            yaxis=dict(backgroundcolor="rgba(241,245,249,0.7)", gridcolor="#DCE5EE", zerolinecolor="#DCE5EE", showbackground=True, title_font=dict(color="#475569")),
            zaxis=dict(backgroundcolor="rgba(241,245,249,0.7)", gridcolor="#DCE5EE", zerolinecolor="#DCE5EE", showbackground=True, title_font=dict(color="#475569")),
            camera=dict(eye=dict(x=1.7, y=1.5, z=1.15)),
        ),
    )
    return fig


@st.cache_resource(show_spinner=False)
def train_risk_model(df: pd.DataFrame):
    # Train a simple interpretable model for churn risk / driver importance.
    feature_cols_num = [
        "tenure_months",
        "monthly_fee",
        "sessions_last_30d",
        "avg_session_minutes",
        "days_since_last_login",
        "feature_adoption_score",
        "monthly_transactions",
        "avg_order_value",
        "support_tickets_90d",
        "avg_resolution_hours",
        "payment_failures_6m",
        "discount_used",
        "price_sensitivity",
        "nps_score",
        "csat_score",
        "competitor_offer_seen",
        "competitor_mentions",
        "web_visits_competitor_30d",
        "engagement_score",
    ]
    feature_cols_cat = ["plan", "region", "acquisition_channel"]

    available_num = [c for c in feature_cols_num if c in df.columns]
    available_cat = [c for c in feature_cols_cat if c in df.columns]
    if "churned" not in df.columns or (len(available_num) + len(available_cat)) == 0:
        return None, [], []

    model_df = df[available_num + available_cat + ["churned"]].copy()
    for c in available_num:
        model_df[c] = pd.to_numeric(model_df[c], errors="coerce")
    model_df = model_df.dropna()
    if model_df.empty or model_df["churned"].nunique() < 2:
        return None, available_num, available_cat

    X = model_df[available_num + available_cat]
    y = model_df["churned"].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), available_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), available_cat),
        ]
    )
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X, y)
    return pipe, available_num, available_cat


def get_driver_importance(pipe: Pipeline, num_cols, cat_cols) -> pd.DataFrame:
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    feature_names = []
    feature_names.extend(num_cols)
    if cat_cols:
        ohe = prep.named_transformers_["cat"]
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names.extend(cat_names)
    coefs = clf.coef_[0]
    imp = pd.DataFrame({"feature": feature_names, "coefficient": coefs})
    imp["abs_impact"] = imp["coefficient"].abs()
    imp["direction"] = np.where(imp["coefficient"] >= 0, "Increases churn risk", "Decreases churn risk")
    return imp.sort_values("abs_impact", ascending=False)


def add_risk_scores(df: pd.DataFrame, pipe: Pipeline, num_cols, cat_cols) -> pd.DataFrame:
    if pipe is None:
        out = df.copy()
        out["churn_risk_score"] = np.nan
        return out
    X = df[num_cols + cat_cols].copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    # Fill missing for scoring
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].fillna("Unknown")
    probs = pipe.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_risk_score"] = (probs * 100).round(1)
    return out


# -------------------- UI --------------------
inject_premium_css()

# Data source
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-row">
                <div class="brand-logo">CI</div>
                <div>
                    <div class="sidebar-brand-title">ChurnIQ</div>
                    <div class="sidebar-brand-sub">Customer Intelligence Platform</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Data source**")
    uploaded = st.file_uploader("Upload customer CSV (optional)", type=["csv"], label_visibility="collapsed")
    st.caption("Default dataset: `data/customers.csv`")

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        data_source_label = "Uploaded file"
    else:
        try:
            raw_df = load_data(DATA_PATH)
            data_source_label = "data/customers.csv"
        except Exception as e:
            st.error(f"Could not load default data ({DATA_PATH}). Upload a CSV or generate sample data. Error: {e}")
            st.stop()

df = prepare_data(raw_df)

# Filters
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-pill"><span class="meta-dot"></span>Workspace live</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Filters**")
    plan_options = sorted([p for p in df["plan"].dropna().unique().tolist()])
    region_options = sorted([r for r in df["region"].dropna().unique().tolist()])
    channel_options = sorted([c for c in df["acquisition_channel"].dropna().unique().tolist()])
    status_options = ["Active", "Churned"]

    if st.button("Reset filters", use_container_width=True):
        for k in ["f_plans", "f_regions", "f_channels", "f_status", "f_tenure"]:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    sel_plans = st.multiselect("Plan", plan_options, default=plan_options, key="f_plans")
    sel_regions = st.multiselect("Region", region_options, default=region_options, key="f_regions")
    sel_channels = st.multiselect("Acquisition channel", channel_options, default=channel_options, key="f_channels")
    sel_status = st.multiselect("Status", status_options, default=status_options, key="f_status")

    tenure_min, tenure_max = int(df["tenure_months"].min()), int(df["tenure_months"].max())
    sel_tenure = st.slider("Tenure (months)", min_value=tenure_min, max_value=tenure_max, value=(tenure_min, tenure_max), key="f_tenure")

    st.divider()
    st.markdown("**Workspace**")
    st.caption(f"Source: {data_source_label}")
    st.caption(f"Records loaded: {len(df):,}")
    st.caption("Tip: use filters to drill into segments, then export at-risk customers from the action queue.")

f = df.copy()
if sel_plans:
    f = f[f["plan"].isin(sel_plans)]
if sel_regions:
    f = f[f["region"].isin(sel_regions)]
if sel_channels:
    f = f[f["acquisition_channel"].isin(sel_channels)]
if sel_status:
    f = f[f["status"].isin(sel_status)]
f = f[(f["tenure_months"] >= sel_tenure[0]) & (f["tenure_months"] <= sel_tenure[1])]

if f.empty:
    st.warning("No data matches the selected filters. Adjust filters in the sidebar.")
    st.stop()

# Model for risk scoring (trained on full loaded data for stability)
model, num_cols, cat_cols = train_risk_model(df)
df_scored = add_risk_scores(df, model, num_cols, cat_cols)
f_scored = df_scored.loc[f.index].copy()

# KPIs
total_customers = len(f_scored)
churned_customers = int(f_scored["churned"].sum())
active_customers = total_customers - churned_customers
churn_rate = (churned_customers / total_customers) if total_customers else 0
retention_rate = 1 - churn_rate
avg_engagement = f_scored["engagement_score"].mean()
monthly_revenue_total = f_scored["monthly_revenue"].sum()
# Revenue at risk: churned revenue + active customers with high risk
high_risk_active = f_scored[(f_scored["churned"] == 0) & (f_scored["risk_segment"] == "High")]
revenue_at_risk = f_scored.loc[f_scored["churned"] == 1, "monthly_revenue"].sum() + high_risk_active["monthly_revenue"].sum()
at_risk_count = int((f_scored["risk_segment"].isin(["Medium", "High"]) & (f_scored["churned"] == 0)).sum())

# Hero header
st.markdown(
    f"""
    <div class="hero">
        <div class="hero-grid"></div>
        <div class="hero-badge"><span class="meta-dot"></span>Live Customer Intelligence Platform</div>
        <h1>Customer Behavior & Churn Command Center</h1>
        <p>Monitor usage patterns, detect churn and brand-switch signals, and prioritize retention actions with a premium, real-time decision workspace.</p>
        <div class="hero-meta">
            <span><span class="meta-dot"></span>Source: {data_source_label}</span>
            <span><span class="meta-dot"></span>{total_customers:,} customers in view</span>
            <span><span class="meta-dot"></span>{active_customers:,} active / {churned_customers:,} churned</span>
            <span><span class="meta-dot"></span>{format_currency(monthly_revenue_total)} monthly revenue tracked</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header("Performance Snapshot", "Key indicators for the currently selected customer segment.")
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    kpi_card("Customers", f"{total_customers:,}", "In current filter selection", BRAND["primary"])
with k2:
    kpi_card("Churn rate", format_pct(churn_rate), "Churned / total customers", BRAND["danger"])
with k3:
    kpi_card("Retention rate", format_pct(retention_rate), "Active / total customers", BRAND["success"])
with k4:
    kpi_card("At-risk active", f"{at_risk_count:,}", "Active customers flagged medium/high risk", BRAND["accent"])
with k5:
    kpi_card("Revenue at risk", format_currency(revenue_at_risk), "Churned + high-risk active MRR", "#B91C1C")
with k6:
    kpi_card("Avg engagement", f"{avg_engagement:.1f}/100", "Usage, recency, adoption, transactions", "#1D4ED8")

st.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)

# Tabs
tab_overview, tab_usage, tab_churn, tab_risk, tab_insights = st.tabs(
    ["Overview", "Usage Behavior", "Churn & Switching Drivers", "At-Risk Customers", "Insights & Actions"]
)

# -------------------- Overview --------------------
with tab_overview:
    section_header("Executive Overview", "A real-time view of churn, revenue exposure, and customer health across segments.")

    c1, c2 = st.columns((1.35, 1))
    with c1:
        segment_by = st.selectbox("Segment by", ["plan", "region", "acquisition_channel", "tenure_bucket"], index=0, key="ov_segment")
        seg = (
            f_scored.groupby(segment_by, dropna=False)
            .agg(
                customers=("customer_id", "count") if "customer_id" in f_scored.columns else ("churned", "size"),
                churned=("churned", "sum"),
                monthly_revenue=("monthly_revenue", "sum"),
                avg_engagement=("engagement_score", "mean"),
            )
            .reset_index()
        )
        seg["churn_rate"] = seg["churned"] / seg["customers"].replace(0, np.nan)
        seg = seg.sort_values(["churn_rate", "customers"], ascending=[False, False])

        fig = px.bar(
            seg,
            x=segment_by,
            y="churn_rate",
            color="churn_rate",
            color_continuous_scale=[[0, "#CCFBF1"], [0.45, "#FDE68A"], [1, "#DC2626"]],
            text=seg["churn_rate"].map(format_pct),
            custom_data=["customers", "churned", "monthly_revenue", "avg_engagement"],
            title=f"Churn rate by {segment_by.replace('_', ' ')}",
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Churn rate: %{y:.1%}<br>Customers: %{customdata[0]:,}<br>Churned: %{customdata[1]:,}<br>Revenue: $%{customdata[2]:,.0f}<br>Avg engagement: %{customdata[3]:.1f}<extra></extra>",
            marker_line_color="rgba(255,255,255,0.6)",
            marker_line_width=1,
        )
        fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False, xaxis_title=None, yaxis_title="Churn rate")
        st.plotly_chart(style_fig(fig, height=410), use_container_width=True)

    with c2:
        mix = f_scored["status"].value_counts().reindex(["Active", "Churned"]).fillna(0).reset_index()
        mix.columns = ["status", "count"]
        fig_mix = px.pie(
            mix, names="status", values="count", hole=0.68,
            color="status",
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            title="Customer portfolio mix",
        )
        fig_mix.update_traces(textinfo="percent+label", textfont_size=13, pull=[0.02, 0.02],
                              hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>")
        fig_mix.add_annotation(text=f"<b>{total_customers:,}</b><br><span style='font-size:12px;color:#64748B'>customers</span>", x=0.5, y=0.5, showarrow=False, font=dict(size=20, color="#0F172A"))
        st.plotly_chart(style_fig(fig_mix, height=410), use_container_width=True)

    st.markdown("")
    d1, d2 = st.columns((1, 1))
    with d1:
        rev = f_scored.groupby("status", as_index=False)["monthly_revenue"].sum()
        fig_rev = px.bar(
            rev, x="status", y="monthly_revenue", color="status",
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            title="Monthly revenue by customer status",
            text="monthly_revenue",
        )
        fig_rev.update_traces(texttemplate="$%{text:,.0f}", textposition="outside", cliponaxis=False)
        fig_rev.update_layout(xaxis_title=None, yaxis_title="Monthly revenue (USD)", showlegend=False)
        st.plotly_chart(style_fig(fig_rev, height=360), use_container_width=True)

    with d2:
        risk_mix = (
            f_scored.assign(risk_bucket=np.where(f_scored["churned"] == 1, "Churned", f_scored["risk_segment"]))
            .groupby("risk_bucket", as_index=False)
            .agg(customers=("churned", "size"), revenue=("monthly_revenue", "sum"))
        )
        order = ["High", "Medium", "Low", "Churned"]
        risk_mix["risk_bucket"] = pd.Categorical(risk_mix["risk_bucket"], categories=order, ordered=True)
        risk_mix = risk_mix.sort_values("risk_bucket")
        fig_risk_mix = px.bar(
            risk_mix, x="risk_bucket", y="customers", color="risk_bucket",
            color_discrete_map={"High": "#DC2626", "Medium": "#D97706", "Low": "#0F766E", "Churned": "#64748B"},
            title="Customer distribution by risk state",
            text="customers",
            custom_data=["revenue"],
        )
        fig_risk_mix.update_traces(textposition="outside", cliponaxis=False,
                                   hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<br>Revenue: $%{customdata[0]:,.0f}<extra></extra>")
        fig_risk_mix.update_layout(xaxis_title=None, yaxis_title="Customers", showlegend=False)
        st.plotly_chart(style_fig(fig_risk_mix, height=360), use_container_width=True)

    section_header("Lifecycle Health", "How engagement and churn evolve across tenure stages.")
    tenure_seg = (
        f_scored.groupby("tenure_bucket", as_index=False)
        .agg(customers=("churned", "size"),
             churn_rate=("churned", "mean"),
             avg_engagement=("engagement_score", "mean"),
             avg_sessions=("sessions_last_30d", "mean") if "sessions_last_30d" in f_scored.columns else ("churned", "size"))
    )
    bucket_order = ["0-3m", "4-6m", "7-12m", "13-24m", "25-60m", "60m+"]
    tenure_seg["tenure_bucket"] = pd.Categorical(tenure_seg["tenure_bucket"], categories=bucket_order, ordered=True)
    tenure_seg = tenure_seg.sort_values("tenure_bucket")

    fig_t = go.Figure()
    fig_t.add_bar(x=tenure_seg["tenure_bucket"], y=tenure_seg["churn_rate"], name="Churn rate", yaxis="y1",
                  marker_color="#EF4444", opacity=0.82, marker_line_color="rgba(255,255,255,0.6)", marker_line_width=1,
                  hovertemplate="<b>%{x}</b><br>Churn rate: %{y:.1%}<extra></extra>")
    fig_t.add_trace(go.Scatter(x=tenure_seg["tenure_bucket"], y=tenure_seg["avg_engagement"], name="Avg engagement score", yaxis="y2",
                               mode="lines+markers", line=dict(color="#0F766E", width=3), marker=dict(size=8, color="#0F766E", line=dict(color="white", width=1.5)),
                               hovertemplate="<b>%{x}</b><br>Avg engagement: %{y:.1f}<extra></extra>"))
    fig_t.update_layout(
        title="Churn rate and engagement by tenure bucket",
        xaxis=dict(title="Tenure bucket"),
        yaxis=dict(title="Churn rate", tickformat=".0%"),
        yaxis2=dict(title="Avg engagement score", overlaying="y", side="right", range=[0, 100]),
    )
    st.plotly_chart(style_fig(fig_t, height=400), use_container_width=True)

    # 3D segment surface
    section_header("3D Segment Landscape", "Interactive 3D view of churn rate across plan and tenure segments (rotate/zoom).")
    seg3 = (
        f_scored.groupby(["plan", "tenure_bucket"], as_index=False)
        .agg(churn_rate=("churned", "mean"), customers=("churned", "size"), revenue=("monthly_revenue", "sum"))
    )
    seg3["tenure_bucket"] = pd.Categorical(seg3["tenure_bucket"], categories=bucket_order, ordered=True)
    seg3 = seg3.sort_values(["plan", "tenure_bucket"])
    if not seg3.empty:
        # Pivot for surface
        plans = sorted(seg3["plan"].astype(str).unique().tolist())
        tenures = [b for b in bucket_order if b in seg3["tenure_bucket"].astype(str).unique().tolist()]
        z = []
        for p in plans:
            row = []
            for t in tenures:
                match = seg3[(seg3["plan"].astype(str) == p) & (seg3["tenure_bucket"].astype(str) == t)]
                row.append(float(match["churn_rate"].iloc[0]) * 100 if not match.empty else 0.0)
            z.append(row)
        fig_surf = go.Figure(data=[go.Surface(
            z=z,
            x=tenures,
            y=plans,
            colorscale=[[0, "#CCFBF1"], [0.35, "#99F6E4"], [0.6, "#FDE68A"], [1, "#DC2626"]],
            colorbar=dict(title="Churn %", thickness=14, len=0.7),
            hovertemplate="Plan: %{y}<br>Tenure: %{x}<br>Churn rate: %{z:.1f}%<extra></extra>",
        )])
        fig_surf = style_3d_fig(fig_surf, title="3D churn landscape by plan and tenure", height=540)
        fig_surf.update_layout(scene=dict(
            xaxis_title="Tenure bucket",
            yaxis_title="Plan",
            zaxis_title="Churn rate (%)",
            camera=dict(eye=dict(x=1.7, y=-1.6, z=1.1)),
        ))
        st.plotly_chart(fig_surf, use_container_width=True)

# -------------------- Usage Behavior --------------------
with tab_usage:
    section_header("Usage & Engagement Intelligence", "Understand how behavior differs between retained and churned customers, and spot disengagement early.")

    metric_options = [
        ("sessions_last_30d", "Sessions (last 30 days)"),
        ("avg_session_minutes", "Avg session minutes"),
        ("days_since_last_login", "Days since last login"),
        ("feature_adoption_score", "Feature adoption score"),
        ("monthly_transactions", "Monthly transactions"),
        ("avg_order_value", "Avg order value"),
        ("engagement_score", "Engagement score (composite)"),
        ("total_spend_last_6m", "Total spend (last 6 months)"),
    ]
    metric_options = [(k, label) for k, label in metric_options if k in f_scored.columns]
    metric_key, metric_label = st.selectbox("Behavior metric", metric_options, format_func=lambda x: x[1], index=0)

    left, right = st.columns(2)
    with left:
        fig_box = px.box(
            f_scored,
            x="status",
            y=metric_key,
            color="status",
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            points="outliers",
            title=f"{metric_label} by customer status",
        )
        fig_box.update_layout(xaxis_title=None, yaxis_title=metric_label)
        st.plotly_chart(style_fig(fig_box, height=400), use_container_width=True)

    with right:
        fig_hist = px.histogram(
            f_scored,
            x=metric_key,
            color="status",
            barmode="overlay",
            nbins=40,
            opacity=0.62,
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            title=f"Distribution: {metric_label}",
        )
        fig_hist.update_layout(yaxis_title="Customers", xaxis_title=metric_label)
        st.plotly_chart(style_fig(fig_hist, height=400), use_container_width=True)

    section_header("3D Engagement Landscape", "Interactive 3D view of usage, recency, and risk. Rotate to explore where churn clusters form.")
    required_3d = {"sessions_last_30d", "days_since_last_login"}.issubset(set(f_scored.columns))
    if required_3d:
        sample = f_scored.copy()
        if len(sample) > 2500:
            sample = sample.sample(2500, random_state=42)
        z_col = "churn_risk_score" if "churn_risk_score" in sample.columns and sample["churn_risk_score"].notna().any() else "engagement_score"
        z_label = "Churn risk score" if z_col == "churn_risk_score" else "Engagement score"
        fig_3d = px.scatter_3d(
            sample,
            x="sessions_last_30d",
            y="days_since_last_login",
            z=z_col,
            color="status",
            size="monthly_revenue" if "monthly_revenue" in sample.columns else None,
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            hover_data=["customer_id", "plan", "region", "engagement_score", "churn_risk_score"] if "customer_id" in sample.columns else ["plan", "region", "engagement_score"],
            opacity=0.72,
            title="3D customer behavior map (sessions x recency x risk)",
        )
        fig_3d.update_traces(marker=dict(line=dict(width=0.2, color="rgba(255,255,255,0.35)")))
        fig_3d = style_3d_fig(fig_3d, height=560)
        fig_3d.update_layout(scene=dict(
            xaxis_title="Sessions (30d)",
            yaxis_title="Days since last login",
            zaxis_title=z_label,
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.05)),
        ))
        st.plotly_chart(fig_3d, use_container_width=True)
    else:
        st.info("Need `sessions_last_30d` and `days_since_last_login` columns for the 3D view.")

    section_header("Behavior Summary by Segment", "Compare engagement and churn metrics across plans, regions, channels, or risk groups.")
    seg_dim = st.selectbox("Summarize by", ["plan", "region", "acquisition_channel", "risk_segment"], key="usage_seg")
    agg_cols = {
        "customers": ("churned", "size"),
        "churn_rate": ("churned", "mean"),
        "avg_engagement": ("engagement_score", "mean"),
        "avg_sessions_30d": ("sessions_last_30d", "mean") if "sessions_last_30d" in f_scored.columns else ("churned", "size"),
        "avg_days_since_login": ("days_since_last_login", "mean") if "days_since_last_login" in f_scored.columns else ("churned", "size"),
        "avg_csat": ("csat_score", "mean") if "csat_score" in f_scored.columns else ("churned", "size"),
        "avg_monthly_revenue": ("monthly_revenue", "mean"),
    }
    summary = f_scored.groupby(seg_dim, as_index=False).agg(**agg_cols)
    summary = summary.sort_values(["churn_rate", "customers"], ascending=[False, False])
    display_summary = summary.copy()
    display_summary["churn_rate"] = (display_summary["churn_rate"] * 100).round(1).astype(str) + "%"
    for col in ["avg_engagement", "avg_sessions_30d", "avg_days_since_login", "avg_csat", "avg_monthly_revenue"]:
        if col in display_summary.columns:
            display_summary[col] = pd.to_numeric(display_summary[col], errors="coerce").round(2)
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

# -------------------- Churn & Switching Drivers --------------------
with tab_churn:
    section_header("Churn & Brand-Switch Drivers", "See why customers leave and which behavioral signals indicate switching risk.")

    c1, c2 = st.columns(2)
    with c1:
        reason_df = f_scored[f_scored["churned"] == 1].copy()
        if reason_df.empty:
            st.info("No churned customers in the current selection.")
        else:
            reasons = reason_df["churn_reason"].fillna("Unknown").value_counts().reset_index()
            reasons.columns = ["churn_reason", "count"]
            reasons["share"] = reasons["count"] / reasons["count"].sum()
            fig_reason = px.bar(
                reasons,
                x="count",
                y="churn_reason",
                orientation="h",
                color="count",
                color_continuous_scale=[[0, "#FEE2E2"], [1, "#B91C1C"]],
                title="Primary churn / switching reasons (churned customers)",
                custom_data=["share"],
            )
            fig_reason.update_traces(
                texttemplate="%{x:,}  (%{customdata[0]:.1%})",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Customers: %{x:,}<br>Share: %{customdata[0]:.1%}<extra></extra>",
            )
            fig_reason.update_layout(yaxis_title=None, xaxis_title="Churned customers", coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_reason, height=420), use_container_width=True)

    with c2:
        signal_cols = [
            ("competitor_offer_seen", "Competitor offer seen (%)"),
            ("competitor_mentions", "Competitor mentions (%)"),
            ("payment_failures_6m", "Avg payment failures (6m)"),
            ("support_tickets_90d", "Avg support tickets (90d)"),
            ("price_sensitivity", "Avg price sensitivity (0-1)"),
            ("days_since_last_login", "Avg days since last login"),
            ("csat_score", "Avg CSAT"),
            ("nps_score", "Avg NPS"),
        ]
        rows = []
        for col, label in signal_cols:
            if col not in f_scored.columns:
                continue
            for status_name in ["Active", "Churned"]:
                subset = f_scored[f_scored["status"] == status_name]
                if subset.empty:
                    val = np.nan
                elif col in ["competitor_offer_seen", "competitor_mentions"]:
                    val = subset[col].mean() * 100
                else:
                    val = pd.to_numeric(subset[col], errors="coerce").mean()
                rows.append({"signal": label, "status": status_name, "value": val})
        sig_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["signal", "status", "value"])

        if not sig_df.empty:
            pct_df = sig_df[sig_df["signal"].isin({"Competitor offer seen (%)", "Competitor mentions (%)"})]
            if not pct_df.empty:
                fig_sig = px.bar(
                    pct_df,
                    x="signal",
                    y="value",
                    color="status",
                    barmode="group",
                    color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
                    title="Competitor pressure signals",
                    text_auto=".1f",
                )
                fig_sig.update_layout(xaxis_title=None, yaxis_title="% of customers")
                st.plotly_chart(style_fig(fig_sig, height=420), use_container_width=True)
            else:
                st.info("No competitor signal columns available.")
        else:
            st.info("No signal columns available.")

    # 3D driver landscape
    section_header("3D Driver Landscape", "A 3D view showing how competitor pressure, price sensitivity, and experience relate to churn.")
    need_cols = {"price_sensitivity", "csat_score", "churn_risk_score"}
    if need_cols.issubset(set(f_scored.columns)):
        s3 = f_scored.copy()
        if len(s3) > 2000:
            s3 = s3.sample(2000, random_state=42)
        # Build a composite competitor pressure axis
        s3["competitor_pressure"] = (
            pd.to_numeric(s3.get("competitor_offer_seen", 0), errors="coerce").fillna(0) * 50
            + pd.to_numeric(s3.get("competitor_mentions", 0), errors="coerce").fillna(0) * 30
            + pd.to_numeric(s3.get("web_visits_competitor_30d", 0), errors="coerce").fillna(0) * 5
        ).clip(0, 100)
        fig_3d_drv = px.scatter_3d(
            s3,
            x="price_sensitivity",
            y="competitor_pressure",
            z="churn_risk_score",
            color="status",
            symbol="status",
            color_discrete_map={"Active": "#0F766E", "Churned": "#DC2626"},
            hover_data=["customer_id", "plan", "csat_score", "support_tickets_90d", "churn_reason"] if "customer_id" in s3.columns else ["plan", "csat_score"],
            opacity=0.7,
            title="3D risk landscape (price sensitivity x competitor pressure x churn risk)",
        )
        fig_3d_drv = style_3d_fig(fig_3d_drv, height=560)
        fig_3d_drv.update_layout(scene=dict(
            xaxis_title="Price sensitivity",
            yaxis_title="Competitor pressure",
            zaxis_title="Churn risk score",
            camera=dict(eye=dict(x=1.7, y=1.35, z=1.1)),
        ))
        st.plotly_chart(fig_3d_drv, use_container_width=True)
    else:
        st.info("3D driver landscape needs `price_sensitivity`, `csat_score`, and risk scores.")

    section_header("Driver Metrics by Status", "Quantify the gap between churned and active customers across key signals.")
    if not sig_df.empty:
        pivot = sig_df.pivot(index="signal", columns="status", values="value")
        if "Churned" in pivot.columns and "Active" in pivot.columns:
            pivot["churned_minus_active"] = pivot["Churned"] - pivot["Active"]
        pivot = pivot.reset_index().round(2)
        st.dataframe(pivot, use_container_width=True, hide_index=True)

    section_header("Model-Based Driver Impact", "Which factors most increase or decrease churn probability (explainable model).")
    if model is None:
        st.info("Not enough data to train the risk model (need churned and active rows with feature columns).")
    else:
        imp = get_driver_importance(model, num_cols, cat_cols)
        top_n = st.slider("Number of drivers to show", 6, 25, 12, key="driver_n")
        top_imp = imp.head(top_n).copy()
        top_imp["feature_label"] = (
            top_imp["feature"]
            .str.replace("_", " ", regex=False)
            .str.replace("plan ", "plan=", regex=False)
            .str.replace("region ", "region=", regex=False)
            .str.replace("acquisition channel ", "channel=", regex=False)
        )
        fig_imp = px.bar(
            top_imp.sort_values("coefficient"),
            x="coefficient",
            y="feature_label",
            orientation="h",
            color="direction",
            color_discrete_map={"Increases churn risk": "#DC2626", "Decreases churn risk": "#0F766E"},
            title="Top churn drivers (logistic regression coefficients, standardized)",
            hover_data={"abs_impact": ":.3f", "coefficient": ":.3f"},
        )
        fig_imp.update_layout(yaxis_title=None, xaxis_title="Impact on churn likelihood", legend_title_text="")
        st.plotly_chart(style_fig(fig_imp, height=520), use_container_width=True)
        st.caption("Positive values increase churn likelihood; negative values are protective. Use with business context before taking action.")

# -------------------- At-Risk Customers --------------------
with tab_risk:
    section_header("At-Risk Customer Workspace", "Prioritize outreach using risk scores, engagement signals, and revenue impact.")

    active_df = f_scored[f_scored["churned"] == 0].copy()
    c1, c2 = st.columns((1, 1))
    with c1:
        if "churn_risk_score" in f_scored.columns and f_scored["churn_risk_score"].notna().any():
            fig_risk = px.histogram(
                active_df,
                x="churn_risk_score",
                nbins=30,
                title="Churn risk score distribution (active customers)",
                color_discrete_sequence=["#D97706"],
                marginal="box",
            )
            fig_risk.update_layout(xaxis_title="Churn risk score (0-100)", yaxis_title="Active customers")
            st.plotly_chart(style_fig(fig_risk, height=400), use_container_width=True)
        else:
            st.info("Risk scores unavailable (model not trained). Showing heuristic risk segments only.")

    with c2:
        risk_counts = (
            active_df["risk_segment"]
            .value_counts()
            .reindex(["High", "Medium", "Low"])
            .fillna(0)
            .reset_index()
        )
        risk_counts.columns = ["risk_segment", "customers"]
        fig_rc = px.bar(
            risk_counts,
            x="risk_segment",
            y="customers",
            color="risk_segment",
            color_discrete_map={"High": "#DC2626", "Medium": "#D97706", "Low": "#0F766E"},
            title="Active customers by risk segment",
            text="customers",
        )
        fig_rc.update_traces(textposition="outside", cliponaxis=False)
        fig_rc.update_layout(xaxis_title=None, yaxis_title="Active customers", showlegend=False)
        st.plotly_chart(style_fig(fig_rc, height=400), use_container_width=True)

    section_header("3D Priority Matrix", "Identify high-value customers with high churn risk and low engagement for immediate action.")
    if {"churn_risk_score", "engagement_score", "monthly_revenue"}.issubset(set(active_df.columns)) and not active_df.empty:
        p3 = active_df.copy()
        if len(p3) > 2000:
            p3 = p3.sample(2000, random_state=42)
        fig_p3 = px.scatter_3d(
            p3,
            x="engagement_score",
            y="churn_risk_score",
            z="monthly_revenue",
            color="risk_segment",
            color_discrete_map={"High": "#DC2626", "Medium": "#D97706", "Low": "#0F766E"},
            hover_data=["customer_id", "plan", "region", "days_since_last_login", "support_tickets_90d"] if "customer_id" in p3.columns else ["plan", "region"],
            opacity=0.75,
            title="3D retention priority matrix (engagement x risk x revenue)",
        )
        fig_p3 = style_3d_fig(fig_p3, height=560)
        fig_p3.update_layout(scene=dict(
            xaxis_title="Engagement score",
            yaxis_title="Churn risk score",
            zaxis_title="Monthly revenue",
            camera=dict(eye=dict(x=1.5, y=1.6, z=1.1)),
        ))
        st.plotly_chart(fig_p3, use_container_width=True)

    section_header("Action Queue", "Filter and export a prioritized outreach list for your retention team.")
    colf1, colf2, colf3, colf4 = st.columns([1, 1, 1, 1])
    with colf1:
        min_risk = st.slider("Minimum risk score", 0, 100, 50, key="risk_min")
    with colf2:
        show_only_active = st.checkbox("Show active customers only", value=True, key="risk_active_only")
    with colf3:
        max_rows = st.selectbox("Rows to show", [25, 50, 100, 250], index=1, key="risk_rows")
    with colf4:
        seg_filter = st.multiselect("Risk segment", ["High", "Medium", "Low"], default=["High", "Medium"], key="risk_seg_filter")

    table = f_scored.copy()
    if show_only_active:
        table = table[table["churned"] == 0]
    if "churn_risk_score" in table.columns:
        table = table[table["churn_risk_score"].fillna(-1) >= min_risk]
    if seg_filter and "risk_segment" in table.columns:
        table = table[table["risk_segment"].isin(seg_filter)]

    def suggest_action(row):
        reasons = []
        if row.get("competitor_offer_seen", 0) == 1 or row.get("competitor_mentions", 0) == 1:
            reasons.append("Competitor save offer")
        if row.get("price_sensitivity", 0) > 0.65:
            reasons.append("Price/plan review")
        if row.get("support_tickets_90d", 0) >= 3 or row.get("csat_score", 100) < 60:
            reasons.append("Support recovery")
        if row.get("payment_failures_6m", 0) >= 2:
            reasons.append("Billing outreach")
        if row.get("days_since_last_login", 0) > 21 or row.get("sessions_last_30d", 0) < 5:
            reasons.append("Re-engagement campaign")
        if row.get("feature_adoption_score", 100) < 35:
            reasons.append("Onboarding/feature coaching")
        if not reasons:
            reasons.append("Monitor")
        return ", ".join(reasons[:3])

    table["recommended_action"] = table.apply(suggest_action, axis=1)

    display_cols = [
        "customer_id", "status", "churn_risk_score", "risk_segment", "plan", "region",
        "tenure_months", "monthly_revenue", "sessions_last_30d", "days_since_last_login",
        "feature_adoption_score", "support_tickets_90d", "payment_failures_6m", "csat_score",
        "nps_score", "competitor_offer_seen", "competitor_mentions", "price_sensitivity",
        "churn_reason", "recommended_action",
    ]
    display_cols = [c for c in display_cols if c in table.columns]
    sort_cols = [c for c in ["churn_risk_score", "monthly_revenue"] if c in table.columns]
    if sort_cols:
        table = table.sort_values(sort_cols, ascending=[False] * len(sort_cols))

    q1, q2, q3 = st.columns(3)
    with q1:
        kpi_card("Accounts in queue", f"{len(table):,}", "Matching current action filters", BRAND["primary"])
    with q2:
        qrev = table["monthly_revenue"].sum() if "monthly_revenue" in table.columns else 0
        kpi_card("Revenue in queue", format_currency(qrev), "Monthly revenue represented", BRAND["accent"])
    with q3:
        high_n = int((table["risk_segment"] == "High").sum()) if "risk_segment" in table.columns else 0
        kpi_card("High-risk accounts", f"{high_n:,}", "Highest priority for outreach", BRAND["danger"])

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    st.dataframe(table[display_cols].head(max_rows), use_container_width=True, hide_index=True)

    csv = table[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download action queue (CSV)",
        data=csv,
        file_name="at_risk_customers_action_queue.csv",
        mime="text/csv",
    )

# -------------------- Insights & Actions --------------------
with tab_insights:
    section_header("Insights & Action Playbook", "Auto-summarized findings for the selected segment, with recommended next steps.")

    total = len(f_scored)
    churned = f_scored[f_scored["churned"] == 1]
    active = f_scored[f_scored["churned"] == 0]

    insights = []
    insights.append(
        f"**Churn rate is {format_pct(churn_rate)}** ({churned_customers:,} of {total:,} customers). "
        f"Estimated monthly revenue at risk is **{format_currency(revenue_at_risk)}** (churned + high-risk active)."
    )
    if not churned.empty and "churn_reason" in churned.columns:
        top_reason = churned["churn_reason"].fillna("Unknown").value_counts().idxmax()
        top_reason_share = churned["churn_reason"].fillna("Unknown").value_counts(normalize=True).max()
        insights.append(f"**Top churn/switch reason:** {top_reason} ({format_pct(top_reason_share)} of churned customers).")

    seg_plan = f_scored.groupby("plan").agg(customers=("churned", "size"), churn_rate=("churned", "mean")).reset_index()
    seg_plan = seg_plan[seg_plan["customers"] >= max(10, total * 0.05)]
    if not seg_plan.empty:
        worst = seg_plan.sort_values("churn_rate", ascending=False).iloc[0]
        insights.append(f"**Highest-churn plan segment:** {worst['plan']} at {format_pct(worst['churn_rate'])} churn ({int(worst['customers'])} customers).")

    if not churned.empty and not active.empty and "sessions_last_30d" in f_scored.columns:
        act_sess = active["sessions_last_30d"].mean()
        chr_sess = churned["sessions_last_30d"].mean()
        if act_sess > 0:
            gap_pct = (act_sess - chr_sess) / act_sess
            insights.append(f"**Engagement gap:** active customers average {act_sess:.1f} sessions/30d vs {chr_sess:.1f} for churned ({format_pct(gap_pct)} lower).")

    if "competitor_offer_seen" in f_scored.columns and not churned.empty and not active.empty:
        churn_offer = churned["competitor_offer_seen"].mean()
        active_offer = active["competitor_offer_seen"].mean()
        insights.append(
            f"**Competitor pressure:** {format_pct(churn_offer)} of churned customers saw a competitor offer vs {format_pct(active_offer)} of active customers."
        )

    if "support_tickets_90d" in f_scored.columns and not churned.empty and not active.empty:
        insights.append(
            f"**Service friction:** churned customers averaged {churned['support_tickets_90d'].mean():.2f} support tickets (90d) vs {active['support_tickets_90d'].mean():.2f} for active; "
            f"payment failures averaged {churned.get('payment_failures_6m', pd.Series([0])).mean():.2f} vs {active.get('payment_failures_6m', pd.Series([0])).mean():.2f}."
        )

    left, right = st.columns((1.3, 1))
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Key findings")
        for item in insights:
            st.markdown(
                f"""<div style="padding:0.75rem 0; border-bottom:1px solid #EDF2F7; color:#334155; line-height:1.6;">{item}</div>""",
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        health_score = max(0, min(100, retention_rate * 100 * 0.65 + (avg_engagement) * 0.35))
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=health_score,
            number={"suffix": "/100", "font": {"size": 36, "color": "#0F172A"}},
            title={"text": "Customer Health Index", "font": {"size": 16, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": "#0F766E"},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 45], "color": "#FEE2E2"},
                    {"range": [45, 70], "color": "#FEF3C7"},
                    {"range": [70, 100], "color": "#D1FAE5"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.75, "value": health_score},
            },
        ))
        fig_gauge = style_fig(fig_gauge, height=340)
        fig_gauge.update_layout(margin=dict(l=30, r=30, t=60, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption("Health index blends retention and engagement (directional indicator, not a forecast).")

    st.markdown("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Recommended actions (playbook)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Reduce churn / switching**")
        st.markdown(
            """
- **Competitor-switch risk:** trigger save offers, loyalty benefits, or plan right-sizing when competitor offers/mentions and price sensitivity are high.
- **Low engagement / low perceived value:** launch re-engagement campaigns, onboarding refresh, feature coaching, and usage nudges based on inactivity.
- **Poor support experience:** prioritize tickets for at-risk/high-value accounts, escalate SLA breaches, and run post-resolution recovery follow-ups.
- **Billing/payment friction:** proactive payment reminders, retries, alternate payment methods, and dunning outreach before involuntary churn.
- **Early-tenure churn:** strengthen onboarding milestones and time-to-value in the first 30-90 days.
"""
        )
    with c2:
        st.markdown("**Monitor weekly (operating cadence)**")
        st.markdown(
            """
- Churn rate and retention by plan/channel/region/tenure
- Active usage (sessions, recency, feature adoption)
- Risk distribution and revenue at risk (MRR)
- Competitor-offer exposure and churn reasons
- Support volume, resolution time, CSAT/NPS
- Payment failure rate and involuntary churn
- Save-offer win rate and reactivation rate
"""
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("")
    with st.expander("Data preview / columns", expanded=False):
        st.write(f"Rows in view: {len(f_scored):,} | Columns: {len(f_scored.columns):,}")
        st.dataframe(f_scored.head(50), use_container_width=True)
        st.code(", ".join(f_scored.columns.tolist()))

    st.markdown(
        """
        <div style="margin-top: 0.75rem; padding: 0.9rem 1rem; border-radius: 14px; background: rgba(255,255,255,0.65); border: 1px solid rgba(148,163,184,0.18); color:#64748B; font-size:0.8rem;">
            <b style="color:#0F172A;">ChurnIQ</b> &nbsp;•&nbsp; Customer Behavioral Intelligence & Churn Platform &nbsp;•&nbsp; Built with Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )
