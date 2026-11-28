import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Credit Risk, Underwriting & EWS Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# PENGATURAN TEMA (LIGHT MODE & DARK MODE)
# ==============================================================================
if "ui_theme" not in st.session_state:
    st.session_state["ui_theme"] = "Light"

THEMES = {
    "Light": {
        "bg_app": "#F6F8FB",
        "bg_app_grad": "radial-gradient(circle at 0% 0%, #EEF2FF 0%, #F6F8FB 45%, #F8FAFC 100%)",
        "bg_sidebar": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "surface_hover": "#F8FAFC",
        "border": "#E2E8F0",
        "border_subtle": "#EDF2F7",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "accent": "#4F46E5",
        "accent_hover": "#4338CA",
        "accent_soft": "rgba(79, 70, 229, 0.10)",
        "hero_bg": "linear-gradient(135deg, #1E293B 0%, #312E81 55%, #4338CA 100%)",
        "hero_border": "rgba(255, 255, 255, 0.14)",
        "hero_text": "#FFFFFF",
        "hero_sub": "#E0E7FF",
        "shadow_sm": "0 1px 3px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.03)",
        "shadow_md": "0 8px 24px rgba(15, 23, 42, 0.06)",
        "shadow_hero": "0 14px 32px rgba(49, 46, 129, 0.18)",
        "input_bg": "#FFFFFF",
        "input_border": "#CBD5E1",
        "tab_bg": "#EEF2F6",
        "tab_active_bg": "#FFFFFF",
        "tab_active_text": "#4338CA",
        "tag_bg": "#EEF2FF",
        "tag_text": "#3730A3",
        "plotly_plot_bg": "rgba(248, 250, 252, 0.70)",
        "plotly_grid": "#E2E8F0",
        "plotly_zero": "#CBD5E1",
        "plotly_font": "#334155",
        "plotly_title": "#0F172A",
        # Aksen KPI (lembut & tidak menyilaukan)
        "indigo_bg": "rgba(79, 70, 229, 0.08)",
        "indigo_fg": "#4338CA",
        "emerald_bg": "rgba(16, 185, 129, 0.10)",
        "emerald_fg": "#047857",
        "coral_bg": "rgba(239, 68, 68, 0.09)",
        "coral_fg": "#B91C1C",
        "amber_bg": "rgba(245, 158, 11, 0.11)",
        "amber_fg": "#B45309",
        "neutral_bg": "rgba(100, 116, 139, 0.09)",
        "neutral_fg": "#334155",
    },
    "Dark": {
        "bg_app": "#0B1120",
        "bg_app_grad": "radial-gradient(circle at 0% 0%, #172038 0%, #0B1120 50%, #090E1A 100%)",
        "bg_sidebar": "#0F172A",
        "surface": "#131C31",
        "surface_alt": "#1B2640",
        "surface_hover": "#1E293B",
        "border": "#24324B",
        "border_subtle": "#1E293B",
        "text_primary": "#F1F5F9",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "accent": "#818CF8",
        "accent_hover": "#6366F1",
        "accent_soft": "rgba(129, 140, 248, 0.14)",
        "hero_bg": "linear-gradient(135deg, #172554 0%, #1E1B4B 55%, #312E81 100%)",
        "hero_border": "rgba(129, 140, 248, 0.22)",
        "hero_text": "#F8FAFC",
        "hero_sub": "#C7D2FE",
        "shadow_sm": "0 2px 8px rgba(0, 0, 0, 0.28)",
        "shadow_md": "0 10px 28px rgba(0, 0, 0, 0.36)",
        "shadow_hero": "0 14px 36px rgba(0, 0, 0, 0.42)",
        "input_bg": "#0F172A",
        "input_border": "#334155",
        "tab_bg": "#111827",
        "tab_active_bg": "#1E293B",
        "tab_active_text": "#A5B4FC",
        "tag_bg": "rgba(99, 102, 241, 0.22)",
        "tag_text": "#E0E7FF",
        "plotly_plot_bg": "rgba(15, 23, 42, 0.55)",
        "plotly_grid": "#1E293B",
        "plotly_zero": "#334155",
        "plotly_font": "#CBD5E1",
        "plotly_title": "#F8FAFC",
        # Aksen KPI (lembut & kontras nyaman di Dark Mode)
        "indigo_bg": "rgba(129, 140, 248, 0.16)",
        "indigo_fg": "#A5B4FC",
        "emerald_bg": "rgba(52, 211, 153, 0.15)",
        "emerald_fg": "#6EE7B7",
        "coral_bg": "rgba(248, 113, 113, 0.15)",
        "coral_fg": "#FCA5A5",
        "amber_bg": "rgba(251, 191, 36, 0.15)",
        "amber_fg": "#FCD34D",
        "neutral_bg": "rgba(148, 163, 184, 0.14)",
        "neutral_fg": "#CBD5E1",
    },
}


def inject_theme_css(t: dict):
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --bg-app: {t['bg_app']};
            --bg-sidebar: {t['bg_sidebar']};
            --surface: {t['surface']};
            --surface-alt: {t['surface_alt']};
            --border: {t['border']};
            --text-primary: {t['text_primary']};
            --text-secondary: {t['text_secondary']};
            --text-muted: {t['text_muted']};
            --accent: {t['accent']};
        }}

        /* Tipografi Utama */
        html, body, .stApp, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: {t['text_primary']};
            -webkit-font-smoothing: antialiased;
        }}

        h1, h2, h3, h4, .hero-title, .kpi-value {{
            font-family: 'DM Sans', 'Inter', sans-serif !important;
            color: {t['text_primary']} !important;
            letter-spacing: -0.015em;
        }}

        p, span, li, label, .stCaption, [data-testid="stCaptionContainer"] {{
            color: {t['text_secondary']};
        }}

        /* Latar Belakang Aplikasi & Header Streamlit */
        .stApp {{
            background: {t['bg_app_grad']} !important;
        }}

        [data-testid="stHeader"] {{
            background: transparent !important;
            backdrop-filter: blur(8px);
        }}

        [data-testid="stToolbar"] {{
            color: {t['text_secondary']} !important;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: {t['bg_sidebar']} !important;
            border-right: 1px solid {t['border']} !important;
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.25rem;
        }}

        /* Radio Theme Switcher di Sidebar */
        [data-testid="stSidebar"] [data-testid="stRadio"] > div {{
            background: {t['surface_alt']};
            padding: 4px;
            border-radius: 12px;
            border: 1px solid {t['border']};
            gap: 4px !important;
        }}

        [data-testid="stSidebar"] [data-testid="stRadio"] label {{
            flex: 1;
            justify-content: center;
            padding: 6px 10px !important;
            border-radius: 9px !important;
            margin: 0 !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: {t['text_secondary']} !important;
            transition: all 0.2s ease;
        }}

        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
            background: {t['surface']} !important;
            color: {t['text_primary']} !important;
            box-shadow: {t['shadow_sm']};
        }}

        /* Sembunyikan lingkaran radio default pada switcher tema */
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {{
            display: none !important;
        }}

        /* Hero Banner */
        .soft-hero {{
            background: {t['hero_bg']};
            border: 1px solid {t['hero_border']};
            border-radius: 20px;
            padding: 28px 32px;
            margin-bottom: 22px;
            box-shadow: {t['shadow_hero']};
            transition: transform 0.25s ease, box-shadow 0.25s ease;
        }}

        .soft-hero .hero-title {{
            color: {t['hero_text']} !important;
            font-size: 1.7rem;
            font-weight: 700;
            margin: 0 0 8px 0;
            line-height: 1.25;
        }}

        .soft-hero p {{
            color: {t['hero_sub']} !important;
            font-size: 0.94rem;
            margin: 0;
            line-height: 1.6;
            max-width: 860px;
        }}

        .soft-hero b {{
            color: #FFFFFF;
            font-weight: 600;
        }}

        /* Kartu KPI Modern & Halus */
        .soft-kpi {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: {t['shadow_sm']};
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
            position: relative;
            overflow: hidden;
        }}

        .soft-kpi:hover {{
            transform: translateY(-2px);
            box-shadow: {t['shadow_md']};
            border-color: {t['accent']};
        }}

        .soft-kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }}

        .soft-kpi .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            color: {t['text_muted']};
        }}

        .soft-kpi .kpi-dot {{
            width: 10px;
            height: 10px;
            border-radius: 999px;
            display: inline-block;
        }}

        .soft-kpi .kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            line-height: 1.2;
            margin-bottom: 6px;
            font-variant-numeric: tabular-nums;
            color: {t['text_primary']} !important;
        }}

        .soft-kpi .kpi-sub {{
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 3px 9px;
            border-radius: 999px;
        }}

        /* Varian Aksen KPI (Soft Tinted) */
        .kpi-indigo .kpi-dot {{ background: {t['indigo_fg']}; }}
        .kpi-indigo .kpi-sub {{ background: {t['indigo_bg']}; color: {t['indigo_fg']}; }}

        .kpi-emerald .kpi-dot {{ background: {t['emerald_fg']}; }}
        .kpi-emerald .kpi-sub {{ background: {t['emerald_bg']}; color: {t['emerald_fg']}; }}

        .kpi-coral .kpi-dot {{ background: {t['coral_fg']}; }}
        .kpi-coral .kpi-sub {{ background: {t['coral_bg']}; color: {t['coral_fg']}; }}

        .kpi-amber .kpi-dot {{ background: {t['amber_fg']}; }}
        .kpi-amber .kpi-sub {{ background: {t['amber_bg']}; color: {t['amber_fg']}; }}

        .kpi-neutral .kpi-dot {{ background: {t['neutral_fg']}; }}
        .kpi-neutral .kpi-sub {{ background: {t['neutral_bg']}; color: {t['neutral_fg']}; }}

        /* Container Kartu (st.container(border=True)) */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 18px !important;
            padding: 18px 20px !important;
            box-shadow: {t['shadow_sm']} !important;
            margin-bottom: 16px;
        }}

        /* Sidebar Info Card */
        .sidebar-card {{
            background: {t['surface_alt']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }}

        .sidebar-card-title {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t['text_muted']};
            margin-bottom: 6px;
        }}

        .sidebar-card-body {{
            font-size: 0.83rem;
            color: {t['text_secondary']};
            line-height: 1.65;
            font-variant-numeric: tabular-nums;
        }}

        .sidebar-card-body b {{
            color: {t['text_primary']};
            font-weight: 600;
        }}

        /* Tabs Navigation (Soft Pill) */
        .stTabs [data-baseweb="tab-list"] {{
            background: {t['tab_bg']};
            padding: 5px;
            border-radius: 14px;
            gap: 6px;
            border: 1px solid {t['border']};
            margin-bottom: 18px;
        }}

        .stTabs [data-baseweb="tab"] {{
            height: 42px;
            border-radius: 10px !important;
            padding: 0 18px;
            font-size: 0.88rem;
            font-weight: 600;
            color: {t['text_muted']} !important;
            background: transparent !important;
            border: none !important;
            transition: all 0.2s ease;
        }}

        .stTabs [data-baseweb="tab"]:hover {{
            color: {t['text_primary']} !important;
        }}

        .stTabs [aria-selected="true"] {{
            background: {t['tab_active_bg']} !important;
            color: {t['tab_active_text']} !important;
            box-shadow: {t['shadow_sm']} !important;
        }}

        .stTabs [data-baseweb="tab-highlight"] {{
            display: none !important;
        }}

        /* Form & Input Widgets (Kontras Terjaga di Light & Dark) */
        [data-testid="stForm"] {{
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 18px !important;
            padding: 24px !important;
            box-shadow: {t['shadow_sm']} !important;
        }}

        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p {{
            color: {t['text_primary']} !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
        }}

        /* Input Text, Number, Select, Multiselect */
        [data-baseweb="input"] > div,
        [data-baseweb="select"] > div {{
            background-color: {t['input_bg']} !important;
            border-color: {t['input_border']} !important;
            border-radius: 10px !important;
            color: {t['text_primary']} !important;
        }}

        [data-baseweb="input"] input,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span {{
            color: {t['text_primary']} !important;
        }}

        /* Tag Multiselect (Soft Indigo, tidak merah menyolok) */
        [data-baseweb="tag"] {{
            background-color: {t['tag_bg']} !important;
            color: {t['tag_text']} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}

        [data-baseweb="tag"] span {{
            color: {t['tag_text']} !important;
        }}

        /* Slider */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] [data-testid="stThumbValue"] {{
            color: {t['text_secondary']} !important;
            font-size: 0.80rem !important;
            font-variant-numeric: tabular-nums;
        }}

        /* Expander */
        [data-testid="stExpander"] {{
            background: {t['surface_alt']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: {t['text_primary']} !important;
            font-weight: 600 !important;
        }}

        /* Alert / Info Box */
        [data-testid="stAlert"] {{
            background: {t['accent_soft']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            color: {t['text_primary']} !important;
        }}

        [data-testid="stAlert"] p {{
            color: {t['text_primary']} !important;
        }}

        /* Tombol */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
            background: {t['accent']} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 12px !important;
            padding: 10px 20px !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
            box-shadow: {t['shadow_sm']} !important;
            transition: all 0.2s ease !important;
        }}

        .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {{
            background: {t['accent_hover']} !important;
            transform: translateY(-1px) !important;
            box-shadow: {t['shadow_md']} !important;
        }}

        .stButton > button p, .stFormSubmitButton > button p, .stDownloadButton > button p {{
            color: #FFFFFF !important;
        }}

        /* Dataframe border halus */
        [data-testid="stDataFrame"] {{
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid {t['border']};
        }}
    </style>
    """, unsafe_allow_html=True)


# ==============================================================================
# PEMUATAN MODEL & DATASET (CACHED)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "credit_risk_engine.pkl")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "portfolio_summary.parquet")
EWS_PATH = os.path.join(BASE_DIR, "data", "processed", "active_loans_ews.parquet")
CHART_PATH = os.path.join(BASE_DIR, "assets", "model_evaluation_charts.png")


@st.cache_resource
def load_engine():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_datasets():
    summary_df = pd.read_parquet(SUMMARY_PATH)
    ews_df = pd.read_parquet(EWS_PATH)
    return summary_df, ews_df


# ==============================================================================
# SIDEBAR — THEME SWITCHER & RINGKASAN TATA KELOLA MODEL
# ==============================================================================
with st.sidebar:
    st.markdown(
        "<div style='font-size:0.72rem; font-weight:700; text-transform:uppercase; "
        "letter-spacing:0.06em; margin-bottom:6px; opacity:0.75;'>Mode Tampilan</div>",
        unsafe_allow_html=True
    )
    selected_mode = st.radio(
        "Mode Tampilan",
        options=["☀️ Light", "🌙 Dark"],
        index=0 if st.session_state["ui_theme"] == "Light" else 1,
        horizontal=True,
        label_visibility="collapsed"
    )
    st.session_state["ui_theme"] = "Light" if "Light" in selected_mode else "Dark"

theme = THEMES[st.session_state["ui_theme"]]
inject_theme_css(theme)

try:
    bundle = load_engine()
    summary_df, ews_df = load_datasets()
except Exception as e:
    st.error(f"Gagal memuat model atau dataset olahan: {e}")
    st.info("Pastikan notebook `01_credit_eda_feature_eng.ipynb` dan `02_scorecard_ml_ews_model.ipynb` sudah dijalankan sampai cell terakhir.")
    st.stop()

pd_model = bundle["pd_model"]
rate_model = bundle["rate_model"]
encoder = bundle["encoder"]
feature_cols = bundle["feature_cols"]
pricing_features = bundle["pricing_features"]
cat_cols = bundle["cat_cols"]
psi_value = float(bundle.get("psi_value", 0.0))
default_opt_thresh = float(bundle.get("optimal_threshold", 0.02))
target_recall = float(bundle.get("target_recall", 0.995))
metrics_df = pd.DataFrame(bundle.get("metrics", []))


# ==============================================================================
# HELPER UI & KALKULASI KEUANGAN
# ==============================================================================
def render_kpi(label: str, value: str, sub: str = "", variant: str = "kpi-neutral"):
    st.markdown(f"""
    <div class="soft-kpi {variant}">
        <div class="soft-kpi-top">
            <span class="kpi-label">{label}</span>
            <span class="kpi-dot"></span>
        </div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def style_plotly(fig, t: dict, height: int = 390):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["plotly_plot_bg"],
        font=dict(family="Inter, sans-serif", color=t["plotly_font"], size=12),
        title_font=dict(family="DM Sans, Inter, sans-serif", size=15, color=t["plotly_title"]),
        legend=dict(
            font=dict(color=t["plotly_font"], size=11),
            bgcolor="rgba(0,0,0,0)"
        ),
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(
            gridcolor=t["plotly_grid"],
            zerolinecolor=t["plotly_zero"],
            tickfont=dict(color=t["plotly_font"]),
            title_font=dict(color=t["plotly_font"])
        ),
        yaxis=dict(
            gridcolor=t["plotly_grid"],
            zerolinecolor=t["plotly_zero"],
            tickfont=dict(color=t["plotly_font"]),
            title_font=dict(color=t["plotly_font"])
        ),
    )
    return fig


def pd_to_credit_score(pd_val: float) -> int:
    p = float(np.clip(pd_val, 1e-5, 1.0 - 1e-5))
    factor = 40.0 / np.log(2.0)
    offset = 650.0 - factor * np.log(4.0)
    score = offset + factor * np.log((1.0 - p) / p)
    return int(np.clip(np.round(score), 300, 850))


def generate_amortization_schedule(principal: float, annual_rate_pct: float, term_months: int) -> pd.DataFrame:
    r = (annual_rate_pct / 100.0) / 12.0
    if r > 0:
        monthly_pmt = principal * (r * (1 + r) ** term_months) / ((1 + r) ** term_months - 1)
    else:
        monthly_pmt = principal / term_months

    balance = principal
    rows = []
    cum_interest = 0.0

    for m in range(1, term_months + 1):
        interest_pmt = balance * r
        principal_pmt = min(balance, monthly_pmt - interest_pmt)
        ending_balance = max(0.0, balance - principal_pmt)
        cum_interest += interest_pmt

        rows.append({
            "Bulan Ke": m,
            "Saldo Awal ($)": round(balance, 2),
            "Angsuran Total ($)": round(principal_pmt + interest_pmt, 2),
            "Porsi Pokok ($)": round(principal_pmt, 2),
            "Porsi Bunga ($)": round(interest_pmt, 2),
            "Akumulasi Bunga ($)": round(cum_interest, 2),
            "Sisa Pokok ($)": round(ending_balance, 2)
        })
        balance = ending_balance

    return pd.DataFrame(rows)


# Lanjutan Sidebar — Ringkasan Tata Kelola Model
with st.sidebar:
    st.markdown(f"""
    <div class="sidebar-card">
        <div style="font-family:'DM Sans',sans-serif; font-size:1.05rem; font-weight:700; color:{theme['accent']}; margin-bottom:2px;">
            🏦 Risk Governance
        </div>
        <div style="font-size:0.80rem; color:{theme['text_muted']};">
            Credit Underwriting & Early Warning Engine
        </div>
    </div>
    """, unsafe_allow_html=True)

    if psi_value < 0.10:
        psi_badge = "🟢 Stabil (No Drift)"
    elif psi_value < 0.25:
        psi_badge = "🟡 Moderate Shift"
    else:
        psi_badge = "🔴 Significant Drift"

    st.markdown(f"""
    <div class="sidebar-card">
        <div class="sidebar-card-title">Model & Kalibrasi Aktif</div>
        <div style="font-size:0.90rem; font-weight:600; color:{theme['text_primary']}; margin-bottom:6px;">
            Optuna LightGBM (50 Trials)
        </div>
        <div class="sidebar-card-body">
            • Target Recall Guard: <b>{target_recall:.1%}</b><br>
            • EWS Threshold: <b>{default_opt_thresh:.4f}</b><br>
            • PSI Score: <b>{psi_value:.4f}</b><br>
            <span style="font-size:0.78rem;">{psi_badge}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not metrics_df.empty:
        lgb_row = metrics_df.iloc[-1]
        st.markdown(f"""
        <div class="sidebar-card">
            <div class="sidebar-card-title">Validasi Out-of-Time</div>
            <div class="sidebar-card-body">
                • ROC-AUC: <b>{lgb_row.get('ROC-AUC', 0):.4f}</b><br>
                • PR-AUC: <b>{lgb_row.get('PR-AUC', 0):.4f}</b><br>
                • KS Statistic: <b>{lgb_row.get('KS Statistic', 0):.4f}</b><br>
                • Recall Galbay: <b>{lgb_row.get('Recall (Default)', 0):.2%}</b><br>
                • Missed Default (FN): <b>{int(lgb_row.get('FN', 0)):,}</b> akun
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Regan Alif Ardyanto • Quantitative Risk Analytics")

# ==============================================================================
# HERO BANNER UTAMA
# ==============================================================================
st.markdown("""
<div class="soft-hero">
    <div class="hero-title">🏦 Credit Risk, Underwriting & Early Warning System</div>
    <p>Platform analitik risiko kredit terintegrasi berbasis <b>LendingClub Historical Portfolio</b>, <b>Optuna-Tuned LightGBM</b>, <b>Risk-Based Interest Pricing</b>, dan <b>Behavioral EWS</b>.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📊 1. Executive Portfolio Overview",
    "📝 2. Underwriting & Amortization Simulator",
    "🚨 3. Early Warning System (EWS)"
])

# ==============================================================================
# TAB 1: EXECUTIVE PORTFOLIO OVERVIEW
# ==============================================================================
with tab1:
    st.markdown("### Ringkasan Portofolio Kredit Historis & Berjalan")

    years = sorted(summary_df["issue_year"].unique())
    grades = sorted(summary_df["grade"].unique())

    with st.container(border=True):
        col_f1, col_f2 = st.columns([2, 2])
        with col_f1:
            selected_years = st.slider(
                "Filter Tahun Pencairan (Issue Year):",
                min_value=int(min(years)),
                max_value=int(max(years)),
                value=(int(min(years)), int(max(years)))
            )
        with col_f2:
            selected_grades = st.multiselect(
                "Filter Credit Grade:",
                options=grades,
                default=grades
            )

    filt_sum = summary_df[
        (summary_df["issue_year"].between(selected_years[0], selected_years[1])) &
        (summary_df["grade"].isin(selected_grades))
    ]

    total_loans = int(filt_sum["Total_Loans"].sum())
    total_principal = float(filt_sum["Total_Principal"].sum())
    total_out_prncp = float(filt_sum["Total_Out_Principal"].sum())

    w_rate = np.average(filt_sum["Avg_Int_Rate"], weights=filt_sum["Total_Loans"]) if total_loans > 0 else 0.0
    w_fico = np.average(filt_sum["Avg_FICO"], weights=filt_sum["Total_Loans"]) if total_loans > 0 else 0.0

    completed_only = filt_sum[filt_sum["loan_status"].isin(["Fully Paid", "Charged Off"])]
    charged_off_cnt = completed_only[completed_only["loan_status"] == "Charged Off"]["Total_Loans"].sum()
    completed_cnt = completed_only["Total_Loans"].sum()
    hist_default_rate = (charged_off_cnt / completed_cnt) if completed_cnt > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Total Fasilitas", f"{total_loans:,}", "Rekening tercatat", "kpi-indigo")
    with k2:
        render_kpi("Total Plafon Cair", f"${total_principal / 1e9:.2f} B", "Akumulasi pencairan", "kpi-neutral")
    with k3:
        render_kpi("Sisa Pokok Aktif", f"${total_out_prncp / 1e9:.2f} B", "Outstanding principal", "kpi-emerald")
    with k4:
        render_kpi("Historical Default", f"{hist_default_rate:.2%}", "Charged off ratio", "kpi-coral")
    with k5:
        render_kpi("Avg Rate / FICO", f"{w_rate:.2f}%", f"Rata-rata FICO: {w_fico:.0f}", "kpi-amber")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            yearly_trend = filt_sum.groupby(["issue_year", "loan_status"], as_index=False)["Total_Loans"].sum()
            fig_trend = px.bar(
                yearly_trend,
                x="issue_year",
                y="Total_Loans",
                color="loan_status",
                title="Tren Volume Kredit per Tahun & Status Pembayaran",
                labels={"issue_year": "Tahun Pencairan", "Total_Loans": "Jumlah Pinjaman", "loan_status": "Status"},
                color_discrete_sequence=["#6366F1", "#10B981", "#EF4444", "#F59E0B", "#8B5CF6", "#06B6D4"]
            )
            st.plotly_chart(style_plotly(fig_trend, theme, 390), use_container_width=True)

    with c2:
        with st.container(border=True):
            grade_perf = completed_only.groupby(["grade", "loan_status"], as_index=False)["Total_Loans"].sum()
            grade_pivot = grade_perf.pivot(index="grade", columns="loan_status", values="Total_Loans").fillna(0)
            if "Charged Off" in grade_pivot.columns:
                grade_pivot["Default_Rate (%)"] = (
                    grade_pivot["Charged Off"] / grade_pivot.sum(axis=1) * 100
                )
                grade_rate_df = grade_pivot.reset_index()
                fig_grade = px.bar(
                    grade_rate_df,
                    x="grade",
                    y="Default_Rate (%)",
                    text_auto=".1f",
                    title="Tingkat Gagal Bayar (Charged Off %) per Credit Grade",
                    labels={"grade": "Grade Kredit", "Default_Rate (%)": "Default Rate (%)"},
                    color="Default_Rate (%)",
                    color_continuous_scale=["#34D399", "#FBBF24", "#EF4444"]
                )
                st.plotly_chart(style_plotly(fig_grade, theme, 390), use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Evaluasi & Validasi Out-of-Time Model Scorecard vs Machine Learning")
        if not metrics_df.empty:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        if os.path.exists(CHART_PATH):
            with st.expander("Lihat Grafik ROC-AUC, Precision-Recall, Confusion Matrix & Calibration Curve"):
                st.image(CHART_PATH, use_container_width=True)


# ==============================================================================
# TAB 2: UNDERWRITING SIMULATOR & JADWAL AMORTISASI LENGKAP
# ==============================================================================
with tab2:
    st.markdown("### Simulasi Kelayakan Kredit Baru & Risk-Based Pricing")
    st.caption(
        "Masukkan profil keuangan calon debitur untuk menghitung Probability of Default (PD), "
        "Internal Credit Score (300–850), Suku Bunga Rekomendasi, serta Jadwal Amortisasi Lengkap."
    )

    with st.form("underwriting_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**1. Struktur Pinjaman**")
            loan_amnt = st.number_input("Plafon Pengajuan ($)", min_value=1000, max_value=40000, value=15000, step=500)
            term_months = st.selectbox("Tenor Pinjaman (Bulan)", options=[36, 60], index=0)
            purpose = st.selectbox(
                "Tujuan Pinjaman",
                options=[
                    "debt_consolidation", "credit_card", "home_improvement",
                    "major_purchase", "small_business", "car", "medical", "other"
                ],
                index=0
            )

        with col_b:
            st.markdown("**2. Kapasitas Penghasilan & Utang**")
            annual_inc = st.number_input("Pendapatan Tahunan ($)", min_value=12000, max_value=500000, value=72000, step=2000)
            emp_years = st.slider("Lama Bekerja (Tahun)", min_value=0, max_value=10, value=5)
            dti = st.slider("Existing Debt-to-Income / DTI (%)", min_value=0.0, max_value=50.0, value=16.5, step=0.5)
            home_ownership = st.selectbox("Status Kepemilikan Rumah", options=["MORTGAGE", "RENT", "OWN", "OTHER"], index=0)
            verification_status = st.selectbox("Status Verifikasi Pendapatan", options=["Verified", "Source Verified", "Not Verified"], index=1)

        with col_c:
            st.markdown("**3. Riwayat Biro Kredit (Credit Bureau)**")
            fico_score = st.slider("Skor FICO Biro Kredit", min_value=580, max_value=850, value=705, step=5)
            revol_util = st.slider("Utilitas Kartu Kredit / Revolving (%)", min_value=0.0, max_value=120.0, value=42.0, step=1.0)
            revol_bal = st.number_input("Total Saldo Revolving ($)", min_value=0, max_value=150000, value=12000, step=500)
            delinq_2yrs = st.number_input("Tunggakan 2 Tahun Terakhir", min_value=0, max_value=15, value=0)
            inq_last_6mths = st.number_input("Credit Inquiry (6 Bulan Terakhir)", min_value=0, max_value=10, value=1)

        with st.expander("Parameter Biro Kredit Lanjutan (Opsional — Terisi Nilai Median Wajar)"):
            adv1, adv2, adv3 = st.columns(3)
            with adv1:
                open_acc = st.number_input("Jumlah Rekening Aktif", min_value=1, max_value=50, value=11)
                total_acc = st.number_input("Total Riwayat Rekening", min_value=2, max_value=100, value=24)
                mort_acc = st.number_input("Jumlah Rekening KPR (Mortgage)", min_value=0, max_value=15, value=1)
            with adv2:
                tot_cur_bal = st.number_input("Total Saldo Seluruh Akun ($)", min_value=0, max_value=1000000, value=110000, step=5000)
                total_rev_hi_lim = st.number_input("Total Limit Revolving ($)", min_value=1000, max_value=500000, value=30000, step=1000)
                avg_cur_bal = st.number_input("Rata-Rata Saldo per Akun ($)", min_value=0, max_value=100000, value=10000, step=500)
            with adv3:
                mo_sin_old_rev_tl_op = st.number_input("Usia Rekening Tertua (Bulan)", min_value=6, max_value=600, value=160)
                acc_open_past_24mths = st.number_input("Akun Baru (24 Bulan Terakhir)", min_value=0, max_value=25, value=4)
                pub_rec = st.number_input("Catatan Publik Negatif", min_value=0, max_value=10, value=0)
                pub_rec_bankruptcies = st.number_input("Riwayat Kebangkrutan", min_value=0, max_value=5, value=0)

        submitted = st.form_submit_button("🔍 Jalankan Analisa Underwriting & Hitung Amortisasi", use_container_width=True)

    if submitted:
        monthly_inc = (annual_inc / 12.0) + 1.0
        loan_to_income = loan_amnt / (annual_inc + 1.0)
        revolving_to_income = revol_bal / (annual_inc + 1.0)
        cred_util_per_acc = revol_bal / (open_acc + 1.0)
        active_to_total_acc = open_acc / (total_acc + 1.0)
        bal_to_limit = tot_cur_bal / (total_rev_hi_lim + 1.0)
        bc_open_to_buy = max(0.0, total_rev_hi_lim - revol_bal)
        bc_util = revol_util
        percent_bc_gt_75 = 50.0 if revol_util > 75 else (25.0 if revol_util > 50 else 0.0)

        r_init = 0.12 / 12.0
        est_inst = loan_amnt * (r_init * (1 + r_init) ** term_months) / ((1 + r_init) ** term_months - 1)
        inst_to_inc = est_inst / monthly_inc
        existing_debt = (dti / 100.0) * (annual_inc / 12.0)
        post_loan_dti = ((existing_debt + est_inst) / monthly_inc) * 100.0

        input_row = pd.DataFrame([{
            "loan_amnt": loan_amnt,
            "term_months": term_months,
            "annual_inc": annual_inc,
            "emp_years": emp_years,
            "dti": dti,
            "fico_score": fico_score,
            "open_acc": open_acc,
            "total_acc": total_acc,
            "pub_rec": pub_rec,
            "pub_rec_bankruptcies": pub_rec_bankruptcies,
            "delinq_2yrs": delinq_2yrs,
            "inq_last_6mths": inq_last_6mths,
            "revol_bal": revol_bal,
            "revol_util": revol_util,
            "mort_acc": mort_acc,
            "tot_cur_bal": tot_cur_bal,
            "total_rev_hi_lim": total_rev_hi_lim,
            "bc_open_to_buy": bc_open_to_buy,
            "bc_util": bc_util,
            "percent_bc_gt_75": percent_bc_gt_75,
            "mo_sin_old_rev_tl_op": mo_sin_old_rev_tl_op,
            "acc_open_past_24mths": acc_open_past_24mths,
            "avg_cur_bal": avg_cur_bal,
            "Loan_to_Income": loan_to_income,
            "Installment_to_Income": inst_to_inc,
            "Revolving_to_Income": revolving_to_income,
            "Credit_Utilization_Per_Acc": cred_util_per_acc,
            "Active_to_Total_Acc_Ratio": active_to_total_acc,
            "Balance_to_Limit_Ratio": bal_to_limit,
            "Post_Loan_DTI": post_loan_dti,
            "home_ownership": home_ownership,
            "purpose": purpose,
            "verification_status": verification_status
        }])

        input_row[cat_cols] = encoder.transform(input_row[cat_cols].astype(str))

        pred_rate = float(np.clip(rate_model.predict(input_row[pricing_features])[0], 5.5, 30.99))

        r_final = (pred_rate / 100.0) / 12.0
        final_installment = loan_amnt * (r_final * (1 + r_final) ** term_months) / ((1 + r_final) ** term_months - 1)
        input_row["Installment_to_Income"] = final_installment / monthly_inc
        input_row["Post_Loan_DTI"] = ((existing_debt + final_installment) / monthly_inc) * 100.0

        pred_pd = float(pd_model.predict_proba(input_row[feature_cols])[:, 1][0])
        credit_score = pd_to_credit_score(pred_pd)
        expected_loss = loan_amnt * pred_pd * 0.60

        if pred_pd < 0.16 and input_row["Post_Loan_DTI"].iloc[0] <= 42.0:
            decision = "APPROVED"
            decision_sub = "Auto-Accept Policy"
            dec_variant = "kpi-emerald"
        elif pred_pd < 0.28 and input_row["Post_Loan_DTI"].iloc[0] <= 50.0:
            decision = "REVIEW"
            decision_sub = "Komite Kredit"
            dec_variant = "kpi-amber"
        else:
            decision = "REJECTED"
            decision_sub = "High Default Risk"
            dec_variant = "kpi-coral"

        st.markdown("### Hasil Keputusan Underwriting & Risk-Based Pricing")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi("Keputusan Kredit", decision, decision_sub, dec_variant)
        with m2:
            render_kpi("Predicted PD", f"{pred_pd:.2%}", "Peluang gagal bayar", "kpi-neutral")
        with m3:
            render_kpi("Credit Score", f"{credit_score} / 850", "Internal scorecard", "kpi-indigo")
        with m4:
            render_kpi("Suku Bunga Wajar", f"{pred_rate:.2f}%", "Risk-based p.a.", "kpi-neutral")
        with m5:
            render_kpi("Angsuran / Bulan", f"${final_installment:,.2f}", f"Tenor {term_months} bulan", "kpi-neutral")

        st.info(
            f"**Ringkasan Kemampuan Bayar:** Post-Loan DTI sebesar **{input_row['Post_Loan_DTI'].iloc[0]:.1f}%** | "
            f"Rasio Cicilan terhadap Gaji Bulanan sebesar **{input_row['Installment_to_Income'].iloc[0]:.1%}** | "
            f"Estimasi Expected Credit Loss (ECL, LGD 60%): **${expected_loss:,.2f}**."
        )

        amort_df = generate_amortization_schedule(loan_amnt, pred_rate, term_months)
        total_interest_paid = amort_df["Porsi Bunga ($)"].sum()
        total_repayment = amort_df["Angsuran Total ($)"].sum()

        with st.container(border=True):
            st.markdown("#### 📅 Jadwal Amortisasi Kredit Lengkap")
            ac1, ac2, ac3 = st.columns(3)
            with ac1:
                render_kpi("Pokok Pinjaman", f"${loan_amnt:,.2f}", "Principal disbursed", "kpi-indigo")
            with ac2:
                render_kpi("Total Bunga", f"${total_interest_paid:,.2f}", f"Selama {term_months} bulan", "kpi-amber")
            with ac3:
                render_kpi("Total Kewajiban", f"${total_repayment:,.2f}", "Pokok + Bunga", "kpi-emerald")

            fig_amort = go.Figure()
            fig_amort.add_trace(go.Bar(
                x=amort_df["Bulan Ke"],
                y=amort_df["Porsi Pokok ($)"],
                name="Porsi Pokok ($)",
                marker_color="#10B981"
            ))
            fig_amort.add_trace(go.Bar(
                x=amort_df["Bulan Ke"],
                y=amort_df["Porsi Bunga ($)"],
                name="Porsi Bunga ($)",
                marker_color="#F59E0B"
            ))
            fig_amort.update_layout(
                barmode="stack",
                title="Komposisi Pembayaran Pokok vs Bunga per Bulan",
                xaxis_title="Bulan Ke-",
                yaxis_title="Nominal ($)"
            )
            st.plotly_chart(style_plotly(fig_amort, theme, 360), use_container_width=True)

            st.dataframe(amort_df, use_container_width=True, height=340, hide_index=True)

            csv_amort = amort_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Unduh Tabel Amortisasi Lengkap (.CSV)",
                data=csv_amort,
                file_name=f"jadwal_amortisasi_{loan_amnt}_{term_months}bln.csv",
                mime="text/csv"
            )


# ==============================================================================
# TAB 3: EARLY WARNING SYSTEM (EWS) & COLLECTION PRIORITY
# ==============================================================================
with tab3:
    st.markdown("### 🚨 Early Warning System (EWS) — Pemantauan Debitur Berjalan")
    st.caption(
        "Mendeteksi potensi gagal bayar lebih dini pada portofolio pinjaman aktif menggunakan "
        "Optuna LightGBM Behavioral EWS (Recall-Guarded)."
    )

    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 2])
        with ctrl1:
            sim_threshold = st.slider(
                "Ambang Batas Red Alert PD (Default = Optimal Recall-Guard):",
                min_value=0.005,
                max_value=0.500,
                value=float(np.clip(default_opt_thresh, 0.005, 0.500)),
                step=0.005,
                format="%.4f"
            )
        with ctrl2:
            tier_filter = st.multiselect(
                "Filter Kategori EWS Tier:",
                options=["Red (Critical EWS)", "Amber (Watchlist)", "Green (Healthy)"],
                default=["Red (Critical EWS)", "Amber (Watchlist)", "Green (Healthy)"]
            )
        with ctrl3:
            grade_ews_filter = st.multiselect(
                "Filter Grade Pinjaman Aktif:",
                options=sorted(ews_df["grade"].unique()),
                default=sorted(ews_df["grade"].unique())
            )

    ews_view = ews_df[ews_df["grade"].isin(grade_ews_filter)].copy()
    late_statuses = ["In Grace Period", "Late (16-30 days)", "Late (31-120 days)"]
    cond_red = ews_view["loan_status"].isin(late_statuses) | (ews_view["Predicted_PD"] >= sim_threshold)
    cond_amber = (
        (ews_view["Predicted_PD"] >= sim_threshold * 0.6)
        | (ews_view["Post_Loan_DTI"] >= 42.0)
        | (ews_view["revol_util"] >= 85.0)
    )
    ews_view["Dynamic_EWS_Tier"] = np.select(
        [cond_red, cond_amber],
        ["Red (Critical EWS)", "Amber (Watchlist)"],
        default="Green (Healthy)"
    )

    red_cnt = int((ews_view["Dynamic_EWS_Tier"] == "Red (Critical EWS)").sum())
    amber_cnt = int((ews_view["Dynamic_EWS_Tier"] == "Amber (Watchlist)").sum())
    green_cnt = int((ews_view["Dynamic_EWS_Tier"] == "Green (Healthy)").sum())
    total_ecl = float(ews_view["Expected_Loss_Exposure"].sum())
    red_exposure = float(ews_view.loc[ews_view["Dynamic_EWS_Tier"] == "Red (Critical EWS)", "out_prncp"].sum())

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        render_kpi("Red (Critical EWS)", f"{red_cnt:,} akun", f"{red_cnt / max(1, len(ews_view)):.1%} portofolio", "kpi-coral")
    with e2:
        render_kpi("Amber (Watchlist)", f"{amber_cnt:,} akun", f"{amber_cnt / max(1, len(ews_view)):.1%} portofolio", "kpi-amber")
    with e3:
        render_kpi("Green (Healthy)", f"{green_cnt:,} akun", f"{green_cnt / max(1, len(ews_view)):.1%} portofolio", "kpi-emerald")
    with e4:
        render_kpi("Eksposur Red Alert", f"${red_exposure / 1e6:,.2f} M", f"Total ECL: ${total_ecl / 1e6:,.2f} M", "kpi-indigo")

    ec1, ec2 = st.columns(2)
    with ec1:
        with st.container(border=True):
            tier_counts = ews_view["Dynamic_EWS_Tier"].value_counts().reset_index()
            tier_counts.columns = ["EWS Tier", "Jumlah Akun"]
            fig_pie = px.pie(
                tier_counts,
                names="EWS Tier",
                values="Jumlah Akun",
                hole=0.52,
                title="Distribusi Portofolio Aktif Berdasarkan EWS Tier",
                color="EWS Tier",
                color_discrete_map={
                    "Red (Critical EWS)": "#EF4444",
                    "Amber (Watchlist)": "#F59E0B",
                    "Green (Healthy)": "#10B981"
                }
            )
            st.plotly_chart(style_plotly(fig_pie, theme, 380), use_container_width=True)

    with ec2:
        with st.container(border=True):
            grade_ews_grp = ews_view.groupby(["grade", "Dynamic_EWS_Tier"], as_index=False)["out_prncp"].sum()
            fig_exp = px.bar(
                grade_ews_grp,
                x="grade",
                y="out_prncp",
                color="Dynamic_EWS_Tier",
                title="Eksposur Sisa Pokok ($) per Grade & Status EWS",
                labels={"grade": "Grade", "out_prncp": "Sisa Pokok ($)", "Dynamic_EWS_Tier": "Status EWS"},
                color_discrete_map={
                    "Red (Critical EWS)": "#EF4444",
                    "Amber (Watchlist)": "#F59E0B",
                    "Green (Healthy)": "#10B981"
                }
            )
            st.plotly_chart(style_plotly(fig_exp, theme, 380), use_container_width=True)

    with st.container(border=True):
        st.markdown("#### Daftar Prioritas Tindakan Kolektibilitas & Restrukturisasi (Top 200 Riskiest Accounts)")
        filtered_table = (
            ews_view[ews_view["Dynamic_EWS_Tier"].isin(tier_filter)]
            .sort_values(by=["Expected_Loss_Exposure", "Predicted_PD"], ascending=False)
            .head(200)
        )

        display_cols = [
            "id", "Dynamic_EWS_Tier", "loan_status", "grade", "loan_amnt",
            "out_prncp", "int_rate", "annual_inc", "Post_Loan_DTI", "fico_score",
            "revol_util", "Predicted_PD", "Internal_Credit_Score", "Expected_Loss_Exposure"
        ]
        st.dataframe(
            filtered_table[display_cols].style.format({
                "loan_amnt": "${:,.0f}",
                "out_prncp": "${:,.2f}",
                "int_rate": "{:.2f}%",
                "annual_inc": "${:,.0f}",
                "Post_Loan_DTI": "{:.1f}%",
                "fico_score": "{:.0f}",
                "revol_util": "{:.1f}%",
                "Predicted_PD": "{:.2%}",
                "Expected_Loss_Exposure": "${:,.2f}"
            }),
            use_container_width=True,
            height=400,
            hide_index=True
        )

        csv_ews = filtered_table[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Ekspor Daftar Prioritas Penagihan EWS (.CSV)",
            data=csv_ews,
            file_name="ews_priority_watchlist.csv",
            mime="text/csv"
        )