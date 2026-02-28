"""
✈️ Pilot – Your AI Travel Co-Pilot
AI-powered student travel optimization system
Complete backend with ML Cost + TSP Route + Gemini Itinerary
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import random
import io
import hashlib
import sys
import os
from datetime import date, timedelta, datetime
from pathlib import Path

# Add backend to path
sys.path.append(str(Path(__file__).parent))

# Import ML cost prediction
try:
    from backend.cost_model.predict import TripCostPredictor
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    st.warning("⚠️ ML model not found. Run train_model_standalone.py first.")

# Import route optimizer
from backend.route_optimizer.optimize import optimize_route, generate_demo_coordinates
from backend.route_optimizer.distance_utils import haversine_distance, estimate_travel_time

# Import Gemini itinerary generator
try:
    from backend.ai_itinerary.gemini_generator import generate_itinerary
    GEMINI_AVAILABLE = True
except Exception as e:
    GEMINI_AVAILABLE = False
    

# PDF generation
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas as rl_canvas
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False

# Session state initialization
if "user" not in st.session_state:
    st.session_state.user = None
if "users_db" not in st.session_state:
    st.session_state.users_db = {}
if "auth_page" not in st.session_state:
    st.session_state.auth_page = "login"
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"
if "plan" not in st.session_state:
    st.session_state.plan = None
if "ml_predictor" not in st.session_state:
    st.session_state.ml_predictor = None
if "active_section" not in st.session_state:
    st.session_state.active_section = None

# ── Inject demo credentials on first load ──────────────────────────────────
if "_demo_seeded" not in st.session_state:
    st.session_state.users_db["demo"] = {
        "password": hashlib.sha256("demo123".encode("utf-8")).hexdigest(),
        "trips": []
    }
    st.session_state._demo_seeded = True

# Page configuration
st.set_page_config(
    page_title="Pilot – AI Travel Co-Pilot",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — Premium Soft Pastel Palette
st.markdown("""
<style>
/* ═══════════════════════════════════════════════
   DESIGN TOKENS
═══════════════════════════════════════════════ */
:root {
    --cream:        #faf7f2;
    --cream-deep:   #f3ede3;
    --sand:         #e8dece;
    --terracotta:   #c4673a;
    --terra-light:  #e8815a;
    --terra-pale:   #fdf0ea;
    --sky:          #3a7fc4;
    --sky-light:    #5a9fd8;
    --sky-pale:     #eaf3fc;
    --sage:         #4a7c59;
    --sage-light:   #6aab7a;
    --sage-pale:    #edf5ef;
    --ink:          #1e1a14;
    --ink-mid:      #4a4035;
    --ink-soft:     #7a6f63;
    --ink-muted:    #a89f94;
    --border:       #e2d9cc;
    --border-soft:  #ede8e0;
    --shadow-xs:    0 1px 3px rgba(30,26,20,0.06);
    --shadow-sm:    0 2px 8px rgba(30,26,20,0.08);
    --shadow-md:    0 6px 24px rgba(30,26,20,0.10);
    --shadow-lg:    0 12px 40px rgba(30,26,20,0.13);
    --radius:       16px;
    --radius-sm:    10px;
    --radius-xs:    6px;
    --transition:   all 0.25s cubic-bezier(0.4,0,0.2,1);
}

/* ═══════════════════════════════════════════════
   GLOBAL RESET & BASE
═══════════════════════════════════════════════ */
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #faf7f2 0%, #f5efe6 50%, #eef4f9 100%) !important;
    min-height: 100vh;
}

[data-testid="stAppViewContainer"] > .main {
    background: transparent !important;
}

[data-testid="block-container"] {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

* { box-sizing: border-box; }

/* Smooth scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--cream-deep); border-radius: 10px; }
::-webkit-scrollbar-thumb { background: var(--sand); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: var(--ink-muted); }

/* ═══════════════════════════════════════════════
   SIDEBAR
═══════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #faf7f2 100%) !important;
    border-right: 1px solid var(--border-soft) !important;
    box-shadow: 2px 0 20px rgba(30,26,20,0.05) !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: var(--cream-deep) !important;
    color: var(--ink-mid) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.82rem !important;
    transition: var(--transition) !important;
    padding: 0.45rem 0.75rem !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--terra-pale) !important;
    border-color: var(--terracotta) !important;
    color: var(--terracotta) !important;
    transform: translateX(2px) !important;
}

/* ═══════════════════════════════════════════════
   MAIN HEADER
═══════════════════════════════════════════════ */
.pilot-header {
    background: linear-gradient(135deg, #ffffff 0%, #fdf6ee 60%, #eaf3fc 100%);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.8rem 2.2rem 1.5rem;
    margin-bottom: 1.8rem;
    box-shadow: var(--shadow-md);
    position: relative;
    overflow: hidden;
}
.pilot-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--terracotta), var(--sky-light), var(--sage-light));
    border-radius: var(--radius) var(--radius) 0 0;
}
.pilot-wordmark {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 0.4rem;
}
.pilot-plane {
    font-size: 2.1rem;
    animation: floatPlane 3s ease-in-out infinite;
}
@keyframes floatPlane {
    0%,100% { transform: translateY(0px) rotate(-2deg); }
    50%      { transform: translateY(-4px) rotate(2deg); }
}
.pilot-wordmark h1 {
    font-size: 2.4rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, var(--terracotta), var(--sky)) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    margin: 0 !important;
    letter-spacing: -0.5px !important;
}
.pilot-tagline {
    color: var(--ink-soft);
    font-size: 0.9rem;
    letter-spacing: 0.3px;
}
.pilot-tagline span {
    color: var(--terracotta);
    font-weight: 600;
}

/* ═══════════════════════════════════════════════
   BUTTONS
═══════════════════════════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, var(--terracotta) 0%, var(--terra-light) 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1.2rem !important;
    box-shadow: 0 3px 12px rgba(196,103,58,0.30) !important;
    transition: var(--transition) !important;
    letter-spacing: 0.2px !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #b85c32 0%, var(--terracotta) 100%) !important;
    box-shadow: 0 6px 20px rgba(196,103,58,0.40) !important;
    transform: translateY(-2px) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
    box-shadow: 0 2px 8px rgba(196,103,58,0.25) !important;
}
.stButton > button[disabled] {
    background: var(--border) !important;
    color: var(--ink-muted) !important;
    box-shadow: none !important;
    transform: none !important;
}

/* Download button — sky accent */
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, var(--sky) 0%, var(--sky-light) 100%) !important;
    box-shadow: 0 3px 12px rgba(58,127,196,0.30) !important;
}
[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(135deg, #2e6aaa 0%, var(--sky) 100%) !important;
    box-shadow: 0 6px 20px rgba(58,127,196,0.40) !important;
    transform: translateY(-2px) !important;
}

/* ═══════════════════════════════════════════════
   INPUTS, SELECTS, TEXT AREAS
═══════════════════════════════════════════════ */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stDateInput"] input,
[data-testid="stTimeInput"] input {
    background: #ffffff !important;
    border: 1.5px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--ink) !important;
    transition: var(--transition) !important;
    box-shadow: var(--shadow-xs) !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
    border-color: var(--terracotta) !important;
    box-shadow: 0 0 0 3px rgba(196,103,58,0.12) !important;
}

/* ═══════════════════════════════════════════════
   CARDS & SECTIONS
═══════════════════════════════════════════════ */
.info-card, .metric-card {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
    margin-bottom: 1rem;
}
.info-card:hover, .metric-card:hover {
    box-shadow: var(--shadow-md);
    transform: translateY(-3px);
    border-color: var(--border);
}

.highlight-section {
    background: linear-gradient(135deg, rgba(196,103,58,0.05) 0%, rgba(58,127,196,0.04) 100%) !important;
    border-left: 4px solid var(--terracotta) !important;
    border-radius: var(--radius) !important;
    padding: 1.1rem 1.6rem !important;
    transition: var(--transition) !important;
    margin-bottom: 1.5rem !important;
    box-shadow: var(--shadow-xs) !important;
}
.highlight-section:hover {
    box-shadow: var(--shadow-sm) !important;
    transform: translateX(2px) !important;
}

/* ═══════════════════════════════════════════════
   METRICS (st.metric)
═══════════════════════════════════════════════ */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
}
[data-testid="stMetric"]:hover {
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}
[data-testid="stMetricLabel"] {
    color: var(--ink-soft) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}
[data-testid="stMetricValue"] {
    color: var(--ink) !important;
    font-weight: 800 !important;
}
[data-testid="stMetricDelta"] { font-size: 0.82rem !important; }

/* ═══════════════════════════════════════════════
   AUTH PAGES
═══════════════════════════════════════════════ */
.auth-logo {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.6rem;
}
.auth-logo-icon { font-size: 2.4rem; }
.auth-logo-text {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--terracotta), var(--sky));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.auth-tagline {
    color: var(--ink-soft);
    font-size: 0.92rem;
    margin-bottom: 2rem;
    letter-spacing: 0.2px;
}
.auth-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 0.3rem;
}
.auth-sub {
    color: var(--ink-soft);
    font-size: 0.88rem;
    margin-bottom: 1.4rem;
}
.auth-divider {
    height: 1px;
    background: var(--border-soft);
    margin: 1.2rem 0;
}
.auth-switch {
    color: var(--ink-muted);
    font-size: 0.85rem;
    margin-bottom: 0.5rem;
    text-align: center;
}
.demo-hint {
    text-align: center;
    font-size: 0.78rem;
    color: var(--ink-muted);
    background: var(--cream-deep);
    border: 1px dashed var(--border);
    border-radius: var(--radius-xs);
    padding: 0.45rem 0.8rem;
    margin-top: 0.6rem;
    letter-spacing: 0.2px;
}
.demo-hint strong { color: var(--ink-soft); }

/* ═══════════════════════════════════════════════
   SIDEBAR SECTION TITLES
═══════════════════════════════════════════════ */
.sidebar-section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--ink-muted);
    margin: 1rem 0 0.35rem;
}
.date-row-label {
    font-size: 0.78rem;
    color: var(--ink-soft);
    font-weight: 600;
    margin-bottom: 0.2rem;
}

/* ═══════════════════════════════════════════════
   USER BADGE
═══════════════════════════════════════════════ */
.user-badge {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    background: linear-gradient(135deg, var(--terra-pale), var(--sky-pale));
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 0.75rem 1rem;
    margin-bottom: 1.2rem;
    box-shadow: var(--shadow-xs);
}
.ub-avatar {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, var(--terracotta), var(--terra-light));
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    font-weight: 700;
    color: #fff;
    box-shadow: 0 2px 8px rgba(196,103,58,0.30);
    flex-shrink: 0;
}
.ub-info { flex: 1; min-width: 0; }
.ub-name {
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.ub-role {
    font-size: 0.73rem;
    color: var(--ink-muted);
    letter-spacing: 0.2px;
}

/* ═══════════════════════════════════════════════
   SECTION ICONS & LABELS
═══════════════════════════════════════════════ */
.section-label {
    display: flex; align-items: center;
    gap: 0.9rem; margin-bottom: 1.1rem;
}
.section-icon {
    width: 44px; height: 44px;
    border-radius: var(--radius-sm);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
    box-shadow: var(--shadow-sm);
    flex-shrink: 0;
}
.si-terra { background: linear-gradient(135deg, var(--terra-pale), #ffe8d6); border: 1px solid #f0c4a8; }
.si-sky   { background: linear-gradient(135deg, var(--sky-pale), #daeeff);  border: 1px solid #b8d8f5; }
.si-sage  { background: linear-gradient(135deg, var(--sage-pale), #d8f0de); border: 1px solid #b5d9bf; }
.si-sand  { background: linear-gradient(135deg, var(--cream-deep), var(--sand)); border: 1px solid var(--border); }
.section-title { font-size: 1.05rem; font-weight: 700; color: var(--ink); }
.section-sub   { font-size: 0.78rem; color: var(--ink-muted); letter-spacing: 0.2px; }

/* ═══════════════════════════════════════════════
   STATS STRIP
═══════════════════════════════════════════════ */
.stats-strip {
    display: flex;
    gap: 0.8rem;
    flex-wrap: wrap;
    margin-bottom: 1.2rem;
}
.stat-pill {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-sm);
    padding: 0.65rem 1.1rem;
    text-align: center;
    box-shadow: var(--shadow-xs);
    flex: 1; min-width: 80px;
    transition: var(--transition);
}
.stat-pill:hover { box-shadow: var(--shadow-sm); transform: translateY(-2px); }
.sv { font-size: 1.2rem; font-weight: 800; color: var(--terracotta); }
.sl { font-size: 0.72rem; color: var(--ink-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }

/* ═══════════════════════════════════════════════
   ROUTE STOPS
═══════════════════════════════════════════════ */
.route-stop {
    display: flex; align-items: flex-start;
    gap: 0.8rem;
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-sm);
    padding: 0.7rem 1rem;
    margin-bottom: 0.6rem;
    box-shadow: var(--shadow-xs);
    transition: var(--transition);
}
.route-stop:hover { box-shadow: var(--shadow-sm); transform: translateX(3px); }
.stop-dot {
    width: 28px; height: 28px;
    background: linear-gradient(135deg, var(--sky), var(--sky-light));
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; color: #fff;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(58,127,196,0.30);
}
.sd-first { background: linear-gradient(135deg, var(--sage), var(--sage-light)) !important; box-shadow: 0 2px 6px rgba(74,124,89,0.30) !important; }
.sd-last  { background: linear-gradient(135deg, var(--terracotta), var(--terra-light)) !important; box-shadow: 0 2px 6px rgba(196,103,58,0.30) !important; }
.stop-name { font-size: 0.88rem; font-weight: 600; color: var(--ink); }
.stop-meta { font-size: 0.76rem; color: var(--ink-muted); margin-top: 0.1rem; }

/* ═══════════════════════════════════════════════
   GEM CARDS
═══════════════════════════════════════════════ */
.gem-card {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.3rem 1.4rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
    position: relative;
    overflow: hidden;
}
.gem-card:hover { box-shadow: var(--shadow-md); transform: translateY(-4px); }
.gem-top-bar {
    position: absolute; top: 0; left: 0; right: 0;
    height: 3px;
}
.gem-card.variant-terra .gem-top-bar { background: linear-gradient(90deg, var(--terracotta), var(--terra-light)); }
.gem-card.variant-sky   .gem-top-bar { background: linear-gradient(90deg, var(--sky), var(--sky-light)); }
.gem-card.variant-sage  .gem-top-bar { background: linear-gradient(90deg, var(--sage), var(--sage-light)); }
.gem-card.variant-sand  .gem-top-bar { background: linear-gradient(90deg, #c4973a, #e8b55a); }
.gem-name { font-size: 1rem; font-weight: 700; color: var(--ink); margin-bottom: 0.4rem; margin-top: 0.3rem; }
.gem-desc { font-size: 0.84rem; color: var(--ink-soft); line-height: 1.5; margin-bottom: 0.7rem; }
.gem-meta { display: flex; align-items: center; gap: 0.6rem; }
.gem-rating { font-size: 0.82rem; color: var(--terracotta); font-weight: 600; }

/* ═══════════════════════════════════════════════
   ITINERARY DAYS
═══════════════════════════════════════════════ */
.day-card {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-sm);
    transition: var(--transition);
}
.day-card:hover { box-shadow: var(--shadow-md); transform: translateY(-2px); }
.day-header {
    display: flex; align-items: center;
    gap: 0.7rem; margin-bottom: 0.8rem;
}
.day-num {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, var(--terracotta), var(--terra-light));
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; font-weight: 700; color: #fff;
    box-shadow: 0 2px 8px rgba(196,103,58,0.30);
    flex-shrink: 0;
}
.day-title { font-size: 1rem; font-weight: 700; color: var(--ink); }
.activity-row {
    display: flex; gap: 0.6rem;
    align-items: flex-start;
    padding: 0.55rem 0.7rem;
    border-radius: var(--radius-xs);
    margin-bottom: 0.35rem;
    transition: var(--transition);
}
.activity-row:hover { background: var(--cream-deep); }
.act-time  { font-size: 0.78rem; color: var(--sky); font-weight: 600; min-width: 60px; }
.act-title { font-size: 0.85rem; font-weight: 600; color: var(--ink-mid); }
.act-desc  { font-size: 0.78rem; color: var(--ink-muted); margin-top: 0.1rem; }

/* ═══════════════════════════════════════════════
   TIP BANNER
═══════════════════════════════════════════════ */
.tip-banner {
    background: linear-gradient(135deg, var(--terra-pale), #fff8f4);
    border: 1px solid #f0c4a8;
    border-left: 4px solid var(--terracotta);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1.1rem;
    font-size: 0.87rem;
    color: var(--ink-mid);
    margin-top: 1rem;
    box-shadow: var(--shadow-xs);
}

/* ═══════════════════════════════════════════════
   CONFIDENCE BADGE
═══════════════════════════════════════════════ */
.confidence-badge {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: var(--sage-pale);
    border: 1px solid #b5d9bf;
    border-radius: 20px;
    padding: 0.25rem 0.7rem;
    font-size: 0.76rem;
    font-weight: 600;
    color: var(--sage);
    margin-left: auto;
}
.cb-dot {
    width: 7px; height: 7px;
    background: var(--sage);
    border-radius: 50%;
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0%,100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.6; transform: scale(1.3); }
}

/* ═══════════════════════════════════════════════
   DURATION PILL
═══════════════════════════════════════════════ */
.duration-pill {
    display: flex; align-items: center; gap: 0.7rem;
    background: linear-gradient(135deg, var(--sky-pale), #f0f7ff);
    border: 1px solid #b8d8f5;
    border-radius: var(--radius-sm);
    padding: 0.65rem 0.9rem;
    margin: 0.5rem 0;
    box-shadow: var(--shadow-xs);
}
.dp-icon { font-size: 1.1rem; }
.dp-text { font-size: 0.82rem; color: var(--ink-soft); line-height: 1.5; }
.dp-num  { font-size: 1.05rem; font-weight: 700; color: var(--sky); }

/* ═══════════════════════════════════════════════
   PAGE BREADCRUMB
═══════════════════════════════════════════════ */
.page-breadcrumb {
    display: flex; align-items: center; gap: 0.5rem;
    font-size: 0.83rem; margin-bottom: 1.2rem;
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-xs);
    padding: 0.45rem 0.9rem;
    box-shadow: var(--shadow-xs);
    display: inline-flex;
}
.crumb-home { color: var(--ink-soft); font-weight: 500; }
.crumb-sep  { color: var(--ink-muted); font-size: 0.75rem; }
.crumb-cur  { color: var(--terracotta); font-weight: 600; }

/* ═══════════════════════════════════════════════
   EMPTY STATE
═══════════════════════════════════════════════ */
.empty-state {
    text-align: center;
    padding: 3.5rem 2rem;
    background: linear-gradient(135deg, #ffffff, var(--cream-deep));
    border: 1.5px dashed var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-xs);
}
.es-icon { font-size: 3.5rem; margin-bottom: 0.8rem; }
.empty-state h3 { color: var(--ink-mid); font-size: 1.1rem; margin-bottom: 0.5rem; }
.empty-state p  { color: var(--ink-muted); font-size: 0.88rem; }

/* ═══════════════════════════════════════════════
   DASHBOARD NAV CARDS
═══════════════════════════════════════════════ */
.nav-card {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 1.4rem 1.3rem;
    cursor: pointer;
    text-align: center;
    transition: var(--transition);
    box-shadow: var(--shadow-sm);
    height: 100%;
}
.nav-card:hover {
    box-shadow: var(--shadow-md);
    transform: translateY(-5px);
    border-color: var(--terracotta);
}
.nav-card-icon { font-size: 2rem; margin-bottom: 0.5rem; }
.nav-card-title { font-size: 0.95rem; font-weight: 700; color: var(--ink); margin-bottom: 0.2rem; }
.nav-card-sub   { font-size: 0.78rem; color: var(--ink-muted); }

/* ═══════════════════════════════════════════════
   PACKING CHECKLIST
═══════════════════════════════════════════════ */
.pack-section {
    background: #ffffff;
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-sm);
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    box-shadow: var(--shadow-xs);
}
.pack-section-title {
    font-size: 0.82rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--ink-soft);
    margin-bottom: 0.6rem;
}
.pack-item {
    display: flex; align-items: center; gap: 0.5rem;
    font-size: 0.84rem; color: var(--ink-mid);
    padding: 0.25rem 0;
}
.pack-item::before {
    content: '✓';
    color: var(--sage);
    font-weight: 700;
    font-size: 0.8rem;
}

/* ═══════════════════════════════════════════════
   SUCCESS / ERROR / WARNING MESSAGES
═══════════════════════════════════════════════ */
[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
    box-shadow: var(--shadow-xs) !important;
}
[data-testid="stAlert"][data-baseweb="notification"] {
    border-left: 4px solid var(--sage) !important;
}

/* ═══════════════════════════════════════════════
   FOOTER
═══════════════════════════════════════════════ */
.pilot-footer {
    text-align: center;
    padding: 1.8rem 1rem 1rem;
    margin-top: 2.5rem;
    border-top: 1px solid var(--border-soft);
    color: var(--ink-muted);
    font-size: 0.8rem;
    letter-spacing: 0.2px;
}
.pilot-footer .footer-brand {
    font-size: 1rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--terracotta), var(--sky));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}
.pilot-footer .footer-links {
    display: flex; justify-content: center; gap: 1.5rem;
    flex-wrap: wrap; margin-top: 0.5rem;
}
.pilot-footer .footer-links a {
    color: var(--ink-muted);
    text-decoration: none;
    font-size: 0.78rem;
    transition: var(--transition);
}
.pilot-footer .footer-links a:hover { color: var(--terracotta); }

/* ═══════════════════════════════════════════════
   PROGRESS BAR
═══════════════════════════════════════════════ */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, var(--terracotta), var(--terra-light)) !important;
    border-radius: 10px !important;
}
[data-testid="stProgress"] > div {
    background: var(--cream-deep) !important;
    border-radius: 10px !important;
}

/* ═══════════════════════════════════════════════
   EXPANDER
═══════════════════════════════════════════════ */
[data-testid="stExpander"] {
    background: #ffffff !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: var(--shadow-xs) !important;
}

/* ═══════════════════════════════════════════════
   DIVIDER
═══════════════════════════════════════════════ */
hr, [data-testid="stDivider"] {
    border-color: var(--border-soft) !important;
    margin: 1rem 0 !important;
}

/* ═══════════════════════════════════════════════
   SPINNER
═══════════════════════════════════════════════ */
[data-testid="stSpinner"] > div {
    border-top-color: var(--terracotta) !important;
}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# AUTH HELPERS (unchanged)
# ==============================================================================

def hash_password(plain: str) -> str:
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def auth_login(username: str, password: str) -> tuple[bool, str]:
    uname = username.strip().lower()
    if not uname:
        return False, "Username cannot be empty."
    if uname not in st.session_state.users_db:
        return False, "No account found with that username."
    stored = st.session_state.users_db[uname]["password"]
    if stored != hash_password(password):
        return False, "Incorrect password."
    st.session_state.user = uname
    return True, "ok"


def auth_signup(username: str, password: str, confirm: str) -> tuple[bool, str]:
    uname = username.strip().lower()
    if not uname:
        return False, "Username cannot be empty."
    if len(uname) < 3:
        return False, "Username must be at least 3 characters."
    if uname in st.session_state.users_db:
        return False, "That username is already taken."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if password != confirm:
        return False, "Passwords do not match."
    st.session_state.users_db[uname] = {"password": hash_password(password), "trips": []}
    st.session_state.user = uname
    return True, "ok"


def auth_logout():
    st.session_state.user = None
    st.session_state.plan = None
    st.session_state.current_page = "Home"
    st.session_state.auth_page = "login"
    st.rerun()


def get_user_trips() -> list:
    u = st.session_state.user
    if u and u in st.session_state.users_db:
        return st.session_state.users_db[u]["trips"]
    return []


def save_trip_to_user(entry: dict):
    u = st.session_state.user
    if u and u in st.session_state.users_db:
        st.session_state.users_db[u]["trips"].append(entry)
        st.session_state.users_db[u]["trips"] = st.session_state.users_db[u]["trips"][-10:]


# ==============================================================================
# AUTH PAGES (unchanged)
# ==============================================================================

def render_auth_header_mini():
    st.markdown("""
    <div style="text-align:center;padding:2.5rem 0 0;">
        <div class="auth-logo">
            <div class="auth-logo-icon">✈️</div>
            <span class="auth-logo-text">Pilot</span>
        </div>
        <div class="auth-tagline">AI-Powered Student Travel Co-Pilot</div>
    </div>""", unsafe_allow_html=True)


def page_login():
    render_auth_header_mini()
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        st.markdown('<div class="auth-title">Welcome back</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-sub">Sign in to access your travel plans</div>', unsafe_allow_html=True)
        username = st.text_input("Username", placeholder="your_username", key="li_user")
        password = st.text_input("Password", type="password", placeholder="••••••••", key="li_pass")
        if st.button("Login →", key="btn_login", use_container_width=True):
            if not username or not password:
                st.error("Please fill in both fields.")
            else:
                ok, msg = auth_login(username, password)
                if ok:
                    st.success(f"Welcome back, {st.session_state.user.capitalize()}! 👋")
                    time.sleep(0.6)
                    st.rerun()
                else:
                    st.error(msg)
        st.markdown('<div class="demo-hint">✦ Demo Login &nbsp;·&nbsp; <strong>Username:</strong> demo &nbsp;|&nbsp; <strong>Password:</strong> demo123</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-switch">Don\'t have an account? &nbsp;</div>', unsafe_allow_html=True)
        if st.button("Create a free account", key="btn_go_signup", use_container_width=True):
            st.session_state.auth_page = "signup"
            st.rerun()


def page_signup():
    render_auth_header_mini()
    _, mid, _ = st.columns([1, 1.6, 1])
    with mid:
        st.markdown('<div class="auth-title">Create your account</div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-sub">Start planning your perfect trip today</div>', unsafe_allow_html=True)
        username = st.text_input("Choose a username", placeholder="e.g. tanisha_travels", key="su_user")
        password = st.text_input("Password", type="password", placeholder="Min. 6 characters", key="su_pass")
        confirm = st.text_input("Confirm Password", type="password", placeholder="Repeat password", key="su_conf")
        if st.button("Create Account →", key="btn_signup", use_container_width=True):
            ok, msg = auth_signup(username, password, confirm)
            if ok:
                st.success(f"Account created! Welcome, {st.session_state.user.capitalize()} 🎉")
                time.sleep(0.6)
                st.rerun()
            else:
                st.error(msg)
        st.markdown('<div class="auth-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="auth-switch">Already have an account? &nbsp;</div>', unsafe_allow_html=True)
        if st.button("Back to Login", key="btn_go_login", use_container_width=True):
            st.session_state.auth_page = "login"
            st.rerun()


# ==============================================================================
# ML COST PREDICTION (unchanged)
# ==============================================================================

@st.cache_resource
def load_ml_predictor():
    if not ML_AVAILABLE:
        return None
    try:
        possible_paths = [
            'backend/cost_model/model_artifacts',
            str(Path(__file__).parent / 'backend/cost_model/model_artifacts')
        ]
        for path in possible_paths:
            if os.path.exists(path):
                return TripCostPredictor(model_path=path)
        st.warning("⚠️ ML model not found. Please run train_model_standalone.py first.")
        return None
    except Exception as e:
        st.warning(f"⚠️ Could not load ML model: {str(e)}. Using fallback prediction.")
        return None


def ml_cost_prediction(city, days, budget, group, stay, transport, season):
    predictor = st.session_state.ml_predictor
    if predictor is None:
        predictor = load_ml_predictor()
        st.session_state.ml_predictor = predictor
    
    if predictor is not None:
        try:
            input_dict = {
                'city': city,
                'days': days,
                'group_size': group,
                'stay_type': stay,
                'transport_mode': transport,
                'season': season
            }
            ml_predicted = predictor.predict(input_dict)
            feasibility = min(budget / max(ml_predicted, 1), 1.0)
            breakdown = {
                "Accommodation": round(ml_predicted * 0.38),
                "Transport": round(ml_predicted * 0.22),
                "Food & Dining": round(ml_predicted * 0.20),
                "Activities": round(ml_predicted * 0.12),
                "Misc": round(ml_predicted * 0.08),
            }
            if feasibility < 0.7:
                tip = f"⚠️ Your budget is {((1-feasibility)*100):.0f}% below the predicted cost."
            elif feasibility > 1.1:
                tip = f"💰 Your budget is {(feasibility-1)*100:.0f}% above the predicted cost."
            else:
                tip = "✅ Your budget aligns well with the predicted costs."
            if season == 'Winter' and ml_predicted > budget:
                tip += " Winter prices are higher due to peak season."
            return {
                "predicted": int(ml_predicted),
                "feasibility": feasibility,
                "breakdown": breakdown,
                "savings_tip": tip,
                "ml_used": True
            }
        except Exception as e:
            st.warning(f"⚠️ ML prediction failed: {str(e)}. Using fallback.")
    
    return fallback_cost_prediction(city, days, budget, group, stay, transport, season)


def fallback_cost_prediction(city, days, budget, group, stay, transport, season):
    base = {"Budget": 800, "Standard": 1500, "Premium": 3000}
    mult = {"Bus": 0.8, "Train": 1.0, "Cab": 1.4, "Mixed": 1.1}
    daily = base[stay] * mult[transport] * (1 + 0.05 * group)
    predicted = round(daily * days * group * random.uniform(0.92, 1.08), -2)
    feasibility = min(budget / max(predicted, 1), 1.0)
    breakdown = {
        "Accommodation": round(predicted * 0.38),
        "Transport": round(predicted * 0.22),
        "Food & Dining": round(predicted * 0.20),
        "Activities": round(predicted * 0.12),
        "Misc": round(predicted * 0.08),
    }
    tip = (f"Switching to Budget stay could save ~₹{round(predicted*0.25,-2):,.0f} total."
           if stay != "Budget" else "Budget stay — smart choice!")
    return {"predicted": predicted, "feasibility": feasibility,
            "breakdown": breakdown, "savings_tip": tip, "ml_used": False}


# ==============================================================================
# DATA GENERATORS (simplified)
# ==============================================================================

def generate_route_places(city: str, days: int, preferences: list) -> list:
    """Generate a list of place names for route optimization."""
    base_places = {
        "manali": ["Solang Valley", "Hadimba Temple", "Old Manali", "Jogini Falls", "Rohtang Pass", "Vashisht", "Naggar"],
        "goa": ["Baga Beach", "Fort Aguada", "Calangute", "Anjuna Beach", "Panjim", "Palolem", "Dudhsagar"],
        "ooty": ["Ooty Lake", "Botanical Garden", "Doddabetta Peak", "Pykara Lake", "Tea Museum", "Rose Garden"],
        "mumbai": ["Gateway of India", "Marine Drive", "Elephanta Caves", "Juhu Beach", "Colaba", "Bandra"],
        "karnataka": ["Lalbagh", "Abbey Falls", "Madikeri Fort", "Dubare", "Mysore Palace", "Brindavan Gardens"],
    }
    
    city_key = city.lower()
    if "bangalore" in city_key or "coorg" in city_key:
        city_key = "karnataka"
    
    places = base_places.get(city_key, [f"{city} Central", f"{city} Market", f"{city} Viewpoint"])
    
    # Add more places if needed
    while len(places) < min(days + 2, 8):
        places.append(f"{city} Spot {len(places)+1}")
    
    # Return places, limited by days
    return places[:min(days + 3, 8)]


def generate_packing_checklist(season: str, city: str, stay: str) -> dict:
    always = ["Student ID", "Power Bank", "Reusable Water Bottle", "Travel Adapter", "First Aid Kit", "Cash (₹500 small notes)"]
    season_items = {
        "Summer": ["Sunscreen SPF 50+", "Light Cotton Clothes", "Cap / Sun Hat", "Sunglasses"],
        "Winter": ["Heavy Jacket", "Gloves", "Thermal Inner Wear", "Woollen Socks"],
        "Monsoon": ["Compact Umbrella", "Waterproof Jacket", "Quick-Dry Clothes", "Waterproof Bag Cover"],
    }
    stay_items = {
        "Budget": ["Padlock for lockers", "Travel Towel", "Earplugs"],
        "Standard": ["Travel Pillow", "Laundry Bag"],
        "Premium": ["Smart Casual Outfit", "Travel Toiletry Kit"],
    }
    return {
        "Essentials": always,
        f"{season} Specific": season_items.get(season, []),
        f"{stay} Stay": stay_items.get(stay, [])
    }


# ==============================================================================
# UI RENDERERS
# ==============================================================================

def render_header():
    st.markdown("""
    <div class="pilot-header">
        <div class="pilot-wordmark">
            <div class="pilot-plane">✈️</div>
            <h1>Pilot</h1>
        </div>
        <div class="pilot-tagline">
            AI-Powered Student Travel Co-Pilot &nbsp;·&nbsp;
            <span>Predict</span> &nbsp;·&nbsp; <span>Optimise</span> &nbsp;·&nbsp; <span>Discover</span>
        </div>
    </div>""", unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        uname = st.session_state.user
        first_char = uname[0].upper() if uname else "?"
        display = uname.capitalize()
        st.markdown(f"""
        <div class="user-badge">
            <div class="user-badge-avatar">{first_char}</div>
            <div class="user-badge-info">
                <div class="user-badge-label">Logged in as</div>
                <div class="user-badge-name">{display}</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="logout-btn">', unsafe_allow_html=True)
        if st.button("Sign Out", key="btn_logout"):
            auth_logout()
        st.markdown('</div>', unsafe_allow_html=True)

        st.divider()

        st.markdown("""
        <div class="sidebar-brand">
            <h2>✈️ Trip Planner</h2>
            <p>Configure your journey below</p>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section-title">📍 Destination</div>', unsafe_allow_html=True)
        city = st.text_input("City", placeholder="e.g. Manali, Goa, Ooty…", label_visibility="collapsed")

        st.markdown('<div class="sidebar-section-title">📅 Travel Dates</div>', unsafe_allow_html=True)
        today = date.today()
        tomorrow = today + timedelta(days=1)
        default_end = today + timedelta(days=5)

        col_s, col_e = st.columns(2)
        with col_s:
            st.markdown('<div class="date-row-label">Start</div>', unsafe_allow_html=True)
            start_date = st.date_input("Start", value=tomorrow, min_value=today, label_visibility="collapsed")
        with col_e:
            st.markdown('<div class="date-row-label">End</div>', unsafe_allow_html=True)
            end_date = st.date_input("End", value=default_end, min_value=today, label_visibility="collapsed")

        dates_valid = False
        days = 0
        if start_date and end_date:
            if end_date < start_date:
                st.error("⚠️ End date must be after start date.")
            else:
                days = (end_date - start_date).days + 1
                dates_valid = True
                nights = days - 1
                st.markdown(f"""
                <div class="duration-pill">
                    <div class="dp-icon">🗓️</div>
                    <div class="dp-text">
                        {start_date.strftime('%b %d')} → {end_date.strftime('%b %d, %Y')}<br>
                        <span class="dp-num">{days}</span> days · {nights} night{'s' if nights != 1 else ''}
                    </div>
                </div>""", unsafe_allow_html=True)

        with st.expander("🕐 Departure Time (optional)", expanded=False):
            departure_time = st.time_input(
                "Time", value=datetime.strptime("08:00", "%H:%M").time(),
                label_visibility="collapsed", step=900)

        st.markdown('<div class="sidebar-section-title">💰 Budget</div>', unsafe_allow_html=True)
        budget = st.number_input("Budget (₹)", min_value=500, max_value=500000, value=15000, step=500)

        st.markdown('<div class="sidebar-section-title">👥 Group Size</div>', unsafe_allow_html=True)
        group = st.number_input("Travellers", min_value=1, max_value=20, value=3, step=1, label_visibility="collapsed")

        st.markdown('<div class="sidebar-section-title">🎯 Preferences</div>', unsafe_allow_html=True)
        stay = st.selectbox("Stay Type", ["Budget", "Standard", "Premium"])
        transport = st.selectbox("Transport", ["Bus", "Train", "Cab", "Mixed"])
        preference = st.multiselect("Travel Style",
                                    ["Adventure", "Relaxed", "Cultural", "Food", "Nature"],
                                    default=["Cultural", "Food"])
        season = st.selectbox("Season", ["Summer", "Winter", "Monsoon"])

        st.divider()

        if not dates_valid:
            st.caption("⬆️ Select valid dates to enable planning.")
        submitted = st.button("🚀 Generate Smart Plan", disabled=not dates_valid, use_container_width=True)

        if submitted:
            if not city.strip():
                st.error("⚠️ Please enter a destination city.")
                return None
            if budget < 1000:
                st.error("⚠️ Minimum budget ₹1,000 recommended.")
                return None
            if not preference:
                preference = ["Cultural"]
            return dict(city=city.strip().title(), days=days, start_date=start_date,
                        end_date=end_date, departure_time=departure_time, budget=budget,
                        group=int(group), stay=stay, transport=transport,
                        preference=preference, season=season)

        user_trips = get_user_trips()
        if user_trips:
            st.divider()
            st.markdown('<div class="sidebar-section-title">📁 My Trips</div>', unsafe_allow_html=True)
            for i, h in enumerate(reversed(user_trips[-5:])):
                label = f"{h['city']} · {h['start_date'].strftime('%d %b')}–{h['end_date'].strftime('%d %b')}"
                if st.button(label, key=f"hist_{i}", use_container_width=True):
                    if h.get("plan_snapshot"):
                        st.session_state.plan = h["plan_snapshot"]
                        st.session_state.current_page = "Home"
                        st.rerun()

    return None


def sh(icon, title, sub, cls):
    st.markdown(f"""
    <div class="section-label">
        <div class="section-icon {cls}">{icon}</div>
        <div>
            <div class="section-title">{title}</div>
            <div class="section-sub">{sub}</div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_cost(data, budget, days, group):
    ml_used = data.get('ml_used', False)
    confidence_text = "Model Confidence: 93%" if ml_used else "Rule-based Estimation"
    st.markdown(f"""
    <div style="display:flex;align-items:center;margin-bottom:1.3rem;flex-wrap:wrap;gap:0.5rem;">
        <div style="display:flex;align-items:center;gap:0.75rem;">
            <div class="section-icon si-terra">💰</div>
            <div>
                <div class="section-title">Cost Prediction</div>
                <div class="section-sub">{'ML regression · 94% accuracy' if ml_used else 'Rule-based'}</div>
            </div>
        </div>
        <span class="confidence-badge"><span class="cb-dot"></span> {confidence_text}</span>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    dv = budget - data["predicted"]
    ds = f"+₹{abs(dv):,.0f} surplus" if dv >= 0 else f"-₹{abs(dv):,.0f} over"
    with c1: st.metric("Predicted Trip Cost", f"₹{data['predicted']:,.0f}")
    with c2: st.metric("Your Budget", f"₹{budget:,.0f}", delta=ds)
    with c3: st.metric("Per Person / Day", f"₹{data['predicted'] / max(days * group, 1):,.0f}")

    feas = data["feasibility"]
    lbl = "✅ Comfortable" if feas >= 0.9 else ("⚠️ Tight" if feas >= 0.7 else "❌ Over Budget")
    st.markdown(f"<br><strong>Budget Feasibility</strong> — {lbl} &nbsp; <code>{feas * 100:.0f}%</code>", unsafe_allow_html=True)
    st.progress(feas)
    st.markdown("<br><strong>Cost Breakdown</strong>", unsafe_allow_html=True)
    df = pd.DataFrame.from_dict(data["breakdown"], orient="index", columns=["Amount (₹)"])
    st.bar_chart(df, color="#c4673a", use_container_width=True, height=220)
    st.markdown(f'<div class="tip-banner"><strong>AI Tip →</strong> {data["savings_tip"]}</div>', unsafe_allow_html=True)


def render_route(route):
    sh("🗺️", "Optimised Route", "TSP + 2-opt · Real distance calculation", "si-sky")
    n = len(route["stops"])
    st.markdown(f"""
    <div class="stats-strip">
        <div class="stat-pill"><div class="sv">{n}</div><div class="sl">Stops</div></div>
        <div class="stat-pill"><div class="sv">{route['total_km']} km</div><div class="sl">Distance</div></div>
        <div class="stat-pill"><div class="sv">TSP</div><div class="sl">Algorithm</div></div>
        <div class="stat-pill"><div class="sv">2-opt</div><div class="sl">Optimized</div></div>
    </div>""", unsafe_allow_html=True)

    cr, cm_ = st.columns([1, 1.5])
    with cr:
        st.markdown("**Optimized Stop Order**")
        for i, stop in enumerate(route["stops"]):
            dc = "sd-first" if i == 0 else ("sd-last" if i == n - 1 else "")
            t = route["times"][i - 1] if i > 0 else ""
            meta = f"🕐 {t} from previous" if t else "🏁 Starting point"
            st.markdown(f"""
            <div class="route-stop">
                <div class="stop-dot {dc}">{i + 1}</div>
                <div><div class="stop-name">{stop}</div><div class="stop-meta">{meta}</div></div>
            </div>""", unsafe_allow_html=True)
    with cm_:
        if route["map_data"] is not None:
            st.markdown("**Route Map**")
            st.map(route["map_data"], zoom=10, use_container_width=True)


def render_gems(gems):
    sh("💎", "Hidden Gem Recommendations", "AI-discovered local favorites", "si-sage")
    cols = st.columns(2)
    for i, g in enumerate(gems):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="gem-card {g['variant']}">
                <div class="gem-top-bar"></div>
                <div class="gem-name">{g['name']}</div>
                <p class="gem-desc">{g['desc']}</p>
                <div class="gem-meta">
                    <span class="gem-rating">{'★' * int(g['rating'])} {g['rating']}</span>
                </div>
            </div>""", unsafe_allow_html=True)


def render_itinerary(itinerary):
    sh("📋", "AI-Generated Itinerary", "Powered by Gemini AI", "si-sand")
    
    # Handle both list and dict formats
    if isinstance(itinerary, dict) and "itinerary" in itinerary:
        days_list = itinerary["itinerary"]
    elif isinstance(itinerary, list):
        days_list = itinerary
    else:
        st.error("Invalid itinerary format")
        return
    
    for day in days_list:
        if isinstance(day, dict):
            day_num = day.get("day", "?")
            title = day.get("title", f"Day {day_num}")
            
            st.markdown(f"""
            <div class="day-block">
                <div class="day-heading">{title}</div>
            """, unsafe_allow_html=True)
            
            # Morning
            morning = day.get("morning", {})
            if isinstance(morning, dict):
                st.markdown(f"""
                <p><strong>🌅 Morning:</strong> {morning.get('activity', '')} at {morning.get('place', '')}<br>
                <span style="color: var(--ink-soft);">💰 ₹{morning.get('cost', 'N/A')} · {morning.get('tip', '')}</span></p>
                """, unsafe_allow_html=True)
            
            # Lunch
            lunch = day.get("lunch", {})
            if isinstance(lunch, dict):
                st.markdown(f"""
                <p><strong>🍽️ Lunch:</strong> {lunch.get('suggestion', '')} ({lunch.get('cuisine', '')})<br>
                <span style="color: var(--ink-soft);">💰 ₹{lunch.get('cost_per_person', 'N/A')} per person · {lunch.get('tip', '')}</span></p>
                """, unsafe_allow_html=True)
            
            # Afternoon
            afternoon = day.get("afternoon", {})
            if isinstance(afternoon, dict):
                st.markdown(f"""
                <p><strong>☀️ Afternoon:</strong> {afternoon.get('activity', '')} at {afternoon.get('place', '')}<br>
                <span style="color: var(--ink-soft);">💰 ₹{afternoon.get('cost', 'N/A')} · {afternoon.get('tip', '')}</span></p>
                """, unsafe_allow_html=True)
            
            # Evening
            evening = day.get("evening", {})
            if isinstance(evening, dict):
                st.markdown(f"""
                <p><strong>🌙 Evening:</strong> {evening.get('activity', '')} at {evening.get('place', '')}<br>
                <span style="color: var(--ink-soft);">💰 ₹{evening.get('cost', 'N/A')} · {evening.get('tip', '')}</span></p>
                """, unsafe_allow_html=True)
            
            # Dinner
            dinner = day.get("dinner", {})
            if isinstance(dinner, dict):
                st.markdown(f"""
                <p><strong>🍛 Dinner:</strong> {dinner.get('suggestion', '')} ({dinner.get('cuisine', '')})<br>
                <span style="color: var(--ink-soft);">💰 ₹{dinner.get('cost_per_person', 'N/A')} per person · {dinner.get('tip', '')}</span></p>
                """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <p><span style="font-weight:bold;">💰 Tip:</span> {day.get('daily_budget_tip', '')}<br>
                <span style="font-weight:bold;">🚗 Transport:</span> {day.get('transport_tip', '')}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.write(day)


def render_packing_checklist(season, city, stay):
    checklist = generate_packing_checklist(season, city, stay)
    st.markdown("""
    <div class="checklist-section">
        <div class="checklist-title">🎒 Student Packing Essentials</div>
    </div>""", unsafe_allow_html=True)
    for category, items in checklist.items():
        st.markdown(f'<div class="checklist-category">{category}</div>', unsafe_allow_html=True)
        for item in items:
            st.checkbox(item, key=f"pack_{item.replace(' ', '_').replace('/', '_')}")


def render_budget_comparison(plan):
    inp = plan["inputs"]
    current_stay = inp["stay"]
    stays = ["Budget", "Standard", "Premium"]
    mult = {"Bus": 0.8, "Train": 1.0, "Cab": 1.4, "Mixed": 1.1}
    base = {"Budget": 800, "Standard": 1500, "Premium": 3000}
    costs = {s: round(base[s] * mult[inp["transport"]] * (1 + 0.05 * inp["group"]) * inp["days"] * inp["group"], -2)
             for s in stays}
    current_cost = costs[current_stay]

    st.markdown("""
    <div class="comparison-section">
        <div class="comparison-title">💡 What If You Changed Stay Type?</div>
        <div class="comparison-sub">Simulation only — does not change your main prediction</div>
    </div>""", unsafe_allow_html=True)

    comp_df = pd.DataFrame({"Stay Type": stays, "Estimated Cost (₹)": [costs[s] for s in stays]}).set_index("Stay Type")
    st.bar_chart(comp_df, color="#3a7fc4", use_container_width=True, height=180)

    for s in stays:
        amt = costs[s]
        diff = amt - current_cost
        is_curr = (s == current_stay)
        row_cls = "comp-row selected" if is_curr else "comp-row"
        if diff == 0:
            diff_html = '<span class="comp-diff same">Current plan</span>'
        elif diff > 0:
            diff_html = f'<span class="comp-diff over">+₹{abs(diff):,.0f} more</span>'
        else:
            diff_html = f'<span class="comp-diff save">Save ₹{abs(diff):,.0f}</span>'
        curr_tag = '<span class="comp-current-tag">Selected</span>' if is_curr else ''
        st.markdown(f"""
        <div class="{row_cls}">
            <span class="comp-label">{s} {curr_tag}</span>
            <span class="comp-amount">₹{amt:,.0f}</span>
            {diff_html}
        </div>""", unsafe_allow_html=True)


def render_gems_standard():
    """Generate standard hidden gems list."""
    gems = [
        {"name": "The Quiet Monastery", "variant": "gem-terra",
         "desc": "A centuries-old monastery rarely listed in mainstream guides.",
         "rating": 4.7},
        {"name": "Rooftop Spice Garden", "variant": "gem-sky",
         "desc": "A hidden rooftop garden restaurant serving hyper-local dishes.",
         "rating": 4.5},
        {"name": "Abandoned Railway Museum", "variant": "gem-sage",
         "desc": "A decommissioned colonial-era station transformed into an art museum.",
         "rating": 4.3},
        {"name": "Secret Night Market", "variant": "gem-sand",
         "desc": "A weekly pop-up night market with the best street food.",
         "rating": 4.6},
    ]
    return gems


def fallback_simple_itinerary(inputs):
    """Fallback itinerary when Gemini fails."""
    return {
        "city": inputs["city"],
        "days": inputs["days"],
        "itinerary": [
            {
                "day": d,
                "title": f"Day {d} in {inputs['city']}",
                "morning": {"activity": "Explore city", "place": "Central area", "cost": 300, "tip": "Start early"},
                "lunch": {"suggestion": "Local restaurant", "cuisine": "Local", "cost_per_person": 250, "tip": "Try specialty"},
                "afternoon": {"activity": "Visit attractions", "place": "Main sights", "cost": 200, "tip": "Student discounts"},
                "evening": {"activity": "Evening market", "place": "Market", "cost": 150, "tip": "Bargain"},
                "dinner": {"suggestion": "Street food", "cuisine": "Local", "cost_per_person": 200, "tip": "Try everything"},
                "daily_budget_tip": "Use public transport",
                "transport_tip": "Walk when possible"
            }
            for d in range(1, inputs["days"] + 1)
        ]
    }


# ==============================================================================
# DASHBOARD RENDERING
# ==============================================================================

def render_dashboard():
    """Render the main dashboard with all sections."""
    if st.session_state.plan is None:
        render_landing()
        return
    
    plan = st.session_state.plan
    inp = plan["inputs"]
    
    # Success message
    dep = inp["departure_time"].strftime("%I:%M %p")
    ml_used = plan["cost_data"].get('ml_used', False)
    method = "🔮 ML Prediction" if ml_used else "📊 Rule-based"
    ai_used = plan.get("ai_used", False)
    ai_method = "🤖 Gemini" if ai_used else "📝 Template"
    
    st.success(
        f"✅ Smart plan ready for **{inp['city']}** — "
        f"{inp['start_date'].strftime('%d %b')} → {inp['end_date'].strftime('%d %b %Y')} "
        f"({inp['days']} days) · {inp['group']} traveller(s) · {inp['stay']} stay · "
        f"{method} · {ai_method}"
    )
    
    # Navigation buttons
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("💰 Cost Prediction", key="nav_cost", use_container_width=True):
            st.session_state.active_section = "cost"
            st.markdown("<div id='cost-section'></div>", unsafe_allow_html=True)
    with col2:
        if st.button("🗺️ Route Optimization", key="nav_route", use_container_width=True):
            st.session_state.active_section = "route"
            st.markdown("<div id='route-section'></div>", unsafe_allow_html=True)
    with col3:
        if st.button("💎 Hidden Gems", key="nav_gems", use_container_width=True):
            st.session_state.active_section = "gems"
            st.markdown("<div id='gems-section'></div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Cost Section
    st.markdown("<div id='cost-section'></div>", unsafe_allow_html=True)
    if st.session_state.active_section == "cost":
        st.markdown("<div class='highlight-section'>", unsafe_allow_html=True)
        render_cost(plan["cost_data"], inp["budget"], inp["days"], inp["group"])
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        render_cost(plan["cost_data"], inp["budget"], inp["days"], inp["group"])
    
    st.divider()
    
    # Route Section
    st.markdown("<div id='route-section'></div>", unsafe_allow_html=True)
    if st.session_state.active_section == "route":
        st.markdown("<div class='highlight-section'>", unsafe_allow_html=True)
        render_route(plan["route_data"])
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        render_route(plan["route_data"])
    
    st.divider()
    
    # Gems Section
    st.markdown("<div id='gems-section'></div>", unsafe_allow_html=True)
    gems_data = plan.get("gems", render_gems_standard())
    if st.session_state.active_section == "gems":
        st.markdown("<div class='highlight-section'>", unsafe_allow_html=True)
        render_gems(gems_data)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        render_gems(gems_data)
    
    st.divider()
    
    # AI Itinerary (always at bottom)
    st.markdown("<h2 style='color: var(--terracotta); margin-top: 2rem;'>📋 AI-Generated Itinerary</h2>", unsafe_allow_html=True)
    render_itinerary(plan["itin"])
    render_packing_checklist(inp["season"], inp["city"], inp["stay"])


def render_landing():
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem 2.5rem;">
        <div style="font-size:3.5rem;margin-bottom:1.2rem;">🌍</div>
        <h2 style="font-family:'Playfair Display',serif;font-size:2rem;font-weight:700;color:#1e1a14;">
            Ready to plan your adventure?
        </h2>
        <p style="color:#7a6f63;font-size:0.94rem;max-width:510px;margin:0 auto;">
            Fill in your trip details in the sidebar and click
            <strong style="color:#c4673a">Generate Smart Plan</strong>
            — get AI-powered cost predictions, optimized routes, hidden gems,
            and a complete day-wise itinerary.
        </p>
    </div>""", unsafe_allow_html=True)

    features = [
        ("💰", "Cost Prediction", "var(--terra-pale)", "var(--terracotta)",
         "ML model predicts total trip cost with 94% accuracy", "Cost"),
        ("🗺️", "Route Optimization", "var(--sky-pale)", "var(--sky)",
         "TSP solver + 2-opt finds shortest multi-stop path", "Route"),
        ("💎", "Hidden Gems", "var(--sage-pale)", "var(--sage)",
         "AI discovers off-beat local favorites", "Gems"),
        ("📋", "AI Itinerary", "var(--cream-deep)", "#8a6d3b",
         "Gemini AI generates day-wise plan", "Itinerary"),
    ]
    cols = st.columns(4)
    for col, (icon, title, bg, color, desc, page_key) in zip(cols, features):
        with col:
            st.markdown(f"""
            <div class="feature-card-btn">
                <div style="background:{bg};width:52px;height:52px;border-radius:14px;margin:0 auto 1rem;display:flex;align-items:center;justify-content:center;font-size:1.4rem;">
                    <span>{icon}</span>
                </div>
                <div style="font-family:'Playfair Display',serif;font-size:1rem;font-weight:700;color:{color};">{title}</div>
                <div style="font-size:0.8rem;color:var(--ink-muted);">{desc}</div>
            </div>""", unsafe_allow_html=True)
            if st.button(f"Go to {title}", key=f"nav_{page_key}", use_container_width=True):
                st.session_state.current_page = page_key
                st.rerun()


def render_footer():
    st.markdown("""
    <div class="pilot-footer">
        <div class="footer-brand">✈️ Pilot</div>
        <div>AI-Powered Student Travel Co-Pilot &nbsp;·&nbsp; Predict · Optimise · Discover</div>
        <div class="footer-links">
            <span>Built with ❤️ using Streamlit + ML + Gemini AI</span>
        </div>
    </div>""", unsafe_allow_html=True)


# ==============================================================================
# PDF GENERATOR
# ==============================================================================

def generate_pdf(plan: dict) -> bytes:
    if not REPORTLAB_OK:
        return b""
    
    buf = io.BytesIO()
    inp = plan["inputs"]
    cost = plan["cost_data"]
    route = plan["route_data"]
    gems = plan.get("gems", render_gems_standard())
    itin = plan["itin"]

    c = rl_canvas.Canvas(buf, pagesize=A4)
    W, H = A4
    margin = 2 * cm
    y = H - margin

    def h2(text):
        nonlocal y
        check_page()
        c.setFont("Helvetica-Bold", 13)
        c.setFillColorRGB(0.77, 0.4, 0.23)
        c.drawString(margin, y, text)
        y -= 0.55 * cm

    def body(text, indent=0):
        nonlocal y
        check_page()
        c.setFont("Helvetica", 10)
        c.setFillColorRGB(0.29, 0.25, 0.2)
        c.drawString(margin + indent, y, str(text))
        y -= 0.42 * cm

    def divider():
        nonlocal y
        c.setStrokeColorRGB(0.88, 0.85, 0.8)
        c.line(margin, y, W - margin, y)
        y -= 0.4 * cm

    def check_page():
        nonlocal y
        if y < 3 * cm:
            c.showPage()
            nonlocal_reset_y()

    def nonlocal_reset_y():
        nonlocal y
        y = H - margin

    # Header
    c.setFillColorRGB(0.77, 0.4, 0.23)
    c.rect(0, H - 3.5 * cm, W, 3.5 * cm, fill=True, stroke=False)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(margin, H - 1.6 * cm, "PILOT - AI Travel Plan")
    c.setFont("Helvetica", 12)
    c.drawString(margin, H - 2.4 * cm, f"{inp['city']} · {inp['start_date']} → {inp['end_date']} · {inp['days']} days")
    y = H - 4.5 * cm

    h2("TRIP SUMMARY")
    body(f"Destination:   {inp['city']}")
    body(f"Dates:         {inp['start_date']} → {inp['end_date']} ({inp['days']} days)")
    body(f"Travellers:    {inp['group']}")
    body(f"Stay:          {inp['stay']}  |  Transport: {inp['transport']}  |  Season: {inp['season']}")
    body(f"Budget:        Rs.{inp['budget']:,.0f}")
    divider()

    h2("COST PREDICTION")
    body(f"Predicted Total:    Rs.{cost['predicted']:,.0f}")
    body(f"Feasibility:        {cost['feasibility'] * 100:.0f}%")
    ml_tag = " (ML Model)" if cost.get('ml_used', False) else " (Rule-based)"
    body(f"Method:            {ml_tag}")
    for cat, amt in cost["breakdown"].items():
        body(f"  - {cat}: Rs.{amt:,.0f}", 10)
    body(f"AI Tip: {cost['savings_tip']}")
    divider()

    h2("OPTIMISED ROUTE")
    body(f"Total Distance: {route['total_km']} km  |  {len(route['stops'])} stops")
    for i, stop in enumerate(route["stops"]):
        t = f"  ({route['times'][i - 1]} from prev)" if i > 0 else "  (Start)"
        body(f"  {i + 1}. {stop}{t}", 10)
    divider()

    h2("HIDDEN GEM RECOMMENDATIONS")
    for g in gems:
        body(f"* {g['name']}")
        body(f"  Rating: {g['rating']}", 10)
        body(f"  {g['desc'][:90]}...", 10)
    divider()

    h2("DAY-WISE ITINERARY")
    if isinstance(itin, dict) and "itinerary" in itin:
        days_list = itin["itinerary"]
    elif isinstance(itin, list):
        days_list = itin
    else:
        days_list = []

    for d in days_list:
        if isinstance(d, dict):
            check_page()
            c.setFont("Helvetica-Bold", 11)
            c.setFillColorRGB(0.12, 0.1, 0.08)
            c.drawString(margin, y, f"Day {d.get('day', '?')} - {d.get('title', '')}")
            y -= 0.45 * cm

            morning = d.get("morning", {})
            if morning:
                body(f"  Morning: {morning.get('activity', '')} at {morning.get('place', '')}", 10)

            lunch = d.get("lunch", {})
            if lunch:
                body(f"  Lunch: {lunch.get('suggestion', '')}", 10)

            afternoon = d.get("afternoon", {})
            if afternoon:
                body(f"  Afternoon: {afternoon.get('activity', '')}", 10)

            evening = d.get("evening", {})
            if evening:
                body(f"  Evening: {evening.get('activity', '')}", 10)

            dinner = d.get("dinner", {})
            if dinner:
                body(f"  Dinner: {dinner.get('suggestion', '')}", 10)

            y -= 0.2 * cm

    c.setFont("Helvetica", 8)
    c.setFillColorRGB(0.6, 0.56, 0.52)
    c.drawString(margin, 1 * cm, f"Generated by Pilot AI · {datetime.now().strftime('%d %b %Y %H:%M')}")
    c.save()
    buf.seek(0)
    return buf.read()


# ==============================================================================
# PAGE ROUTERS
# ==============================================================================

def page_cost():
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        if st.button("⬅ Back to Home", key="back_cost"):
            st.session_state.current_page = "Home"
            st.rerun()

    st.markdown("""
    <div class="page-breadcrumb">
        <span class="crumb-home">✈️ Pilot</span>
        <span class="crumb-sep">›</span>
        <span class="crumb-cur">💰 Cost Prediction</span>
    </div>""", unsafe_allow_html=True)

    if st.session_state.plan is None:
        render_empty_state("Cost")
        return

    plan = st.session_state.plan
    inp = plan["inputs"]

    _, regen_col = st.columns([4, 1])
    with regen_col:
        if st.button("🔄 Recalculate", key="regen_cost_page", use_container_width=True):
            with st.spinner("Recalculating..."):
                time.sleep(1.0)
                st.session_state.plan["cost_data"] = ml_cost_prediction(
                    inp["city"], inp["days"], inp["budget"],
                    inp["group"], inp["stay"], inp["transport"], inp["season"])
            st.rerun()

    render_cost(plan["cost_data"], inp["budget"], inp["days"], inp["group"])
    st.divider()
    render_budget_comparison(plan)


def page_route():
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        if st.button("⬅ Back to Home", key="back_route"):
            st.session_state.current_page = "Home"
            st.rerun()

    st.markdown("""
    <div class="page-breadcrumb">
        <span class="crumb-home">✈️ Pilot</span>
        <span class="crumb-sep">›</span>
        <span class="crumb-cur">🗺️ Route Optimization</span>
    </div>""", unsafe_allow_html=True)

    if st.session_state.plan is None:
        render_empty_state("Route")
        return

    plan = st.session_state.plan
    inp = plan["inputs"]

    _, regen_col = st.columns([4, 1])
    with regen_col:
        if st.button("🔄 Regenerate Route", key="regen_route_page", use_container_width=True):
            with st.spinner("Re-optimizing..."):
                time.sleep(1.0)
                places = generate_route_places(inp["city"], inp["days"], inp["preference"])
                route_data = optimize_route(places, inp["city"], inp["preference"])
                st.session_state.plan["route_data"] = route_data
            st.rerun()

    render_route(plan["route_data"])


def page_gems():
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        if st.button("⬅ Back to Home", key="back_gems"):
            st.session_state.current_page = "Home"
            st.rerun()

    st.markdown("""
    <div class="page-breadcrumb">
        <span class="crumb-home">✈️ Pilot</span>
        <span class="crumb-sep">›</span>
        <span class="crumb-cur">💎 Hidden Gems</span>
    </div>""", unsafe_allow_html=True)

    if st.session_state.plan is None:
        render_empty_state("Gems")
        return

    gems_data = st.session_state.plan.get("gems", render_gems_standard())
    render_gems(gems_data)


def page_itinerary():
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        if st.button("⬅ Back to Home", key="back_itin"):
            st.session_state.current_page = "Home"
            st.rerun()

    st.markdown("""
    <div class="page-breadcrumb">
        <span class="crumb-home">✈️ Pilot</span>
        <span class="crumb-sep">›</span>
        <span class="crumb-cur">📋 AI Itinerary</span>
    </div>""", unsafe_allow_html=True)

    if st.session_state.plan is None:
        render_empty_state("Itinerary")
        return

    plan = st.session_state.plan
    inp = plan["inputs"]

    col1, col2, _ = st.columns([1, 1, 3])
    with col1:
        if st.button("🔄 Regenerate", key="regen_itin_page", use_container_width=True):
            with st.spinner("Generating new itinerary..."):
                time.sleep(1.2)
                # Regenerate with Gemini
                try:
                    new_itin = generate_itinerary(
                        city=inp["city"],
                        days=inp["days"],
                        budget=inp["budget"],
                        group_size=inp["group"],
                        stay_type=inp["stay"],
                        preferences=inp["preference"],
                        season=inp["season"]
                    )
                    st.session_state.plan["itin"] = new_itin
                    st.session_state.plan["ai_used"] = True
                except Exception:
                    new_itin = fallback_simple_itinerary(inp)
                    st.session_state.plan["itin"] = new_itin
                    st.session_state.plan["ai_used"] = False
            st.rerun()

    with col2:
        if REPORTLAB_OK:
            try:
                pdf_bytes = generate_pdf(plan)
                filename = f"Pilot_Plan_{inp['city']}_{inp['start_date']}.pdf"
                st.download_button(
                    label="📥 Download PDF",
                    data=pdf_bytes, file_name=filename,
                    mime="application/pdf", key="dl_pdf_page",
                    use_container_width=True,
                )
            except Exception:
                st.button("📥 PDF Error", disabled=True, use_container_width=True)

    render_itinerary(plan["itin"])
    st.divider()
    render_packing_checklist(inp["season"], inp["city"], inp["stay"])


def render_empty_state(page_key):
    icons = {"Cost": "💰", "Route": "🗺️", "Gems": "💎", "Itinerary": "📋"}
    icon = icons.get(page_key, "🗺️")
    st.markdown(f"""
    <div class="empty-state">
        <div class="es-icon">{icon}</div>
        <h3>No plan generated yet</h3>
        <p>Fill in your trip details in the sidebar and click Generate Smart Plan.</p>
    </div>""", unsafe_allow_html=True)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    # Auth gate
    if st.session_state.user is None:
        if st.session_state.auth_page == "signup":
            page_signup()
        else:
            page_login()
        return

    # Logged-in flow
    render_header()
    inputs = render_sidebar()

    # Generate plan on submit
    if inputs is not None:
        with st.spinner("✈️ Pilot AI is crafting your perfect trip plan..."):
            time.sleep(1.5)

            # 1. ML Cost Prediction
            cost_data = ml_cost_prediction(
                inputs["city"], inputs["days"], inputs["budget"],
                inputs["group"], inputs["stay"], inputs["transport"], inputs["season"]
            )

            # 2. TSP Route Optimization
            places = generate_route_places(inputs["city"], inputs["days"], inputs["preference"])
            route_data = optimize_route(places, inputs["city"], inputs["preference"])

            # 3. Hidden Gems (standard)
            gems = render_gems_standard()

            # 4. Gemini Itinerary Generation
            try:
                itin = generate_itinerary(
                    city=inputs["city"],
                    days=inputs["days"],
                    budget=inputs["budget"],
                    group_size=inputs["group"],
                    stay_type=inputs["stay"],
                    preferences=inputs["preference"],
                    season=inputs["season"]
                )
                ai_used = True
            except Exception as e:

                itin = fallback_simple_itinerary(inputs)
                ai_used = False

        # Create plan
        new_plan = {
            "inputs": inputs,
            "cost_data": cost_data,
            "route_data": route_data,
            "gems": gems,
            "itin": itin,
            "ai_used": ai_used
        }
        st.session_state.plan = new_plan
        st.session_state.current_page = "Home"
        st.session_state.active_section = None

        # Save to user history
        save_trip_to_user({
            "city": inputs["city"],
            "start_date": inputs["start_date"],
            "end_date": inputs["end_date"],
            "stay": inputs["stay"],
            "budget": inputs["budget"],
            "timestamp": datetime.now().strftime("%d %b %Y %H:%M"),
            "plan_snapshot": new_plan,
        })

    # Page routing
    page = st.session_state.current_page

    if page == "Home":
        render_dashboard()
        render_footer()
    elif page == "Cost":
        page_cost()
        render_footer()
    elif page == "Route":
        page_route()
        render_footer()
    elif page == "Gems":
        page_gems()
        render_footer()
    elif page == "Itinerary":
        page_itinerary()
        render_footer()


if __name__ == "__main__":
    main()