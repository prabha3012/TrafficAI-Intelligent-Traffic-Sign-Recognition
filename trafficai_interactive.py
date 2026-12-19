import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import html

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="TrafficAI | Intelligent Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. GTSRB CLASS NAMES
# ============================================================
CLASS_NAMES = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons",
}


SIGN_META = {
    "prohibition": {
        "colour": "#c94b4b", "soft": "#fff0ee", "label": "Prohibitory sign",
        "symbol": "⛔", "action": "This sign restricts or prohibits a particular movement or road user.",
        "advice": "Do not proceed with the restricted action. Check the sign carefully before continuing.",
    },
    "warning": {
        "colour": "#d79a24", "soft": "#fff7e5", "label": "Warning sign",
        "symbol": "⚠", "action": "This sign warns road users about a potential hazard or changing road condition.",
        "advice": "Reduce speed, stay alert and be ready to respond to the hazard ahead.",
    },
    "mandatory": {
        "colour": "#286a9a", "soft": "#edf5fb", "label": "Mandatory direction",
        "symbol": "↗", "action": "This sign gives an instruction that road users must follow.",
        "advice": "Follow the indicated direction or instruction and do not make an unauthorised manoeuvre.",
    },
    "priority": {
        "colour": "#27845e", "soft": "#edf6f0", "label": "Priority / right-of-way",
        "symbol": "◇", "action": "This sign communicates priority or right-of-way at a road section or junction.",
        "advice": "Observe the priority rule, check for other road users and proceed cautiously.",
    },
    "information": {
        "colour": "#53717d", "soft": "#eff4f5", "label": "Information sign",
        "symbol": "i", "action": "This sign provides road information or indicates the end of a restriction.",
        "advice": "Read the information and continue to follow the road layout and other signs.",
    },
}

def sign_group(class_id):
    if class_id in {0,1,2,3,4,5,6,7,8,9,10,15,16,17}:
        return "prohibition"
    if class_id in {18,19,20,21,22,23,24,25,26,27,28,29,30,31}:
        return "warning"
    if class_id in {33,34,35,36,37,38,39,40}:
        return "mandatory"
    if class_id in {11,12,13,14}:
        return "priority"
    return "information"

def sign_symbol(class_id):
    if class_id in {0,1,2,3,4,5,6,7,8}:
        return "30" if class_id == 1 else ("50" if class_id == 2 else "80")
    return {
        9:"🚫", 10:"🚛", 11:"⇧", 12:"◇", 13:"▽", 14:"STOP",
        15:"🚫", 16:"🚚", 17:"⛔", 18:"⚠", 19:"↶", 20:"↷",
        21:"〰", 22:"⌁", 23:"〽", 24:"⇥", 25:"🚧", 26:"🚦",
        27:"🚶", 28:"🚸", 29:"🚲", 30:"❄", 31:"🦌", 32:"—",
        33:"↱", 34:"↰", 35:"↑", 36:"↑↗", 37:"↑↖", 38:"↗",
        39:"↖", 40:"⟳", 41:"↗", 42:"🚛"
    }.get(class_id, "◉")

def sign_explanation(class_id):
    group = SIGN_META[sign_group(class_id)]
    return group


def sign_badge_html(class_id, size=64):
    group = sign_group(class_id)
    symbol = html.escape(str(sign_symbol(class_id)))
    if class_id in {0,1,2,3,4,5,6,7,8}:
        return f'<div class="sign-badge speed" style="width:{size}px;height:{size}px"><span>{symbol}</span></div>'
    if group == "warning":
        return f'<div class="sign-badge warning" style="width:{size}px;height:{size}px"><span>{symbol}</span></div>'
    if group == "mandatory":
        return f'<div class="sign-badge mandatory" style="width:{size}px;height:{size}px"><span>{symbol}</span></div>'
    if group == "priority" and class_id == 13:
        return f'<div class="sign-badge yield" style="width:{size}px;height:{size}px"><span>▽</span></div>'
    if group == "priority" and class_id == 14:
        return f'<div class="sign-badge stop" style="width:{size}px;height:{size}px"><span>STOP</span></div>'
    if group == "priority":
        return f'<div class="sign-badge priority" style="width:{size}px;height:{size}px"><span>{symbol}</span></div>'
    return f'<div class="sign-badge info" style="width:{size}px;height:{size}px"><span>{symbol}</span></div>'

# ============================================================
# 3. MODEL
# ============================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/best_traffic_sign_model.keras")


try:
    model = load_model()
except Exception as exc:
    st.error(
        "The CNN model could not be loaded. Check that "
        "`models/best_traffic_sign_model.keras` exists in your project folder."
    )
    st.exception(exc)
    st.stop()

# ============================================================
# 4. SESSION STATE
# ============================================================
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ============================================================
# 5. CUSTOM DESIGN SYSTEM + ANIMATIONS
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
      --ink:#202a32; --muted:#68747d; --paper:#f3f4f1; --card:#ffffff;
      --line:#dfe4df; --red:#d94b4b; --amber:#e2a52c; --green:#27845e;
      --blue:#315f78; --sidebar:#202b32;
    }
    .stApp {background:var(--paper);color:var(--ink);font-family:'DM Sans',sans-serif;}
    .stApp {--accent:#27845e;--accent-soft:#edf6f0;--accent-ink:#245b43;}
    .theme-prohibition .hero-chip,.theme-prohibition .section-kicker {color:#b94444;}
    .theme-warning .hero-chip,.theme-warning .section-kicker {color:#a87516;}
    .theme-mandatory .hero-chip,.theme-mandatory .section-kicker {color:#286a9a;}
    .theme-priority .hero-chip,.theme-priority .section-kicker {color:#27845e;}
    .theme-information .hero-chip,.theme-information .section-kicker {color:#53717d;}
    .signal-orbit {position:absolute;right:10%;bottom:68px;width:116px;height:116px;border:1px solid #e5e9e5;border-radius:50%;display:grid;place-items:center;color:var(--accent);font-size:42px;animation:orbitBreath 4.5s ease-in-out infinite;}
    .signal-orbit:before,.signal-orbit:after {content:"";position:absolute;border:1px solid #edf0ed;border-radius:50%;inset:12px;}
    .signal-orbit:after {inset:-9px;border-style:dashed;animation:rotateSlow 28s linear infinite;}
    @keyframes orbitBreath {0%,100%{transform:translateY(0) scale(1)}50%{transform:translateY(-5px) scale(1.035)}}
    @keyframes rotateSlow {to{transform:rotate(360deg)}}
    .road-character {position:absolute;bottom:4px;left:-45px;font-size:25px;animation:drive 19s linear infinite;}
    .sign-badge {display:grid;place-items:center;flex:0 0 auto;font-family:'Manrope',sans-serif;font-weight:800;font-size:1.15rem;line-height:1;color:#26343a;background:#fff;box-sizing:border-box;filter:drop-shadow(0 2px 2px rgba(0,0,0,.08));}
    .sign-badge span {display:block;text-align:center;}
    .sign-badge.speed {border:7px solid #c94b4b;border-radius:50%;background:#fff;}
    .sign-badge.warning {background:#fff;border:6px solid #c94b4b;clip-path:polygon(50% 3%,97% 91%,3% 91%);border-radius:0;color:#26343a;}
    .sign-badge.warning span {padding-top:13px;}
    .sign-badge.mandatory {border-radius:50%;background:#286a9a;border:3px solid #fff;outline:2px solid #286a9a;color:#fff;}
    .sign-badge.priority {background:#fff;border:6px solid #27845e;transform:rotate(45deg);border-radius:2px;}
    .sign-badge.priority span {transform:rotate(-45deg);}
    .sign-badge.yield {background:#fff;border:6px solid #c94b4b;clip-path:polygon(3% 4%,97% 4%,50% 96%);color:#c94b4b;}
    .sign-badge.stop {background:#c94b4b;color:#fff;clip-path:polygon(30% 0,70% 0,100% 30%,100% 70%,70% 100%,30% 100%,0 70%,0 30%);font-size:.7rem;}
    .sign-badge.info {border-radius:50%;background:#edf4f5;border:3px solid #53717d;color:#53717d;}
    .guide-symbol {width:64px;height:64px;display:grid;place-items:center;border-radius:50%;font-family:'Manrope';font-size:1.35rem;font-weight:800;background:var(--accent-soft);color:var(--accent);border:3px solid var(--accent);box-shadow:0 3px 0 rgba(0,0,0,.06);transition:transform .2s ease;}
    .guide-symbol.warning {border-radius:10px;transform:rotate(45deg);background:#fff7e5;border-color:#d79a24;color:#a87516;}
    .guide-symbol.warning span {transform:rotate(-45deg);}
    .guide-symbol.mandatory {background:#286a9a;color:#fff;border-color:#286a9a;}
    .guide-symbol.priority {border-radius:8px;transform:rotate(45deg);background:#27845e;color:white;border-color:#27845e;}
    .guide-symbol.priority span {transform:rotate(-45deg);}
    .guide-symbol.information {background:#eff4f5;color:#53717d;border-color:#53717d;}
    .guide-detail {border-left:5px solid var(--accent);background:var(--accent-soft);border-radius:12px;padding:20px;margin:12px 0 22px;animation:detailIn .35s ease both;}
    @keyframes detailIn {from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
    .result-card {border-left-color:var(--accent);background:var(--accent-soft);border-color:color-mix(in srgb,var(--accent) 28%,white);}
    .result-name {color:var(--accent-ink);}
    .result-confidence {color:var(--accent);}
    .stButton > button[kind="secondary"]:focus {outline:2px solid var(--accent);outline-offset:2px;}
    .guide-card {transition:transform .2s ease,box-shadow .2s ease;}
    .guide-card:hover {transform:translateY(-3px);box-shadow:0 9px 22px rgba(28,42,46,.09);}
    .tiny-label {font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;color:#77847f;font-weight:700;}

    [data-testid="stHeader"] {background:rgba(243,244,241,.94);}
    [data-testid="stSidebar"] {background:var(--sidebar);border-right:1px solid #34434b;}
    [data-testid="stSidebar"] * {color:#f1f4f2;}
    /* Keep text readable inside light cards placed in the dark sidebar. */
    [data-testid="stSidebar"] .glass-card,
    [data-testid="stSidebar"] .glass-card * {color:#26343a !important;}
    [data-testid="stSidebar"] .glass-card p {color:#53616a !important;}
    [data-testid="stSidebar"] .glass-card .stat-label {color:#65727a !important;}
    [data-testid="stSidebar"] .glass-card .stat-number {color:#202a32 !important;}
    [data-testid="stSidebar"] [data-testid="stMetricLabel"],
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] *,
    [data-testid="stSidebar"] [data-testid="stMetricValue"],
    [data-testid="stSidebar"] [data-testid="stMetricValue"] *,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color:#26343a !important;}
    [data-testid="stSidebar"] .glass-card b {color:#26343a !important;}
    [data-testid="stSidebar"] .glass-card p {color:#53616a !important;}
    /* Explicit contrast fixes for sidebar card copy and Streamlit metrics. */
    [data-testid="stSidebar"] .glass-card b,
    [data-testid="stSidebar"] .glass-card strong,
    [data-testid="stSidebar"] .glass-card h1,
    [data-testid="stSidebar"] .glass-card h2,
    [data-testid="stSidebar"] .glass-card h3 {color:#26343a !important;}
    [data-testid="stSidebar"] .glass-card p {color:#53616a !important;}
    [data-testid="stSidebar"] [data-testid="stMetricLabel"],
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] *,
    [data-testid="stSidebar"] [data-testid="stMetricValue"],
    [data-testid="stSidebar"] [data-testid="stMetricValue"] *,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color:#26343a !important;
        opacity:1 !important;
    }
    /* The sidebar expand/collapse arrow sits in the top Streamlit toolbar. */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] button *,
    [data-testid="stHeader"] button[aria-label*="sidebar" i],
    [data-testid="stHeader"] button[title*="sidebar" i] {
        color:#26343a !important;
        opacity:1 !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stHeader"] button[aria-label*="sidebar" i] svg,
    [data-testid="stHeader"] button[title*="sidebar" i] svg {
        fill:#26343a !important;
        stroke:#26343a !important;
        opacity:1 !important;
    }
    /* Preserve the three real traffic-light colours in the Signal status card. */
    [data-testid="stSidebar"] .signal-dot {
        display:inline-block; font-size:22px !important; line-height:1;
        opacity:1 !important; -webkit-text-fill-color:currentColor !important;
    }
    [data-testid="stSidebar"] .signal-red {color:#ff4655 !important;}
    [data-testid="stSidebar"] .signal-amber {color:#ffc83d !important;}
    [data-testid="stSidebar"] .signal-green {color:#27d98b !important;}

    /* Make the collapsed-sidebar toggle visible on the pale app header. */
    [data-testid="stSidebarCollapsedControl"] {
        background:#202b32 !important; border:1px solid #34434b !important;
        border-radius:9px !important; opacity:1 !important;
        box-shadow:0 2px 7px rgba(0,0,0,.14) !important;
    }
    [data-testid="stSidebarCollapsedControl"] button {
        background:#202b32 !important; color:#ffffff !important;
        border:0 !important; opacity:1 !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebarCollapsedControl"] svg * {
        color:#ffffff !important; fill:#ffffff !important;
        stroke:#ffffff !important; opacity:1 !important;
    }
    [data-testid="stSidebar"] .brand,
    [data-testid="stSidebar"] .brand * {color:#f1f4f2;}
    .block-container {padding-top:1.8rem;padding-bottom:3rem;max-width:1450px;}
    h1,h2,h3 {font-family:'Manrope',sans-serif !important;letter-spacing:-.035em;color:var(--ink) !important;}
    h1 {font-weight:800 !important;}
    p,li,label {color:#4e5b63;}
    [data-testid="stCaptionContainer"],.stCaption {color:#78838a !important;}
    .brand {display:flex;align-items:center;gap:11px;margin:5px 0 8px;font-family:'Manrope',sans-serif;font-weight:800;font-size:1.25rem;color:#fff;letter-spacing:-.04em;}
    .brand-mark {width:39px;height:39px;border-radius:11px;display:grid;place-items:center;background:#f2f3ef;color:#26343a;border:1px solid #53616a;font-size:20px;}
    .eyebrow {color:#547180;text-transform:uppercase;letter-spacing:.14em;font-size:.69rem;font-weight:700;margin-bottom:9px;}
    .hero {position:relative;overflow:hidden;padding:36px 38px 28px;border-radius:18px;border:1px solid #d8dfda;background:#fff;box-shadow:0 8px 24px rgba(28,42,46,.055);min-height:238px;}
    .hero:after {content:"";position:absolute;right:-90px;top:-140px;width:330px;height:330px;border:1px solid #e9ede9;border-radius:50%;pointer-events:none;}
    .hero h1 {font-size:clamp(2rem,3.6vw,3.1rem);line-height:1.08;margin:0 0 13px;max-width:760px;}
    .hero p {font-size:1rem;max-width:700px;color:#65727a;margin:0;}
    .hero-chip {display:inline-flex;align-items:center;gap:8px;padding:6px 10px;border-radius:5px;background:#edf3ef;border-left:3px solid var(--green);color:#426654;font-size:.7rem;font-weight:700;letter-spacing:.08em;margin-bottom:19px;}
    .signal-wrap {position:absolute;right:8%;top:28px;z-index:1;}
    .traffic-light {width:57px;padding:8px 9px;border-radius:17px;background:#29343a;border:1px solid #59646a;box-shadow:0 7px 16px rgba(0,0,0,.13);}
    .lamp {width:34px;height:34px;border-radius:50%;margin:6px auto;border:3px solid rgba(0,0,0,.14);opacity:.85;}
    .lamp.red {background:var(--red);box-shadow:0 0 10px rgba(217,75,75,.22);}
    .lamp.yellow {background:var(--amber);box-shadow:0 0 10px rgba(226,165,44,.18);}
    .lamp.green {background:var(--green);box-shadow:0 0 10px rgba(39,132,94,.18);}
    .road-strip {height:42px;margin-top:24px;border-radius:7px;position:relative;overflow:hidden;background:#39434a;border:1px solid #59636a;max-width:100%;}
    .road-strip:before {content:"";position:absolute;left:0;right:0;top:19px;border-top:2px dashed rgba(255,255,255,.65);}
    .road-car {position:absolute;top:5px;left:-45px;font-size:25px;animation:drive 19s linear infinite;filter:grayscale(.25);}
    @keyframes drive {from{transform:translateX(-45px)}to{transform:translateX(1100px)}}
    .section-kicker {font-size:.69rem;text-transform:uppercase;letter-spacing:.15em;color:#617b86;font-weight:700;margin:26px 0 8px;}
    .glass-card {background:var(--card);border:1px solid var(--line);border-radius:13px;padding:19px;box-shadow:0 5px 16px rgba(28,42,46,.035);height:100%;transition:transform .18s ease,border-color .18s ease;}
    .glass-card:hover {transform:translateY(-2px);border-color:#b9c8c0;}
    .glass-card h3 {margin:0 0 7px;color:var(--ink);font-size:1rem;}
    .glass-card p {margin:0;color:#718087;font-size:.88rem;}
    .stat-number {font-family:'Manrope';font-size:1.95rem;font-weight:800;color:#26343a;}
    .stat-label {font-size:.7rem;color:#748188;text-transform:uppercase;letter-spacing:.1em;}
    .stat-accent {height:3px;border-radius:8px;margin-top:13px;background:linear-gradient(90deg,var(--green) 0 33%,var(--amber) 33% 66%,var(--red) 66%);}
    .feature-icon {font-size:1.55rem;margin-bottom:9px;color:#385c6a;}
    .result-card {position:relative;overflow:hidden;padding:23px;border-radius:13px;background:#edf4ef;border:1px solid #c9ddd0;border-left:4px solid var(--green);box-shadow:0 5px 16px rgba(28,42,46,.04);}
    .result-name {font-family:'Manrope';font-size:clamp(1.35rem,2vw,1.85rem);font-weight:800;color:#263b32;margin:8px 0;}
    .result-confidence {font-size:2.25rem;font-family:'Manrope';font-weight:800;color:#287b59;}
    .scan-frame {position:relative;overflow:hidden;border-radius:12px;border:1px solid #cbd5d0;}
    .scan-frame:after {content:"";position:absolute;left:0;right:0;height:2px;top:0;background:rgba(39,132,94,.75);box-shadow:0 0 9px rgba(39,132,94,.25);animation:scan 3.8s ease-in-out infinite;pointer-events:none;}
    @keyframes scan {0%{top:0;opacity:0}12%{opacity:.8}88%{opacity:.8}100%{top:100%;opacity:0}}
    .sign-float {display:inline-block;font-size:25px;margin:8px 13px;color:#425b65;animation:gentle 5s ease-in-out infinite;}
    .sign-float:nth-child(2n){animation-delay:-2s}
    @keyframes gentle {0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
    div[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);padding:14px 16px;border-radius:12px;}
    div[data-testid="stMetric"] label {color:#718087 !important;}
    div[data-testid="stMetricValue"] {color:#26343a !important;}
    .stButton > button {border:1px solid #cbd6d0;border-radius:8px;background:#fff;color:#2f4c43;font-weight:700;min-height:42px;transition:all .18s ease;}
    .stButton > button:hover {transform:translateY(-1px);border-color:#6c9b83;background:#f2f7f3;color:#214f3b;box-shadow:0 4px 12px rgba(39,132,94,.08);}
    [data-testid="stFileUploader"] {border:1.5px dashed #9aafa4;border-radius:12px;background:#fff;padding:10px;}
    [data-testid="stProgress"] > div > div {background:var(--green);}
    [data-testid="stRadio"] label {font-weight:500;}
    hr {border-color:#dce2dd !important;}
    .footer {text-align:center;color:#87918e;font-size:.78rem;padding:24px 0 5px;}
    @media(max-width:800px) {.signal-wrap{right:18px;top:18px;transform:scale(.78);transform-origin:top right}.hero{padding:26px 22px}.hero p{max-width:78%}}
    /* Sidebar toggle: make only the > / < arrow icon black. */
    [data-testid="stSidebarCollapsedControl"] button,
    button[data-testid="stSidebarCollapsedControl"],
    [data-testid="stHeader"] button[aria-label="Open sidebar"],
    [data-testid="stHeader"] button[aria-label="Close sidebar"],
    [data-testid="stHeader"] button[title="Open sidebar"],
    [data-testid="stHeader"] button[title="Close sidebar"] {
        color:#000000 !important;
        -webkit-text-fill-color:#000000 !important;
    }
    [data-testid="stSidebarCollapsedControl"] button svg,
    [data-testid="stSidebarCollapsedControl"] button svg *,
    button[data-testid="stSidebarCollapsedControl"] svg,
    button[data-testid="stSidebarCollapsedControl"] svg *,
    [data-testid="stHeader"] button[aria-label="Open sidebar"] svg,
    [data-testid="stHeader"] button[aria-label="Open sidebar"] svg *,
    [data-testid="stHeader"] button[aria-label="Close sidebar"] svg,
    [data-testid="stHeader"] button[aria-label="Close sidebar"] svg *,
    [data-testid="stHeader"] button[title="Open sidebar"] svg,
    [data-testid="stHeader"] button[title="Open sidebar"] svg *,
    [data-testid="stHeader"] button[title="Close sidebar"] svg,
    [data-testid="stHeader"] button[title="Close sidebar"] svg * {
        color:#000000 !important;
        fill:#000000 !important;
        stroke:#000000 !important;
        opacity:1 !important;
    }
    /* High-contrast sidebar expand/collapse chevron (Streamlit header control). */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapsedControl"] button,
    button[data-testid="stSidebarCollapsedControl"],
    [data-testid="stHeader"] button[aria-label*="sidebar" i],
    [data-testid="stHeader"] button[title*="sidebar" i],
    [data-testid="stHeader"] button[data-testid*="header" i] {
        opacity:1 !important;
        color:#111820 !important;
        -webkit-text-fill-color:#111820 !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stSidebarCollapsedControl"] svg *,
    [data-testid="stSidebarCollapsedControl"] button span,
    button[data-testid="stSidebarCollapsedControl"] svg,
    button[data-testid="stSidebarCollapsedControl"] svg *,
    [data-testid="stHeader"] button[aria-label*="sidebar" i] svg,
    [data-testid="stHeader"] button[aria-label*="sidebar" i] svg *,
    [data-testid="stHeader"] button[title*="sidebar" i] svg,
    [data-testid="stHeader"] button[title*="sidebar" i] svg *,
    [data-testid="stHeader"] button[data-testid*="header" i] svg,
    [data-testid="stHeader"] button[data-testid*="header" i] svg * {
        color:#111820 !important;
        fill:#111820 !important;
        stroke:#111820 !important;
        opacity:1 !important;
        filter:brightness(0) !important;
    }
    @media(prefers-reduced-motion:reduce) {*,*::before,*::after{animation-duration:.01ms !important;animation-iteration-count:1 !important;scroll-behavior:auto !important;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 6. REUSABLE UI HELPERS
# ============================================================
def hero(title, subtitle, chip="ROAD SAFETY TOOL", symbol="🚦", theme="priority"):
    st.markdown(
        f"""
        <div class="hero theme-{theme}">
          <div class="signal-orbit">{html.escape(str(symbol))}</div>
          <div class="signal-wrap">
            <div class="traffic-light">
              <div class="lamp red"></div>
              <div class="lamp yellow"></div>
              <div class="lamp green"></div>
            </div>
          </div>
          <div class="hero-chip">● &nbsp;{chip}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
          <div class="road-strip">
            <span class="road-character">🚙</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(label, title):
    st.markdown(
        f'<div class="section-kicker">{label}</div><h2>{title}</h2>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, note, emoji):
    st.markdown(
        f"""
        <div class="glass-card">
          <div class="feature-icon">{emoji}</div>
          <div class="stat-label">{label}</div>
          <div class="stat-number">{value}</div>
          <p>{note}</p>
          <div class="stat-accent"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def predict_image(image):
    resized = image.resize((32, 32))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)
    output = model.predict(array, verbose=0)[0]
    # Softmax outputs are expected from the trained classifier.
    class_id = int(np.argmax(output))
    confidence = float(output[class_id] * 100.0)
    top_ids = np.argsort(output)[-3:][::-1]
    return output, class_id, confidence, top_ids


def apply_theme(theme):
    meta = SIGN_META.get(theme, SIGN_META["priority"])
    st.markdown(
        f"""
        <style>
        .stApp {{--accent:{meta['colour']};--accent-soft:{meta['soft']};--accent-ink:{meta['colour']};}}
        .hero-chip {{background:{meta['soft']};border-left-color:{meta['colour']};color:{meta['colour']};}}
        .section-kicker {{color:{meta['colour']};}}
        .stat-accent {{background:linear-gradient(90deg,{meta['colour']},#d9dfda);}}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">🚦</div>
          <div>Traffic<span style="color:#55c5ff">AI</span></div>
        </div>
        <div class="eyebrow">ROAD SAFETY • SIGN LIBRARY</div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Workspace")
    page = st.radio(
        "Choose a section",
        ["Home", "Recognition", "Analytics", "Traffic Sign Guide", "About"],
        index=["Home", "Recognition", "Analytics", "Traffic Sign Guide", "About"].index(
            st.session_state.page
        ),
        label_visibility="collapsed",
    )
    st.session_state.page = page
    st.markdown("---")
    st.markdown("#### Signal status")
    st.markdown(
        """
        <div class="glass-card" style="padding:14px">
          <div style="display:flex;align-items:center;gap:10px">
            <span class="signal-dot signal-red">●</span>
            <span class="signal-dot signal-amber">●</span>
            <span class="signal-dot signal-green">●</span>
            <b style="font-size:.86rem">Road safety first</b>
          </div>
          <p style="margin-top:8px">Three colours. One shared language on the road.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.metric("Model test accuracy", "96.03%")
    st.caption("Dataset: German Traffic Sign Recognition Benchmark (GTSRB)")
    st.caption("43 traffic sign categories")

active_theme = "priority"
if page == "Recognition" and st.session_state.last_result:
    active_theme = sign_group(st.session_state.last_result["class_id"])
elif page == "Traffic Sign Guide" and st.session_state.get("selected_sign") is not None:
    active_theme = sign_group(st.session_state.selected_sign)
elif page == "Analytics":
    active_theme = "information"
apply_theme(active_theme)

# ============================================================
# 8. HOME
# ============================================================
if page == "Home":
    hero(
        "See the sign. Know the road.",
        "A practical image-classification tool for identifying common road signs. Upload a picture to see the closest matching category.",
        "ROAD SIGN RECOGNITION  /  GTSRB",
        symbol="🚦",
        theme="priority",
    )

    section_title("PLATFORM OVERVIEW", "Road signs, made easier to read")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Traffic sign classes", "43", "GTSRB sign categories supported", "⚠")
    with c2:
        metric_card("Independent test accuracy", "96.03%", "Reported model evaluation accuracy", "◉")
    with c3:
        metric_card("Recognition engine", "CNN", "TensorFlow deep-learning model", "▦")

    section_title("ROAD-SAFETY BASICS", "Three signals. Three different responses.")
    signal_cols = st.columns(3)
    for col, colour, heading, meaning, action in [
        (signal_cols[0], "#c94b4b", "STOP", "A red signal means stop and wait.", "Do not cross the stop line."),
        (signal_cols[1], "#d79a24", "GET READY", "Amber warns that the signal is changing.", "Prepare to stop safely."),
        (signal_cols[2], "#27845e", "GO", "Green permits movement when the way is clear.", "Check the junction before moving."),
    ]:
        with col:
            st.markdown(
                f'<div class="glass-card"><div style="display:flex;align-items:center;gap:12px"><span style="width:16px;height:16px;border-radius:50%;background:{colour};box-shadow:0 0 0 5px {colour}20"></span><b>{heading}</b></div><p style="margin-top:12px">{meaning}</p><p style="margin-top:7px;font-weight:600">{action}</p></div>',
                unsafe_allow_html=True,
            )

    section_title("EXPLORE", "What would you like to do?")
    a, b, c = st.columns(3)
    with a:
        st.markdown(
            '<div class="glass-card"><div class="feature-icon">📷</div><h3>Recognize a sign</h3><p>Upload JPG, PNG or PPM images and view the CNN prediction.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open recognition →", use_container_width=True):
            st.session_state.page = "Recognition"
            st.rerun()
    with b:
        st.markdown(
            '<div class="glass-card"><div class="feature-icon">📊</div><h3>View analytics</h3><p>Review your test history, confidence and prediction distribution.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open analytics →", use_container_width=True):
            st.session_state.page = "Analytics"
            st.rerun()
    with c:
        st.markdown(
            '<div class="glass-card"><div class="feature-icon">🪧</div><h3>Explore sign guide</h3><p>Browse the 43 supported traffic sign classes.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Explore signs →", use_container_width=True):
            st.session_state.page = "Traffic Sign Guide"
            st.rerun()

    st.markdown(
        """
        <div style="text-align:center;margin:30px 0 10px">
          <div class="sign-float">🛑</div><div class="sign-float">🚸</div>
          <div class="sign-float">🚳</div><div class="sign-float">↪️</div>
          <div class="sign-float">🚦</div><div class="sign-float">🚧</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# 9. RECOGNITION
# ============================================================
elif page == "Recognition":
    hero(
        "Traffic sign recognition",
        "Upload a traffic sign image. The CNN will analyse its visual patterns and return the most likely sign category.",
        "IMAGE CLASSIFICATION",
        symbol="📷",
        theme=active_theme,
    )
    section_title("IMAGE INPUT", "Upload your traffic sign")
    uploaded_file = st.file_uploader(
        "Drop an image here or browse your device",
        type=["jpg", "jpeg", "png", "ppm"],
        help="Supported formats: JPG, JPEG, PNG and PPM. Use a clear image with one visible traffic sign.",
        key="traffic_sign_uploader",
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            with st.spinner("🚦 Scanning image and analysing sign patterns..."):
                predictions, predicted_class, confidence, top_ids = predict_image(image)

            group_key = sign_group(predicted_class)
            meta = SIGN_META[group_key]
            apply_theme(group_key)
            result = {
                "filename": uploaded_file.name,
                "class_id": predicted_class,
                "sign": CLASS_NAMES[predicted_class],
                "confidence": confidence,
                "group": group_key,
            }
            st.session_state.last_result = result
            # Add once per newly uploaded filename; reruns do not inflate the count.
            if not any(item["filename"] == uploaded_file.name for item in st.session_state.history):
                st.session_state.history.append(result)

            st.markdown('<div class="section-kicker">ANALYSIS COMPLETE</div>', unsafe_allow_html=True)
            image_col, result_col = st.columns([1.02, 1], gap="large")
            with image_col:
                st.markdown("### 🖼️ Uploaded image")
                st.image(image, use_container_width=True)
                st.caption(f"File: {html.escape(uploaded_file.name)}")
            with result_col:
                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="eyebrow" style="color:{meta['colour']}">✓ {html.escape(meta['label'])}</div>
                      <div style="font-size:.88rem;color:#65746c">PREDICTED TRAFFIC SIGN</div>
                      <div style="display:flex;align-items:center;gap:14px;margin:9px 0">
                        {sign_badge_html(predicted_class, 68)}
                        <div class="result-name">{html.escape(CLASS_NAMES[predicted_class])}</div>
                      </div>
                      <div style="font-size:.8rem;color:#65746c">CNN prediction score</div>
                      <div class="result-confidence">{confidence:.2f}%</div>
                      <div style="color:#65746c;font-size:.82rem">Traffic Sign Class ID: {predicted_class}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(confidence / 100.0, 0.0), 1.0), text="Prediction confidence")
                st.markdown(
                    f"""
                    <div class="guide-detail" style="--accent:{meta['colour']};background:{meta['soft']};border-left-color:{meta['colour']}">
                      <div class="tiny-label">{meta['label']}</div>
                      <div style="display:flex;align-items:center;gap:12px;margin:8px 0">
                        <div style="font-size:2rem">{sign_symbol(predicted_class)}</div>
                        <b style="font-size:1.08rem;color:#26343a">{html.escape(CLASS_NAMES[predicted_class])}</b>
                      </div>
                      <p>{meta['action']}</p>
                      <p><b>What should a driver do?</b> {meta['advice']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption("Model output is decision support, not a substitute for observing official road signs and local traffic rules.")

            section_title("MODEL OUTPUT", "Top 3 prediction results")
            top_cols = st.columns(3)
            rank_colors = ["#27d98b", "#ffc83d", "#48a9ff"]
            for rank, (container, idx) in enumerate(zip(top_cols, top_ids), start=1):
                score = float(predictions[int(idx)] * 100.0)
                with container:
                    st.markdown(
                        f"""
                        <div class="glass-card">
                          <div class="eyebrow">RANK {rank}</div>
                          <h3>{html.escape(CLASS_NAMES[int(idx)])}</h3>
                          <div class="stat-number">{score:.2f}%</div>
                          <div style="height:5px;background:#26394d;border-radius:9px;margin-top:12px;overflow:hidden">
                            <div style="height:5px;width:{min(max(score,0),100):.2f}%;background:{rank_colors[rank-1]};border-radius:9px"></div>
                          </div>
                          <p style="margin-top:10px">Class ID: {int(idx)}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")
    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center;padding:38px 20px">
              <div style="font-size:3.5rem;animation:float 3s ease-in-out infinite">📸</div>
              <h3>Ready when you are</h3>
              <p>Choose a traffic sign image above to start the recognition process.</p>
              <div style="font-size:2rem;margin-top:12px">🚦 🚗 🚸 🛑</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### How it works")
        steps = st.columns(4)
        for col, number, title, description in zip(
            steps,
            ["01", "02", "03", "04"],
            ["Upload", "Preprocess", "Predict", "Review"],
            [
                "Select a sign image.",
                "Resize to 32 × 32 pixels.",
                "CNN evaluates 43 classes.",
                "View confidence and top 3.",
            ],
        ):
            with col:
                st.markdown(
                    f'<div class="glass-card"><div class="eyebrow">STEP {number}</div><h3>{title}</h3><p>{description}</p></div>',
                    unsafe_allow_html=True,
                )

# ============================================================
# 10. ANALYTICS
# ============================================================
elif page == "Analytics":
    hero(
        "Recognition analytics",
        "A quick view of the images you have tested in this app session and the confidence returned by the model.",
        "SESSION REPORT",
        symbol="▥",
        theme="information",
    )
    history = st.session_state.history
    if history:
        df = pd.DataFrame(history)
        avg_conf = float(df["confidence"].mean())
        st.markdown('<div class="section-kicker">SESSION SUMMARY</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Images analysed", len(df))
        m2.metric("Mean model score", f"{avg_conf:.2f}%")
        m3.metric("Unique sign classes", int(df["class_id"].nunique()))

        chart_col1, chart_col2 = st.columns(2, gap="large")
        with chart_col1:
            st.markdown("### Confidence by image")
            fig = px.bar(
                df, x="filename", y="confidence",
                hover_data=["sign", "class_id"],
                labels={"filename": "Uploaded image", "confidence": "Confidence (%)"},
                color="confidence", color_continuous_scale=["#d79a24", "#27845e"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#34434a", coloraxis_showscale=False,
                xaxis_tickangle=-30, margin=dict(l=10,r=10,t=20,b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        with chart_col2:
            st.markdown("### Predicted sign distribution")
            counts = df["sign"].value_counts().reset_index()
            counts.columns = ["sign", "count"]
            fig2 = px.pie(
                counts, names="sign", values="count", hole=.58,
                color_discrete_sequence=["#27845e", "#d79a24", "#c94b4b", "#53717d", "#8b9a92"],
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font_color="#34434a",
                margin=dict(l=10,r=10,t=20,b=10), legend_title_text="",
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Test history")
        display_df = df[["filename", "sign", "class_id", "confidence"]].copy()
        display_df.columns = ["Image", "Predicted sign", "Class ID", "Confidence (%)"]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        if st.button("Clear session analytics"):
            st.session_state.history = []
            st.rerun()
    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center;padding:38px 20px">
              <div style="font-size:3rem">📊</div>
              <h3>Your analytics will appear here</h3>
              <p>Run one or more image predictions to build a session-level test history.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to recognition →"):
            st.session_state.page = "Recognition"
            st.rerun()
    st.caption("Note: These analytics are based only on predictions made during the current Streamlit session. They are not a replacement for an independent test-set evaluation.")

# ============================================================
# 11. TRAFFIC SIGN GUIDE
# ============================================================
elif page == "Traffic Sign Guide":
    hero(
        "Understand the signs around you",
        "Choose a sign category to learn what its shape and colour communicate, then select an individual sign for its meaning.",
        "INTERACTIVE SIGN LIBRARY",
        symbol="🪧",
        theme=active_theme,
    )
    st.markdown(
        """
        <div class="glass-card" style="margin:18px 0">
          <div class="tiny-label">A quick visual language</div>
          <div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:12px">
            <div><b style="color:#c94b4b">Red border / circle</b><p>Restrictions and prohibitions</p></div>
            <div><b style="color:#d79a24">Red-edged triangle</b><p>Warnings and hazards</p></div>
            <div><b style="color:#286a9a">Blue circle</b><p>Mandatory instructions</p></div>
            <div><b style="color:#27845e">Priority signs</b><p>Right-of-way information</p></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    categories = {
        "All signs": list(CLASS_NAMES.keys()),
        "Prohibitory": [0,1,2,3,4,5,6,7,8,9,10,15,16,17],
        "Warning": [18,19,20,21,22,23,24,25,26,27,28,29,30,31],
        "Mandatory": [33,34,35,36,37,38,39,40],
        "Priority": [11,12,13,14],
        "Information": [32,41,42],
    }
    category = st.radio(
        "Filter sign family",
        list(categories.keys()),
        horizontal=True,
        label_visibility="collapsed",
        key="guide_category",
    )
    search = st.text_input("Search sign names", placeholder="Try speed limit, stop, keep left...")
    ids = categories[category]
    filtered = [
        (class_id, CLASS_NAMES[class_id]) for class_id in ids
        if search.lower() in CLASS_NAMES[class_id].lower()
    ]
    st.caption(f"{len(filtered)} signs shown · Select a card to open its explanation")
    cols = st.columns(3)
    for i, (class_id, name) in enumerate(filtered):
        meta = SIGN_META[sign_group(class_id)]
        symbol = sign_symbol(class_id)
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="glass-card guide-card" style="margin-bottom:8px;border-top:3px solid {meta['colour']}">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    {sign_badge_html(class_id, 58)}
                    <span class="tiny-label">CLASS {class_id:02d}</span>
                  </div>
                  <h3 style="margin-top:8px">{html.escape(name)}</h3>
                  <p>{meta['label']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("View sign details", key=f"guide_{class_id}", use_container_width=True):
                st.session_state.selected_sign = class_id
                st.rerun()

    selected = st.session_state.get("selected_sign")
    if selected is not None:
        meta = SIGN_META[sign_group(selected)]
        st.markdown(
            f"""
            <div class="guide-detail" style="--accent:{meta['colour']};background:{meta['soft']};border-left-color:{meta['colour']}">
              <div class="tiny-label">{meta['label']} · CLASS {selected:02d}</div>
              <div style="display:flex;align-items:center;gap:18px;margin:10px 0">
                {sign_badge_html(selected, 76)}
                <div><h2 style="margin:0;color:#26343a !important">{html.escape(CLASS_NAMES[selected])}</h2><p style="margin:4px 0 0">How to interpret this sign</p></div>
              </div>
              <p>{meta['action']}</p>
              <p><b>Driver response:</b> {meta['advice']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Close sign details", key="close_sign_details"):
            st.session_state.selected_sign = None
            st.rerun()

# ============================================================
# 12. ABOUT
# ============================================================
elif page == "About":
    hero(
        "Technology behind TrafficAI",
        "A computer-vision application that classifies traffic sign images using a trained convolutional neural network.",
        "HOW IT WORKS",
        symbol="🛣",
        theme="information",
    )
    section_title("PROJECT STACK", "Built with these technologies")
    techs = [
        ("🐍", "Python", "Core application language"),
        ("🧠", "TensorFlow / Keras", "CNN model loading and inference"),
        ("👁️", "Computer Vision", "Image handling and preprocessing"),
        ("🖥️", "Streamlit", "Interactive web application"),
        ("📊", "Plotly", "Interactive analytics visualisations"),
        ("🎨", "CSS animations", "Traffic-light theme and motion effects"),
    ]
    tech_cols = st.columns(3)
    for i, (icon, name, desc) in enumerate(techs):
        with tech_cols[i % 3]:
            st.markdown(
                f'<div class="glass-card" style="margin-bottom:14px"><div class="feature-icon">{icon}</div><h3>{name}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
    section_title("MODEL DETAILS", "Recognition pipeline")
    st.markdown(
        """
        <div class="glass-card">
          <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:12px;text-align:center">
            <div><div class="feature-icon">📷</div><b>Input image</b><p>JPG / PNG / PPM</p></div>
            <div style="font-size:1.5rem;color:#48a9ff">➜</div>
            <div><div class="feature-icon">🧩</div><b>Preprocessing</b><p>32 × 32 RGB</p></div>
            <div style="font-size:1.5rem;color:#48a9ff">➜</div>
            <div><div class="feature-icon">🧠</div><b>CNN model</b><p>TensorFlow / Keras</p></div>
            <div style="font-size:1.5rem;color:#48a9ff">➜</div>
            <div><div class="feature-icon">🎯</div><b>Prediction</b><p>43 classes</p></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("The displayed 96.03% value is the independent test accuracy supplied for this project. The confidence shown for an uploaded image is the model's score for that individual prediction; it is not the same as overall test accuracy.")

# ============================================================
# 13. FOOTER
# ============================================================
st.markdown(
    """
    <div class="footer">
      🚦 <b>TrafficAI</b> · Intelligent Traffic Sign Recognition System<br>
      Built with Python, TensorFlow, CNN and Streamlit · Read the sign. Respect the road.
    </div>
    """,
    unsafe_allow_html=True,
)
