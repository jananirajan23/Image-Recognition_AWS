import os
import io
import sqlite3
import time
from datetime import datetime

import boto3
import pandas as pd
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Config
# ============================================================
def get_secret(key):
    # Works both locally (.env) and on Streamlit Cloud (st.secrets)
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key)

AWS_ACCESS_KEY_ID = get_secret("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = get_secret("AWS_SECRET_ACCESS_KEY")
AWS_REGION = get_secret("AWS_REGION") or "ap-south-1"
S3_BUCKET_NAME = get_secret("S3_BUCKET_NAME")

DB_PATH = "history.db"

st.set_page_config(
    page_title="Field Vision — Image Recognition Log",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

ASSETS_DIR = "assets"

def local_or_fallback_image(filename, fallback_url):
    """
    Looks for a local image in ./assets first (so you can drop in your own,
    well-composed photo). Falls back to a placeholder URL if it's not there yet.
    """
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        import base64
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = filename.split(".")[-1]
        return f"data:image/{ext};base64,{b64}"
    return fallback_url

# ============================================================
# Design system — light blue theme
# Every text color is set explicitly (not inherited) so nothing
# disappears regardless of the visitor's system/browser theme.
# ============================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root{
  --bg:#EAF4FB;
  --bg-panel:#F5FAFE;
  --bg-card:#FFFFFF;
  --blue-100:#D8ECF7;
  --blue-300:#9CCDE8;
  --blue-500:#4FA3D1;
  --blue-700:#2E7CAE;
  --blue-900:#1C4E6E;
  --ink:#173447;
  --ink-soft:#4C6A7C;
  --border:#C7E2F0;
  --yellow:#F5C84C;
}

/* Base canvas */
.stApp { background-color: var(--bg) !important; }

/* Force readable text color everywhere, regardless of system dark/light theme.
   NOTE: intentionally excludes <span>, since Streamlit's icon glyphs (the
   sidebar-collapse arrow, header toolbar icons, uploader "cloud" icon, etc.)
   are rendered as <span> elements using the Material Symbols icon font.
   Forcing font-family on spans breaks those icons and makes their ligature
   names ("keyboard_double_arrow_right", "upload", ...) show up as plain text. */
.stApp, .stApp p, .stApp li, .stApp label, .stMarkdown, .stMarkdown p,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  color: var(--ink) !important;
  font-family: 'Inter', sans-serif;
}

/* Text color only (no font-family swap) for spans so plain text spans still
   read correctly, while icon spans keep their icon font below. */
.stApp span { color: var(--ink) !important; }

/* Explicitly restore Streamlit's icon font wherever an icon glyph lives,
   so material-symbol ligatures render as icons, not literal text. */
.stApp span[data-testid="stIconMaterial"],
.stApp [data-testid="stFileUploaderDropzone"] span,
.stApp [data-testid="stBaseButton-header"] span,
.stApp [data-testid="stHeaderActionElements"] span,
.stApp [data-testid="stToolbar"] span,
.stApp [data-testid="collapsedControl"] span,
.stApp [data-testid="stSidebarCollapseButton"] span,
.stApp [data-testid="stExpander"] summary span svg,
.stApp button span[data-testid="stIconMaterial"] {
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
  color: inherit !important;
}

h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; color: var(--blue-900) !important; font-weight: 600 !important; }
.mono { font-family: 'IBM Plex Mono', monospace; }

#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] { background: transparent !important; visibility: visible !important; }
[data-testid="stToolbar"] { right: 0.5rem !important; }
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] { visibility: visible !important; opacity: 1 !important; }

/* Hero banner */
.hero-banner {
  position: relative; height: 260px; border-radius: 12px; overflow: hidden;
  margin-bottom: 1.8rem; box-shadow: 0 10px 26px rgba(28,78,110,0.22);
}
.hero-banner img { width: 100%; height: 100%; object-fit: cover; object-position: center; filter: saturate(0.9) brightness(0.95); }
.hero-overlay {
  position: absolute; inset: 0;
  background: linear-gradient(180deg, rgba(9,28,42,0.6) 0%, rgba(9,28,42,0.75) 45%, rgba(9,28,42,0.96) 100%);
  display: flex; flex-direction: column; justify-content: flex-end; padding: 1.6rem 2.2rem;
}
.hero-eyebrow {
  font-family: 'IBM Plex Mono', monospace; color: var(--blue-300) !important; font-size: 0.78rem;
  letter-spacing: 3px; text-transform: uppercase; margin-bottom: 0.4rem;
  text-shadow: 0 1px 6px rgba(0,0,0,0.8);
}
.hero-title { color: var(--yellow) !important; font-size: 2.3rem !important; margin: 0; line-height: 1.2;
  text-shadow: 0 2px 6px rgba(0,0,0,0.95), 0 6px 20px rgba(0,0,0,0.75); font-weight: 700 !important; }
.hero-sub { color: #EAF4FB !important; font-size: 1rem !important; max-width: 600px; margin-top: 0.5rem; line-height: 1.5;
  text-shadow: 0 1px 6px rgba(0,0,0,0.8); }

/* Section banners */
.section-banner {
  position: relative; height: 120px; border-radius: 10px; overflow: hidden;
  margin: 1rem 0 1.5rem 0; box-shadow: 0 6px 16px rgba(28,78,110,0.18);
}
.section-banner img { width: 100%; height: 100%; object-fit: cover; object-position: center; filter: saturate(0.9) brightness(0.95); }
.section-banner-overlay {
  position: absolute; inset: 0; background: linear-gradient(90deg, rgba(9,28,42,0.92) 0%, rgba(9,28,42,0.25) 85%);
  display: flex; flex-direction: column; justify-content: center; padding: 0 1.6rem;
}
.section-banner-eyebrow { font-family: 'IBM Plex Mono', monospace; color: var(--blue-300) !important; font-size: 0.7rem; letter-spacing: 2.5px; text-transform: uppercase; }
.section-banner-title { font-family: 'Poppins', sans-serif !important; color: #FFFFFF !important; font-size: 1.4rem !important; font-weight: 700 !important; margin-top: 0.2rem;
  text-shadow: 0 2px 8px rgba(0,0,0,0.5); }

/* Tabs */
button[data-baseweb="tab"] {
  font-family: 'Inter', sans-serif !important; font-size: 0.95rem !important;
  color: var(--ink-soft) !important; font-weight: 500 !important;
}
button[data-baseweb="tab"][aria-selected="true"] { color: var(--blue-700) !important; font-weight: 600 !important; }
div[data-baseweb="tab-highlight"] { background-color: var(--blue-500) !important; }
div[data-baseweb="tab-border"] { background-color: var(--border) !important; }



/* Photo preview card */
.photo-card {
  background: var(--bg-card); padding: 12px; border-radius: 12px;
  box-shadow: 0 8px 20px rgba(28,78,110,0.18); border: 1px solid var(--border);
  margin: 0.6rem 0 1.2rem 0;
}
.photo-card img { width: 100%; border-radius: 8px; display: block; }
.photo-caption {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: var(--ink-soft) !important;
  text-align: center; margin-top: 10px; letter-spacing: 0.5px;
}

/* Detected-label tag */
.label-tag {
  display: inline-flex; align-items: center; gap: 0.7rem; background: var(--bg-card);
  border: 1px solid var(--border); border-left: 5px solid var(--tag-color, var(--blue-500));
  border-radius: 8px; padding: 0.6rem 1rem; margin: 0.35rem 0.5rem 0.35rem 0;
  box-shadow: 0 3px 8px rgba(28,78,110,0.08);
}
.label-name { font-weight: 600 !important; font-size: 1rem !important; color: var(--ink) !important; }
.label-conf {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem !important; color: #FFFFFF !important;
  border-radius: 999px; min-width: 2.6rem; height: 2.6rem; padding: 0 0.5rem;
  display: flex; align-items: center; justify-content: center; background: var(--tag-color, var(--blue-500));
}

/* Stat cards */
.stat-card {
  background: var(--bg-card); border: 1px solid var(--border); border-radius: 10px;
  padding: 1.1rem 1.3rem; box-shadow: 0 4px 12px rgba(28,78,110,0.1);
}
.stat-label { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem !important; text-transform: uppercase;
  letter-spacing: 1.5px; color: var(--ink-soft) !important; }
.stat-value { font-family: 'Poppins', sans-serif !important; font-size: 1.9rem !important; font-weight: 700 !important; color: var(--blue-700) !important; margin-top: 0.2rem; }

/* Buttons (main action buttons only — the uploader's own button is handled separately above) */
div[data-testid="stButton"] > button {
  background: var(--blue-500) !important; color: #FFFFFF !important; border: none !important;
  border-radius: 8px !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important;
  font-size: 0.92rem !important; padding: 0.6rem 1.5rem !important;
  box-shadow: 0 4px 10px rgba(47,128,183,0.35);
}
div[data-testid="stButton"] > button:hover { background: var(--blue-700) !important; }
div[data-testid="stButton"] > button p { color: #FFFFFF !important; }

/* Download button */
.stDownloadButton > button {
  background: var(--blue-700) !important; color: #FFFFFF !important; border-radius: 8px !important;
  font-weight: 600 !important;
}
.stDownloadButton > button p { color: #FFFFFF !important; }

/* Slider / uploader labels */
.stSlider label p, .stFileUploader label p {
  font-family: 'Inter', sans-serif !important; font-size: 0.85rem !important; font-weight: 600 !important;
  color: var(--blue-900) !important;
}
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {
  color: var(--ink-soft) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] { background-color: var(--bg-panel) !important; border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] * { color: var(--ink) !important; }
.sidebar-photo { width: 100%; border-radius: 10px; margin-bottom: 1rem; box-shadow: 0 4px 12px rgba(28,78,110,0.15); }
.sidebar-heading { font-family: 'Poppins', sans-serif !important; font-size: 1.15rem !important; font-weight: 600 !important; color: var(--blue-900) !important; margin-bottom: 0.4rem; }
.sidebar-text {
  font-size: 0.9rem !important; color: var(--ink-soft) !important; line-height: 1.6;
  text-align: justify; text-justify: inter-word;
}
.sidebar-step {
  font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem !important; color: var(--ink-soft) !important;
  padding: 0.4rem 0; border-bottom: 1px solid var(--border);
}

/* Divider */
.field-divider { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

/* Empty state */
.empty-state {
  background: var(--bg-panel); border: 1px dashed var(--blue-300); border-radius: 10px;
  padding: 2.2rem; text-align: center; color: var(--ink-soft) !important; font-size: 0.95rem !important;
  line-height: 1.6;
}

/* Footer */
.field-footer {
  margin-top: 2.8rem; padding-top: 1.3rem; border-top: 1px solid var(--border);
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem !important; color: var(--ink-soft) !important;
  letter-spacing: 0.5px;
}

/* Dataframe container */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; border: 1px solid var(--border); }

/* Alerts (error/warning boxes) keep readable text too */
.stAlert p { color: var(--ink) !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================
# Sidebar — about panel with its own photograph
# ============================================================
with st.sidebar:
    st.markdown(
        f'<img class="sidebar-photo" src="{local_or_fallback_image("sidebar.jpg", "https://picsum.photos/id/96/500/300")}" alt="Field kit" />',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-heading">About this log</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-text">Every photograph submitted here passes through Amazon Rekognition, '
        'which reads back what it recognises with a confidence score. Nothing is guessed — '
        'only what the model can support is catalogued.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="field-divider">', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-heading" style="font-size:1rem;">The AWS behind this</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sidebar-text"><b>Amazon Rekognition</b> is a pre-trained computer vision service. '
        "It's already learned to recognise thousands of objects, scenes, and concepts, so this app never had to "
        'collect a dataset or train a model — it just sends a photo and gets back a ranked list of labels with '
        'confidence scores.<br><br>'
        '<b>Amazon S3</b> is where each photo actually lives. It\'s cloud object storage built for durability and '
        "scale, and Rekognition reads the photo directly from there rather than the app passing image data around "
        "itself — which keeps things fast and secure.</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# Database
# ============================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT,
            label TEXT,
            confidence REAL,
            processing_time REAL,
            timestamp TEXT
        )
    """)
    conn.commit()
    return conn

def save_results(conn, image_name, labels, processing_time):
    ts = datetime.now().isoformat(timespec="seconds")
    rows = [(image_name, l["Name"], l["Confidence"], processing_time, ts) for l in labels]
    conn.executemany(
        "INSERT INTO history (image_name, label, confidence, processing_time, timestamp) VALUES (?,?,?,?,?)",
        rows,
    )
    conn.commit()

def load_history(conn):
    return pd.read_sql_query("SELECT * FROM history ORDER BY id DESC", conn)

# ============================================================
# AWS
# ============================================================
@st.cache_resource
def get_aws_clients():
    session = boto3.Session(
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
    )
    return session.client("s3"), session.client("rekognition")

def upload_to_s3(s3, file_bytes, filename):
    s3.put_object(Bucket=S3_BUCKET_NAME, Key=filename, Body=file_bytes)

def detect_labels(rekognition, filename, max_labels=15, min_confidence=50):
    response = rekognition.detect_labels(
        Image={"S3Object": {"Bucket": S3_BUCKET_NAME, "Name": filename}},
        MaxLabels=max_labels,
        MinConfidence=min_confidence,
    )
    return response.get("Labels", [])

def tag_color(confidence):
    if confidence >= 80:
        return "#2E7CAE"   # deep blue — confident
    elif confidence >= 55:
        return "#4FA3D1"   # mid blue — moderate
    return "#9CCDE8"        # light blue — low

def render_label_tags(labels):
    html = ""
    for l in labels:
        color = tag_color(l["Confidence"])
        html += f"""
        <div class="label-tag" style="--tag-color:{color};">
            <span class="label-name">{l['Name']}</span>
            <span class="label-conf">{round(l['Confidence'])}%</span>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)

# ============================================================
# Hero
# ============================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <img src="{local_or_fallback_image("hero.jpg", "https://picsum.photos/id/1015/1400/500")}" alt="Landscape photography" />
        <div class="hero-overlay">
            <div class="hero-eyebrow">Specimen Log · Object Recognition</div>
            <h1 class="hero-title">Field Vision</h1>
            <div class="hero-sub">Upload a photograph. It's identified, catalogued, and logged — powered by Amazon Rekognition and stored in Amazon S3.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

conn = init_db()
tab_analyze, tab_history, tab_stats = st.tabs(["Analyze", "Log Book", "Field Report"])

# ============================================================
# Tab: Analyze
# ============================================================
with tab_analyze:
    st.markdown(
        f"""
        <div class="section-banner">
            <img src="{local_or_fallback_image("analyze.jpg", "https://picsum.photos/id/106/1200/400")}" alt="Forest field, ready for a specimen photograph" />
            <div class="section-banner-overlay">
                <div class="section-banner-eyebrow">Step 01</div>
                <div class="section-banner-title">Submit a photograph</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns([1, 1.1], gap="large")

    with col1:
        uploaded_file = st.file_uploader("Submit a photograph (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        min_conf = st.slider("Minimum confidence to log (%)", 0, 100, 60)

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.markdown('<div class="photo-card">', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown(
                f'<div class="photo-caption">SPECIMEN — {uploaded_file.name}</div></div>',
                unsafe_allow_html=True,
            )

    with col2:
        if uploaded_file is not None:
            analyze_clicked = st.button("Analyze Photograph")
            if analyze_clicked:
                if not S3_BUCKET_NAME or not AWS_ACCESS_KEY_ID:
                    st.error("AWS credentials or bucket name not configured. Check your .env or Streamlit Secrets.")
                else:
                    with st.spinner("Uploading and analyzing the photograph..."):
                        try:
                            s3, rekognition = get_aws_clients()
                            file_bytes = uploaded_file.getvalue()
                            filename = f"{int(time.time())}_{uploaded_file.name}"

                            start = time.time()
                            upload_to_s3(s3, file_bytes, filename)
                            labels = detect_labels(rekognition, filename, min_confidence=min_conf)
                            elapsed = round(time.time() - start, 2)

                            if labels:
                                st.markdown(
                                    f'<p class="mono" style="color:#4C6A7C; font-size:0.9rem;">FOUND {len(labels)} ENTRIES · {elapsed}s</p>',
                                    unsafe_allow_html=True,
                                )
                                render_label_tags(labels)
                                save_results(conn, uploaded_file.name, labels, elapsed)
                            else:
                                st.markdown(
                                    '<div class="empty-state">Nothing logged above this threshold. Lower the confidence slider and try again.</div>',
                                    unsafe_allow_html=True,
                                )
                        except Exception as e:
                            st.error(f"Something went wrong: {e}")
        else:
            st.markdown(
                '<div class="empty-state">No photograph submitted yet.<br>Choose a file on the left to begin cataloguing.</div>',
                unsafe_allow_html=True,
            )

# ============================================================
# Tab: History ("Log Book")
# ============================================================
with tab_history:
    st.markdown(
        f"""
        <div class="section-banner">
            <img src="{local_or_fallback_image("logbook.jpg", "https://picsum.photos/id/24/1200/400")}" alt="Shelves of archived books" />
            <div class="section-banner-overlay">
                <div class="section-banner-eyebrow">Archive</div>
                <div class="section-banner-title">Log Book</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    history_df = load_history(conn)
    if history_df.empty:
        st.markdown(
            '<div class="empty-state">The log book is empty. Analyze a photograph to start a record.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        csv = history_df.to_csv(index=False).encode("utf-8")
        st.download_button("Export Log as CSV", csv, "analysis_history.csv", "text/csv")

# ============================================================
# Tab: Dashboard ("Field Report")
# ============================================================
with tab_stats:
    st.markdown(
        f"""
        <div class="section-banner">
            <img src="{local_or_fallback_image("report.jpg", "https://picsum.photos/id/1040/1200/400")}" alt="Map and compass on a table" />
            <div class="section-banner-overlay">
                <div class="section-banner-eyebrow">Summary</div>
                <div class="section-banner-title">Field Report</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    history_df = load_history(conn)
    if history_df.empty:
        st.markdown(
            '<div class="empty-state">No entries yet — your field report will populate once you start analyzing photographs.</div>',
            unsafe_allow_html=True,
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        stats = [
            ("Total Entries", len(history_df)),
            ("Unique Photographs", history_df["image_name"].nunique()),
            ("Avg Confidence", f"{history_df['confidence'].mean():.1f}%"),
            ("Avg Dev. Time", f"{history_df['processing_time'].mean():.2f}s"),
        ]
        for col, (label, value) in zip([c1, c2, c3, c4], stats):
            col.markdown(
                f'<div class="stat-card"><div class="stat-label">{label}</div><div class="stat-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="field-divider">', unsafe_allow_html=True)
        st.markdown("#### Most Frequently Catalogued")
        top_labels = history_df["label"].value_counts().head(10)
        st.bar_chart(top_labels, color="#2E7CAE")

# ============================================================
# Footer
# ============================================================
st.markdown(
    """
    <div class="field-footer">
        <span>FIELD VISION · SPECIMEN LOG</span>
        <span>BUILT WITH AMAZON REKOGNITION + S3</span>
    </div>
    """,
    unsafe_allow_html=True,
)