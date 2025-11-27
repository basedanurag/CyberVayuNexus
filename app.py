# ============================
#   CyberVayuNexus - app.py
#   CLEAN • STABLE • WORKING
# ============================

import streamlit as st
import importlib
import traceback

st.set_page_config(
    page_title="CyberVayuNexus",
    layout="wide"
)

# ---------------------------
# Sidebar Configuration
# ---------------------------
with st.sidebar:

    st.title("⚙️ Settings")

    # == Detector Config ==
    model_name = st.selectbox(
        "YOLO Model",
        ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
        index=2
    )

    process_size = st.select_slider(
        "Process Size",
        options=[320, 480, 640, 896],
        value=640
    )

    min_conf = st.slider(
        "Minimum Confidence",
        0.0, 1.0, 0.25, 0.01
    )

    st.markdown("---")

    # == Database Config ==
    st.header("MySQL Logging")

    db_enable = st.checkbox("Enable MySQL")

    if db_enable:
        db_host = st.text_input("Host", "localhost")
        db_user = st.text_input("User", "root")
        db_pass = st.text_input("Password", type="password")
        db_name = st.text_input("Database", "cybervayu")

        db_cfg = {
            "host": db_host,
            "user": db_user,
            "password": db_pass,
            "database": db_name
        }
    else:
        db_cfg = None

    st.markdown("---")

    # == Navigation ==
    st.header("Navigation")

    page = st.radio(
        "Choose Page",
        [
            "Drone Detector",
            "Audio Detector",
            "DB Viewer"
        ]
    )

# ---------------------------
# Page Import Helper
# ---------------------------
page_map = {
    "Drone Detector": "Drone_Detector",
    "Audio Detector": "Audio_Detector",
    "DB Viewer": "Database_Viewer",
}


def load_page(name):
    try:
        return importlib.import_module(f"pages.{name}")
    except Exception as e:
        st.error(f"Failed to load page: {name}")
        st.exception(e)
        return None


# ---------------------------
# Page Loader
# ---------------------------
module_name = page_map.get(page)
module = load_page(module_name)

if module:
    try:
        # FINAL correct signature → DO NOT CHANGE
        module.render(model_name, process_size, min_conf, db_cfg)
    except Exception:
        st.error("Page crashed while rendering.")
        st.exception(traceback.format_exc())
