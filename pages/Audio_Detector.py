# ============================
#  FINAL FIXED AUDIO_DETECTOR PAGE
#  - DB insert fixed
#  - Spectrogram restored
#  - Slider logic fixed (your logic)
#  - UI intact
# ============================

import streamlit as st
from pathlib import Path
import tempfile
import time
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audio_detector import AudioDeepfakeDetector    # backend  ✔

# ------------------------------------------
# 🔥 DB INSERT FIXED — MATCHES YOUR SCHEMA
# ------------------------------------------
def save_audio_to_db(db_cfg, filename, result):
    """Insert cleaned detection row into MySQL (matches your table exactly)"""
    try:
        import mysql.connector
    except:
        st.error("mysql-connector-python missing")
        return False

    try:
        conn = mysql.connector.connect(**db_cfg)
        cur = conn.cursor()

        q = """
            INSERT INTO audio_detections
            (filename, prediction, real_prob, fake_prob, notes)
            VALUES (%s, %s, %s, %s, %s)
        """

        cur.execute(q, (
            filename,
            str(result.get("prediction", "ERROR"))[:20],
            float(result.get("real_prob", 0)),
            float(result.get("fake_prob", 0)),
            str(result.get("notes", ""))[:250]
        ))

        conn.commit()
        cur.close()
        conn.close()
        return True

    except Exception as e:
        st.error(f"DB Error: {e}")
        return False


# ------------------------------------------
# 🔥 MAIN RENDER FUNCTION
# ------------------------------------------
def render(model_name, process_size, min_conf, db_cfg):

    st.title("🎤 Audio Deepfake Detector")

    if "audio_logs" not in st.session_state:
        st.session_state["audio_logs"] = []

    uploaded = st.file_uploader("Upload `.wav/.mp3/.m4a`", type=["wav", "mp3", "m4a"])

    # Sensitivity slider
    st.subheader("Fake Detection Sensitivity")
    st.caption("Lower = more fake-sensitive | Higher = more real-sensitive")
    threshold = st.slider("Threshold", 0.10, 1.00, 0.50, 0.01)

    # Sampling rate
    sr_choice = st.selectbox("Sampling Rate (Hz)", [16000, 22050, 44100], index=0)

    # ---------------------
    # Analyze
    # ---------------------
    if st.button("Analyze Audio"):
        if not uploaded:
            st.error("Upload an audio file first.")
            return

        # Save temp file
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
        tmp.write(uploaded.read())
        tmp.flush()
        audio_path = tmp.name

        detector = AudioDeepfakeDetector()

        with st.spinner("Processing..."):
            result = detector.predict(audio_path, sr_choice)

        # Apply your final rule
        real_prob = result.get("real_prob", 0.5)
        prediction = "REAL" if real_prob >= threshold else "FAKE"
        result["prediction"] = prediction
        result["threshold_used"] = threshold
        result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

        # ---------------------
        # Display result
        # ---------------------
        color = "green" if prediction == "REAL" else "red"
        st.markdown(f"## Result: <span style='color:{color}'>{prediction}</span>", unsafe_allow_html=True)

        st.progress(min(max(real_prob, 0), 1))

        st.write(f"Confidence Score: **{real_prob:.3f}**")
        st.write(f"Current Threshold: **{threshold:.2f}**")

        st.json(result)

        # Store session log
        st.session_state["audio_logs"].append(result)

        # Spectrogram — RESTORED 🔥🔥🔥
        import librosa
        import librosa.display

        try:
            y, sr = librosa.load(audio_path, sr=sr_choice)
            fig, ax = plt.subplots(figsize=(10, 3))
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
            img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="log", ax=ax)
            ax.set_title("Spectrogram")
            plt.colorbar(img, ax=ax)
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Spectrogram unavailable: {e}")

        # ---------------------
        # DB buttons
        # ---------------------
        if db_cfg:
            if st.button("Save to MySQL"):
                ok = save_audio_to_db(db_cfg, result["filename"], result)
                if ok:
                    st.success("Saved to MySQL ✔")

            if st.button("Save ALL results to MySQL"):
                count = 0
                for row in st.session_state["audio_logs"]:
                    if save_audio_to_db(db_cfg, row["filename"], row):
                        count += 1
                st.success(f"Inserted {count} rows ✔")

        # Clean temp
        try:
            os.remove(audio_path)
        except:
            pass

    # ---------------------
    # SHOW RECENT LOGS
    # ---------------------
    if st.session_state["audio_logs"]:
        st.subheader("Recent Session Logs")
        st.write(st.session_state["audio_logs"][-10:])
