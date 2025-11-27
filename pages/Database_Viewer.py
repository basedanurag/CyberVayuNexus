# pages/Database_Viewer.py  (FINAL, CLEAN, DB-SAFE)
import streamlit as st
import mysql.connector


def render(model_name, process_size, min_conf, db_cfg):
    st.subheader("📦 Database Viewer")

    # If DB disabled
    if not db_cfg:
        st.warning("MySQL logging is disabled. Enable it from the sidebar.")
        return

    # Try DB connection
    try:
        conn = mysql.connector.connect(**db_cfg)
        cur = conn.cursor(dictionary=True)
    except Exception as e:
        st.error(f"Failed to connect to MySQL: {e}")
        return

    # ======================================
    # OBJECT / DRONE DETECTION LOGS
    # ======================================
    st.markdown("### 🚁 Recent Drone/Object Detections")

    try:
        cur.execute("""
            SELECT 
                id,
                detected_at,
                object_name,
                confidence,
                bbox,
                source,
                frame_no
            FROM detections
            ORDER BY detected_at DESC
            LIMIT 100000
        """)
        rows = cur.fetchall()

        if rows:
            st.table(rows)
        else:
            st.info("No drone/object logs found.")

    except Exception as e:
        st.error(f"Query failed: {e}")

    st.markdown("---")

    # ======================================
    # AUDIO DEEPFAKE LOGS
    # ======================================
    st.markdown("### 🎤 Recent Audio Deepfake Results")

    try:
        cur.execute("""
            SELECT
                id,
                created_at,
                filename,
                prediction,
                real_prob,
                fake_prob,
                notes
            FROM audio_detections
            ORDER BY created_at DESC
            LIMIT 50000000000
        """)
        rows = cur.fetchall()

        if rows:
            st.table(rows)
        else:
            st.info("No audio logs found.")

    except Exception as e:
        st.error(f"Query failed: {e}")

    # Cleanup
    try:
        cur.close()
        conn.close()
    except:
        pass
