# pages/Drone_Detector.py
import streamlit as st
import cv2
import tempfile
import json
import mysql.connector
import time
from pathlib import Path

from detector import Detector  # your existing detector wrapper


def render(model_name, process_size, min_conf, db_cfg):
    """
    render(model_name, process_size, min_conf, db_cfg)
    - Keeps previous signature
    - Filters classes: person (human), drone, bird, weapon
    - Auto-save option or Save All button
    - IMPORTANT: initializes detector DB if db_cfg provided
    """

    st.subheader("🚁 Drone Detector")

    # Initialize detector (keep same interface)
    try:
        detector = Detector(yolov8_name=model_name, min_conf=min_conf)
    except TypeError:
        # fallback if Detector signature differs
        detector = Detector(model_name=model_name, min_conf=min_conf)

    # IMPORTANT: initialize detector's DB connection if db_cfg provided
    if db_cfg:
        try:
            # call detector.init_db which should set up self.db_conn/self.db_cur inside detector
            if hasattr(detector, "init_db"):
                detector.init_db(db_cfg)
                st.success("MySQL initialized for detector.")
            else:
                st.warning("Detector has no init_db() method; falling back to page-level DB saves.")
        except Exception as e:
            st.error(f"Detector DB init failed: {e}")

    # Make sure session lists exist
    if "all_drone_logs" not in st.session_state:
        st.session_state["all_drone_logs"] = []

    # ========================
    # Controls
    # ========================
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        source = st.selectbox("Source", ["Webcam", "Upload Image", "Upload Video"])
    with col2:
        cam_index = st.number_input("Camera index", min_value=0, max_value=10, value=0)
    with col3:
        autosave = st.checkbox("Auto-save detections to DB", value=False, key="auto_save_db")

    st.markdown("---")

    # Filtering: allowed classes and mapping
    allowed = {"person", "drone", "bird", "weapon"}
    synonyms_map = {
        "airplane": "drone",
        "aircraft": "drone",
        "uav": "drone"
    }

    # Colors for classes (BGR for cv2)
    color_map = {
        "person": (0, 255, 0),    # green
        "drone": (0, 0, 255),     # red
        "bird": (0, 255, 255),    # yellow
        "weapon": (255, 0, 0)     # blue
    }
    default_color = (255, 255, 255)

    # Helper: normalize/clean class name
    def normalize_name(name):
        if not name:
            return None
        n = name.lower().strip()
        if n in synonyms_map:
            n = synonyms_map[n]
        return n

    # Helper: draw boxes and return annotated image and filtered detections
    def draw_and_filter(frame, detections):
        h, w = frame.shape[:2]
        filtered = []
        img = frame.copy()

        for d in detections:
            # expected keys: name, confidence, bbox (x1,y1,x2,y2), source, frame_no, extra
            name = d.get("name", "")
            conf = float(d.get("confidence", 0.0))
            bbox = d.get("bbox", [])
            src = d.get("source", "")

            nname = normalize_name(name)
            if nname not in allowed:
                continue

            # bbox safety
            if not bbox or len(bbox) < 4:
                continue
            try:
                x1, y1, x2, y2 = [int(x) for x in bbox]
            except Exception:
                continue

            # clamp
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            color = color_map.get(nname, default_color)

            # draw rectangle and label
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{nname} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = y1 - 18 if y1 - 18 > 0 else y1
            cv2.rectangle(img, (x1, ly), (x1 + tw + 6, ly + 18), color, -1)
            text_y = y1 - 4 if y1 - 4 > 0 else y1 + 12
            cv2.putText(img, label, (x1 + 3, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # normalized detection dict to store
            det_record = {
                "name": nname,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "source": src,
                "frame_no": d.get("frame_no", None),
                "extra": d.get("extra", {})
            }
            filtered.append(det_record)

        return img, filtered

    # Page-level DB helper (used if detector.init_db not available)
    def insert_detections_to_db(db_cfg_local, dets):
        if not db_cfg_local:
            st.warning("DB not configured. Unable to save.")
            return False
        try:
            conn = mysql.connector.connect(**db_cfg_local)
            cur = conn.cursor()
            q = """INSERT INTO detections
                   (object_name, confidence, bbox, source, frame_no, extra)
                   VALUES (%s,%s,%s,%s,%s,%s)"""
            for d in dets:
                bbox_str = json.dumps(d.get("bbox", []))
                cur.execute(q, (
                    d.get("name", ""),
                    float(d.get("confidence", 0.0)),
                    bbox_str,
                    d.get("source", ""),
                    d.get("frame_no", None),
                    json.dumps(d.get("extra", {}))
                ))
            conn.commit()
            cur.close()
            conn.close()
            return True
        except Exception as e:
            st.error(f"DB Insert Error: {e}")
            return False

    # Container for displaying frames/images
    view = st.empty()

    # ------------------------------
    # Upload image flow
    # ------------------------------
    if source == "Upload Image":
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="upload_img")
        if uploaded:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
            tmp.write(uploaded.read()); tmp.flush(); tmp.close()
            frame = cv2.imread(tmp.name)
            if frame is None:
                st.error("Failed to read uploaded image.")
                return

            # run detection (detector's detect_frame expected to return (annotated_image, detections))
            ann, dets = detector.detect_frame(frame.copy(), "image", 0, process_size)
            img_out, filtered = draw_and_filter(frame, dets)

            # append to session logs
            if filtered:
                st.session_state["all_drone_logs"].extend(filtered)

            # auto-save if enabled
            if autosave and db_cfg and filtered:
                # try detector-level insert if available
                if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                    try:
                        for rec in filtered:
                            detector.log_detection(rec)  # detector's internal logger (if implemented)
                        st.success(f"Auto-saved {len(filtered)} detections via detector logger.")
                    except Exception:
                        insert_detections_to_db(db_cfg, filtered)
                else:
                    insert_detections_to_db(db_cfg, filtered)

            view.image(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB), channels="RGB")

            # Save button (manual)
            if db_cfg and filtered:
                if st.button("Save Image Detections to MySQL", key="save_image_db"):
                    saved = False
                    # if detector has DB initialized, prefer its method
                    if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                        try:
                            for rec in filtered:
                                detector.log_detection(rec)
                            saved = True
                        except Exception:
                            saved = insert_detections_to_db(db_cfg, filtered)
                    else:
                        saved = insert_detections_to_db(db_cfg, filtered)

                    if saved:
                        st.success("Saved image detections to DB")

            try:
                Path(tmp.name).unlink(missing_ok=True)
            except:
                pass

        return

    # ------------------------------
    # Upload video flow
    # ------------------------------
    if source == "Upload Video":
        up = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"], key="upload_vid")
        if up:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
            tmp.write(up.read()); tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            st.info("Playing uploaded video...")

            # Stop button placed BEFORE loop (unique key)
            stop_vid = st.button("Stop Video Playback", key="stop_vid_btn")

            last_frame_dets = []
            while cap.isOpened() and not stop_vid:
                ok, frame = cap.read()
                if not ok:
                    break

                ann, dets = detector.detect_frame(frame.copy(), "video", None, process_size)
                img_out, filtered = draw_and_filter(frame, dets)

                # accumulate
                if filtered:
                    st.session_state["all_drone_logs"].extend(filtered)
                    last_frame_dets = filtered

                # auto-save toggle
                if autosave and db_cfg and filtered:
                    if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                        try:
                            for rec in filtered:
                                detector.log_detection(rec)
                        except Exception:
                            insert_detections_to_db(db_cfg, filtered)
                    else:
                        insert_detections_to_db(db_cfg, filtered)

                view.image(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB), channels="RGB")
                time.sleep(0.02)

            cap.release()

            # manual save of last frame
            if db_cfg and last_frame_dets:
                if st.button("Save Last Frame Detections to MySQL", key="save_last_vid_db"):
                    saved = False
                    if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                        try:
                            for rec in last_frame_dets:
                                detector.log_detection(rec)
                            saved = True
                        except Exception:
                            saved = insert_detections_to_db(db_cfg, last_frame_dets)
                    else:
                        saved = insert_detections_to_db(db_cfg, last_frame_dets)

                    if saved:
                        st.success("Saved last frame detections to DB")

            try:
                Path(tmp.name).unlink(missing_ok=True)
            except:
                pass

        return

    # ------------------------------
    # Webcam flow
    # ------------------------------
    if source == "Webcam":
        start = st.button("Start Webcam", key="start_webcam_btn")
        stop = st.button("Stop Webcam", key="stop_webcam_btn")

        if "webcam_on" not in st.session_state:
            st.session_state["webcam_on"] = False

        if start:
            st.session_state["webcam_on"] = True
        if stop:
            st.session_state["webcam_on"] = False

        if st.session_state["webcam_on"]:
            cap = cv2.VideoCapture(int(cam_index))
            last_frame = []
            while st.session_state["webcam_on"]:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue

                ann, dets = detector.detect_frame(frame, "webcam", None, process_size)
                img_out, filtered = draw_and_filter(frame, dets)

                # accumulate logs
                if filtered:
                    st.session_state["all_drone_logs"].extend(filtered)
                    last_frame = filtered

                # autosave if toggled
                if autosave and db_cfg and filtered:
                    if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                        try:
                            for rec in filtered:
                                detector.log_detection(rec)
                        except Exception:
                            insert_detections_to_db(db_cfg, filtered)
                    else:
                        insert_detections_to_db(db_cfg, filtered)

                view.image(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB), channels="RGB")
                time.sleep(0.02)

            cap.release()

            # manual save for last webcam frame
            if db_cfg and last_frame:
                if st.button("Save Last Webcam Frame to MySQL", key="save_last_webcam_db"):
                    saved = False
                    if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                        try:
                            for rec in last_frame:
                                detector.log_detection(rec)
                            saved = True
                        except Exception:
                            saved = insert_detections_to_db(db_cfg, last_frame)
                    else:
                        saved = insert_detections_to_db(db_cfg, last_frame)

                    if saved:
                        st.success("Saved last webcam frame to DB")
        return

    # ------------------------------
    # Bottom-area controls (global)
    # ------------------------------
    st.markdown("---")
    st.write(f"Total detections in session: {len(st.session_state['all_drone_logs'])}")

    # Save ALL logs button (manual)
    if db_cfg:
        if st.button("Save ALL Drone Logs to MySQL", key="save_all_drone_logs"):
            if st.session_state["all_drone_logs"]:
                # prefer detector-level logging if available
                saved = False
                if hasattr(detector, "log_detection") and getattr(detector, "db_conn", None):
                    try:
                        for rec in st.session_state["all_drone_logs"]:
                            detector.log_detection(rec)
                        saved = True
                    except Exception:
                        saved = insert_detections_to_db(db_cfg, st.session_state["all_drone_logs"])
                else:
                    saved = insert_detections_to_db(db_cfg, st.session_state["all_drone_logs"])

                if saved:
                    st.success(f"Saved {len(st.session_state['all_drone_logs'])} detections to DB")
            else:
                st.info("No detections to save.")

    # Optionally allow clearing session logs (not DB) to free memory
    if st.button("Clear Session Drone Logs", key="clear_all_drone_logs"):
        st.session_state["all_drone_logs"] = []
        st.success("Cleared session logs.")
