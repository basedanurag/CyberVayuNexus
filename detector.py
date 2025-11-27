# detector.py
import os
import time
import json
import csv
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import mysql.connector
from mysql.connector import errorcode
import torch

# Ultralytics YOLO
try:
    from ultralytics import YOLO
except Exception as e:
    raise RuntimeError("Please install ultralytics (pip install ultralytics). Error: " + str(e))

# Optional audio detector (you said you already have one)
AUDIO_MODULE_PATH = Path(__file__).parent / "audio_detector.py"

audio_detector = None
if AUDIO_MODULE_PATH.exists():
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("audio_detector", str(AUDIO_MODULE_PATH))
        audio_detector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audio_detector)
    except Exception:
        audio_detector = None


class Detector:
    def __init__(self, yolov8_name="yolov8m.pt", yolov5_path=None, model_name="yolov8m", min_conf=0.25):
        """
        yolov8_name: local filename or model alias (e.g. 'yolov8m.pt' or 'yolov8m')
        """
        self.min_conf = float(min_conf)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = str(yolov8_name)
        self.csv_dir = Path.cwd() / "reports"
        self.csv_dir.mkdir(exist_ok=True)
        self.session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_file = self.csv_dir / f"detections_{self.session_time}.csv"
        with open(self.csv_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "object_name", "confidence", "bbox", "source", "frame_no", "extra"])

        self.db_conn = None
        self.db_cur = None
        self.db_config = None

        # Load model (Ultralytics YOLOv8)
        self.model = self._load_model(self.model_path)

    def _load_model(self, model_name):
        """
        Loads an Ultralytics YOLO model. If model file doesn't exist, Ultralytics will download.
        """
        try:
            # Accept both 'yolov8m', 'yolov8m.pt', or full path
            model = YOLO(model_name)
            # Ensure model uses GPU for inference
            if self.device == "cuda":
                # For Ultralytics >=8.x model.predict accepts device parameter
                try:
                    model.fuse()  # optional
                except Exception:
                    pass
            print(f"[INFO] YOLOv8 model loaded ({model_name}). Device planned: {self.device}")
            return model
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLOv8 model: {e}")

    # --- DB helpers ---
    def init_db(self, config: dict):
        """
        Initialize MySQL DB and create required tables.
        config example: {'host':'localhost','user':'Anurag','password':'Anurag@123','database':'cybervayu'}
        """
        self.db_config = config
        try:
            conn = mysql.connector.connect(
                host=config.get("host", "localhost"),
                user=config.get("user", "root"),
                password=config.get("password", ""),
                database=config.get("database", ""),
                autocommit=True,
            )
            cur = conn.cursor()
            # create tables if not exists
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    object_name VARCHAR(128),
                    confidence FLOAT,
                    bbox VARCHAR(64),
                    source VARCHAR(64),
                    frame_no INT NULL,
                    extra JSON NULL,
                    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB;
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_detections (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    filename VARCHAR(255),
                    prediction VARCHAR(20),
                    real_prob FLOAT,
                    fake_prob FLOAT,
                    notes VARCHAR(255) NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB;
                """
            )
            self.db_conn = conn
            self.db_cur = cur
            print("[INFO] MySQL connected and tables ensured.")
            return True
        except mysql.connector.Error as err:
            print(f"[ERROR] MySQL init error: {err}")
            raise

    def get_csv_path(self):
        return str(self.csv_file)

    # --- detection ---
    def detect_frame(self, frame_bgr: np.ndarray, source="webcam", frame_no=None, process_size=640):
        """
        Input: BGR frame (numpy)
        Returns: annotated BGR frame, detections_list
        detections_list: [{'name':..., 'confidence':..., 'bbox':[x1,y1,x2,y2], 'source':..., 'frame_no':...}, ...]
        """
        if frame_bgr is None:
            return None, []

        # Resize for speed if large
        h, w = frame_bgr.shape[:2]
        scale = 1.0
        if max(h, w) > process_size:
            scale = process_size / max(h, w)
            frame_proc = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        else:
            frame_proc = frame_bgr.copy()

        # Ultralytics expects RGB
        frame_rgb = cv2.cvtColor(frame_proc, cv2.COLOR_BGR2RGB)

        # Predict
        try:
            # model.predict returns Results
            results = self.model.predict(
                frame_rgb,
                device=0 if self.device == "cuda" else "cpu",
                imgsz=process_size,
                conf=self.min_conf,
                verbose=False,
            )
        except Exception as e:
            # fallback: single-call
            results = self.model(frame_rgb, device=0 if self.device == "cuda" else "cpu", imgsz=process_size, conf=self.min_conf)

        detections_out = []
        annotated = frame_proc.copy()

        # results can be list of Results (len 1)
        if results is None or len(results) == 0:
            return annotated, []

        res = results[0]  # first image
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return annotated, []

        # boxes has .xyxy, .conf, .cls
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.array(boxes.xyxy)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.array(boxes.conf)
        clss = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.array(boxes.cls)
        names = res.names if hasattr(res, "names") else {}

        # scale back coords if resized
        inv_scale = 1.0 / scale if scale != 0 else 1.0

        for i, (x1, y1, x2, y2) in enumerate(xyxy):
            c = float(confs[i])
            cls_id = int(clss[i])
            label = names.get(cls_id, str(cls_id))
            # scale coords back to original frame area used for processing
            x1i, y1i, x2i, y2i = int(x1 * inv_scale), int(y1 * inv_scale), int(x2 * inv_scale), int(y2 * inv_scale)
            bbox = [x1i, y1i, x2i, y2i]
            detections_out.append({
                "name": label,
                "confidence": float(c),
                "bbox": bbox,
                "source": source,
                "frame_no": frame_no,
            })
            # draw box on annotated frame (scale back to processed frame size if needed)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            txt = f"{label} {c:.2f}"
            cv2.putText(annotated, txt, (int(x1), max(15, int(y1) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # If frame was resized, annotate on original scale for return
        if scale != 1.0:
            annotated_full = cv2.resize(annotated, (w, h))
        else:
            annotated_full = annotated

        return annotated_full, detections_out

    # --- logging ---
    def log_detection(self, detection: dict):
        """
        Writes to CSV and optionally to MySQL DB.
        detection: dict as returned by detect_frame
        """
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        obj = detection.get("name")
        conf = detection.get("confidence")
        bbox = detection.get("bbox")
        source = detection.get("source")
        frame_no = detection.get("frame_no", None)
        extra = {}

        # CSV fallback
        try:
            with open(self.csv_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([ts, obj, conf, ",".join(map(str, bbox)), source, frame_no or "", json.dumps(extra)])
        except Exception as e:
            print(f"[WARN] CSV write failed: {e}")

        # DB insert if available
        if self.db_conn and self.db_cur:
            try:
                q = "INSERT INTO detections (object_name, confidence, bbox, source, frame_no, extra) VALUES (%s, %s, %s, %s, %s, %s)"
                self.db_cur.execute(q, (obj, float(conf), ",".join(map(str, bbox)), source, frame_no, json.dumps(extra)))
                self.db_conn.commit()
            except Exception as e:
                print(f"[WARN] DB insert failed: {e}")

    # --- audio detection integration ---
    def detect_deepfake_audio(self, filepath: str):
        """
        Calls audio_detector module (if exists) and logs results to DB and returns result dict.
        Expected audio_detector has function `predict_audio(path)` returning {'prediction':'fake'/'real', 'real_prob':.., 'fake_prob':..}
        """
        if audio_detector is None:
            # Fallback - simple stub
            res = {"prediction": "unknown", "real_prob": 0.5, "fake_prob": 0.5}
        else:
            try:
                res = audio_detector.predict_audio(filepath)
            except Exception as e:
                print(f"[WARN] audio_detector failed: {e}")
                res = {"prediction": "error", "real_prob": 0.0, "fake_prob": 0.0, "error": str(e)}

        # log to DB if available
        if self.db_conn and self.db_cur:
            try:
                q = "INSERT INTO audio_detections (filename, prediction, real_prob, fake_prob, notes) VALUES (%s, %s, %s, %s, %s)"
                self.db_cur.execute(q, (os.path.basename(filepath), res.get("prediction"), float(res.get("real_prob", 0.0)), float(res.get("fake_prob", 0.0)), res.get("error", None)))
                self.db_conn.commit()
            except Exception as e:
                print(f"[WARN] DB insert audio failed: {e}")

        return res
