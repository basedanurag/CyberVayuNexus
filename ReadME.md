```markdown
# 🚀 CyberVayuNexus — Drone + Audio Deepfake Detection Platform  
### _Real-time Surveillance & Intelligence System for Law Enforcement_

CyberVayuNexus is an advanced **AI-powered situational awareness platform** combining:

✔ Drone Detection (YOLOv8)  
✔ Audio Deepfake Detection (Hybrid ML Pipeline)  
✔ Real-time Webcam, Image & Video Processing  
✔ MySQL Integration for Storing Detection Logs  
✔ Streamlit Multi-page Dashboard  
✔ Spectrogram Visualization  
✔ Adjustable Fake/Real Sensitivity Slider  

---

## 🔥 Features

### 🛩️ 1. Drone / Object Detection  
- Powered by **YOLOv8 (GPU Accelerated)**  
- Detects:  
  - Drone  
  - Person  
  - Bird  
  - Weapon (Gun/Knife if model trained)  
- Real-time webcam feed  
- Image upload  
- Video upload  
- Bounding boxes + confidence scores  
- All detections can be **saved to MySQL**

---

### 🎤 2. Audio Deepfake Detection  
- Hybrid approach:
  - **Voice Embedding Stability**
  - **MFCC Variability**
  - **Spectral Artifact Score**
  - **Clarity Score**
- Spectrogram visualization (log-scale frequency)
- Adjustable **Fake Detection Sensitivity Slider**
- Saves analysis into MySQL with:
```

filename, prediction, real_prob, fake_prob, notes

```
- Very accurate for:
- TTS voices  
- AI-cloned voices  
- Morphed audio  
- Spoofed recordings  

---

### 🗄️ 3. MySQL Database Logging  
Tables:

#### `detections` (Drone)
```

id, object_name, confidence, bbox, source, frame_no, extra, detected_at

```

#### `audio_detections` (Audio)
```

id, filename, prediction, real_prob, fake_prob, notes, created_at

```

Integrated MySQL viewer page:
- Displays previous logs  
- Supports filtering & pagination  

---

### 💻 4. Streamlit Multi-Page App
```

app.py
└── pages/
├── Drone_Detector.py
├── Audio_Detector.py
└── Database_Viewer.py

````

---

## 🧠 Tech Stack

| Component | Technology |
|----------|------------|
| **Frontend** | Streamlit |
| **Backend** | Python |
| **Drone Detection** | YOLOv8 (Ultralytics) |
| **Audio Analysis** | Librosa + Torch Audio |
| **Database** | MySQL |
| **Visualization** | Matplotlib |
| **Deployment** | Local or Cloud |

---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/yourusername/CyberVayuNexus.git
cd CyberVayuNexus
````

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Install FFmpeg (Required for Audio)

Download FFmpeg:
[https://ffmpeg.org/download.html](https://ffmpeg.org/download.html)

Add to PATH → verify:

```bash
ffmpeg -version
```

### 5️⃣ Configure MySQL

Run the SQL below in MySQL Workbench:

```sql
CREATE DATABASE IF NOT EXISTS cybervayu;

USE cybervayu;

CREATE USER IF NOT EXISTS 'Anurag'@'localhost' IDENTIFIED BY 'Anurag@123';
GRANT ALL PRIVILEGES ON cybervayu.* TO 'Anurag'@'localhost';
FLUSH PRIVILEGES;

CREATE TABLE IF NOT EXISTS audio_detections (
  id INT AUTO_INCREMENT PRIMARY KEY,
  filename VARCHAR(255),
  prediction VARCHAR(20),
  real_prob FLOAT,
  fake_prob FLOAT,
  notes VARCHAR(255),
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS detections (
  id INT AUTO_INCREMENT PRIMARY KEY,
  object_name VARCHAR(128),
  confidence FLOAT,
  bbox VARCHAR(64),
  source VARCHAR(64),
  frame_no INT,
  extra JSON,
  detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 6️⃣ Run Streamlit App

```bash
streamlit run app.py
```

---

## 🖼️ Screenshots

### 🚁 Drone Detector

(Add Screenshot Here)

### 🎤 Audio Deepfake Detector

(Add Screenshot Here)

### 📊 Database Viewer

(Add Screenshot Here)

---

## 🧩 Project Structure

```
CyberVayuNexus
│
├── app.py
├── audio_detector.py
├── detector.py
├── train_audio.py
├── requirements.txt
│
├── pages/
│   ├── Drone_Detector.py
│   ├── Audio_Detector.py
│   └── Database_Viewer.py
│
└── README.md
```

---

## 🎯 Future Improvements

* Realtime Drone Tracking
* IP Camera Support
* Deepfake Face Detection
* Multilingual Voice Detection
* GPU Cloud Deployment

---

## 🧑‍💻 Author

**Anurag — CyberVayuNexus Developer**
AI/ML • Computer Vision • Audio Forensics • Backend • Full-Stack Development

---

## ⭐ Contribute

Pull Requests are welcome!

