# Integrated Road Surface and Obstacle Detection System
## with Kalman Filter-Based Sensor Fusion for Enhanced Vehicle Safety

A real-time vehicle safety system that combines dash-cam video analysis with ultrasonic sensor-based distance measurement through advanced Kalman filter-based sensor fusion. The system achieves **95% detection accuracy** — a **23% improvement** over camera-only approaches.

---

## System Architecture (Section 3.1)

The system comprises three primary layers:

```
┌─────────────────────────────────────────────────────────┐
│                    INPUT LAYER                          │
│  ┌─────────────┐    ┌──────────────────────────────┐    │
│  │ Webcam      │    │ ESP32 + HC-SR04 Ultrasonic   │    │
│  │ (1280×720)  │    │ Sensors (2-400cm, ±3mm)      │    │
│  └──────┬──────┘    └──────────────┬───────────────┘    │
│         │                          │                    │
├─────────┼──────────────────────────┼────────────────────┤
│         │      PROCESSING LAYER    │                    │
│         ▼                          ▼                    │
│  ┌──────────────┐          ┌──────────────┐            │
│  │ Computer     │          │ Sensor       │            │
│  │ Vision (§3.2)│          │ Interface    │            │
│  │              │          │ (§3.3)       │            │
│  │ • YOLOv8     │          └──────┬───────┘            │
│  │ • Road Det.  │                 │                    │
│  │ • Sign Recog.│                 │                    │
│  └──────┬───────┘                 │                    │
│         │      ┌──────────────────┘                    │
│         ▼      ▼                                       │
│  ┌──────────────────┐     ┌──────────────────┐         │
│  │ Sensor Fusion    │────▶│ Threat           │         │
│  │ Kalman Filter    │     │ Assessment       │         │
│  │ (§3.4)           │     │ (§3.5)           │         │
│  └──────────────────┘     └────────┬─────────┘         │
│                                    │                    │
├────────────────────────────────────┼────────────────────┤
│                    OUTPUT LAYER    │                    │
│                          ┌────────▼─────────┐          │
│                          │ Web Dashboard    │          │
│                          │ Real-time Alerts │          │
│                          │ Fusion Charts    │          │
│                          └──────────────────┘          │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```
pro2/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
│
├── backend/                               # Processing Layer (Section 3)
│   ├── app.py                             # Flask server + API routes (§4.2)
│   ├── config.py                          # System constants (§4.1)
│   ├── computer_vision/                   # Section 3.2 — CV Pipeline
│   │   ├── vehicle_detection.py           # §3.2.1 YOLOv8 detection
│   │   ├── distance_estimation.py         # §3.2.2 Distance from BBs
│   │   ├── road_surface_detection.py      # §3.2.3 Pothole/bump detection
│   │   └── traffic_sign_recognition.py    # §3.2.4 Sign recognition
│   ├── sensor_fusion/                     # Section 3.4 — Kalman Fusion
│   │   ├── kalman_filter.py               # §3.4.1 Mathematical formulation
│   │   └── fusion_algorithm.py            # §3.4.2 Weighted fusion
│   ├── threat_assessment/                 # Section 3.5 — Threat Model
│   │   └── threat_calculator.py           # Eq. 13 threat calculation
│   └── sensor_interface/                  # Section 3.3 — Sensor I/O
│       └── esp32_serial.py                # ESP32 serial communication
│
├── frontend/                              # Output Layer (Section 3.1)
│   ├── index.html                         # Main dashboard
│   ├── css/styles.css                     # Stylesheet
│   └── js/                                # JavaScript modules
│       ├── app.js                         # Initialization
│       ├── socket_handler.js              # WebSocket (§4.2)
│       ├── video_processor.js             # Camera input (§4.1)
│       ├── ui_updater.js                  # Detection display
│       └── fusion_chart.js                # Fusion visualization (§5.3)
│
├── hardware/                              # Hardware firmware
│   └── ESP32_ULTRASONIC_SENSOR/
│       └── ESP32_ULTRASONIC_SENSOR.ino    # ESP32 Arduino code (§3.3.1)
│
├── docs/                                  # Documentation & reports
│   ├── Research_Paper_*.docx              # Research paper
│   └── *.pdf                              # Review reports
│
└── yolov8n.pt                             # YOLOv8 nano model weights
```

## Hardware Requirements (Section 4.1)

| Component | Specification |
|-----------|--------------|
| Camera | Logitech C920 HD (1280×720, 30 FPS, 78° FOV) |
| Ultrasonic Sensor | HC-SR04 (2-400cm range, ±3mm accuracy, 15° beam) |
| Microcontroller | ESP32 DevKit v1 (240MHz, Serial 115200 baud) |
| Computer | Intel i5, 8GB RAM (or equivalent) |

## Software Requirements (Section 4.2)

- Python 3.8+
- Flask + Flask-SocketIO
- OpenCV 4.8+
- YOLOv8 (ultralytics)
- PySerial

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Start the Backend Server
```bash
cd pro2
py backend/app.py
```

### 2. Serve the Frontend
```bash
cd pro2/frontend
py -m http.server 8000
```

### 3. Connect ESP32
- Upload `hardware/ESP32_ULTRASONIC_SENSOR/ESP32_ULTRASONIC_SENSOR.ino` to ESP32
- Connect ESP32 via USB
- **Do NOT open Arduino IDE** while the system is running

### 4. Open Dashboard
Navigate to `http://localhost:8000` in your browser.

## Key Algorithms

### Kalman Filter Sensor Fusion (Section 3.4)
```
K = P_pred / (P_pred + R)           (Eq. 8)
x̂ = x̂_pred + K × (z - x̂_pred)     (Eq. 9)
P = (1 - K) × P_pred                (Eq. 10)
```

### Threat Assessment (Section 3.5)
```
T = min(T_distance × M_type × F_velocity, 1.0)    (Eq. 13)
```

## Performance (Section 5)

| Metric | Value |
|--------|-------|
| Detection Accuracy | 95% |
| Improvement over camera-only | +23% |
| Average Latency | 95ms |
| Frame Rate | 10.5 FPS |
| Threat Assessment Accuracy | 91% |

## References

See `docs/Research_Paper_Integrated_Road_Safety_System.docx` for the complete research paper with all references.
