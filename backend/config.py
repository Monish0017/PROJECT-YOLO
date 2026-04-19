"""
Configuration Module — Integrated Road Safety System
=====================================================
Centralizes all system constants and parameters as described in:
  - Section 4.1: Hardware Configuration
  - Section 3.2: Computer Vision Pipeline parameters
  - Section 3.5: Threat Assessment Parameters (Tables 4, 5)

Reference: "Integrated Road Surface and Obstacle Detection System with
Kalman Filter-Based Sensor Fusion for Enhanced Vehicle Safety"
"""

# =============================================================================
# Section 4.1 — Hardware Configuration (Table 1)
# =============================================================================

# Camera settings (Logitech C920 HD webcam)
CAMERA_RESOLUTION = (1280, 720)   # Width x Height in pixels
CAMERA_FPS = 30                   # Frames per second
CAMERA_FOV = 78                   # Field of View in degrees

# HC-SR04 Ultrasonic Sensor specifications
SENSOR_RANGE_MIN_CM = 2           # Minimum range (cm)
SENSOR_RANGE_MAX_CM = 400         # Maximum range (cm)
SENSOR_ACCURACY_MM = 3            # ±3mm accuracy
SENSOR_BEAM_ANGLE = 15            # Beam angle in degrees

# ESP32 DevKit v1
ESP32_BAUD_RATE = 115200          # Serial communication baud rate
ESP32_SERIAL_TIMEOUT = 1          # Serial read timeout (seconds)

# =============================================================================
# Section 3.2.1 — YOLOv8 Object Detection (Table 2)
# =============================================================================

# YOLO model configuration
YOLO_MODEL_PATH = 'yolov8n.pt'    # YOLOv8 nano variant
YOLO_CONFIDENCE_THRESHOLD = 0.60  # Higher threshold to reduce false positives

# Vehicle and Animal Classification Scheme (Restricted Taxonomy)
# Maps diverse COCO classes strictly to required labels
VEHICLE_CLASSES = {
    'bicycle': 'vehicle',
    'motorcycle': 'vehicle',
    'car': 'vehicle',
    'bus': 'vehicle',
    'truck': 'vehicle',
    'train': 'vehicle',
    'airplane': 'vehicle',
    'boat': 'vehicle'
}

ANIMAL_CLASSES = {
    'bird': 'animal',
    'cat': 'animal',
    'dog': 'animal',
    'horse': 'animal',
    'sheep': 'animal',
    'cow': 'animal',
    'elephant': 'animal',
    'bear': 'animal',
    'zebra': 'animal',
    'giraffe': 'animal'
}

# Strict array of allowed output classes matching research paper criteria
ALLOWED_OBSTACLE_CLASSES = {'speedbump', 'pothole', 'debris', 'animal', 'vehicle', 'traffic cone'}

# =============================================================================
# Section 3.2.2 — Distance Estimation from Bounding Boxes
# =============================================================================

# Empirical constant for distance estimation (Eq. 2)
# D = (k / A) × 100, where A is bounding box area in pixels
DISTANCE_ESTIMATION_K = 10000
MAX_DISTANCE_CM = 999             # Maximum reported distance

# =============================================================================
# Section 3.2.3 — Road Surface Anomaly Detection (Table 3)
# =============================================================================

# ML-based Pothole Detection Model
POTHOLE_MODEL_PATH = 'pothole_yolov8n.pt'
CONE_MODEL_PATH = 'runs/detect/cone_detection2/weights/best.pt'
POTHOLE_CONFIDENCE_THRESHOLD = 0.18
CONE_CONFIDENCE_THRESHOLD = 0.08

# Region of Interest: bottom 50% of frame (road surface)
ROI_TOP_FRACTION = 0.35
CONE_ROI_TOP_FRACTION = 0.15

# Gaussian Blur kernel size
BLUR_KERNEL_SIZE = (5, 5)

# Canny edge detection thresholds
CANNY_THRESHOLD_LOW = 50
CANNY_THRESHOLD_HIGH = 150

# Contour area thresholds (pixels)
CONTOUR_AREA_MIN = 500
CONTOUR_AREA_MAX = 50000

# Road Obstacle Classification Criteria (Table 3)
# Based on aspect ratio of bounding rectangle
SPEED_BUMP_ASPECT_RATIO_MIN = 2.5     # Wide, flat shapes
POTHOLE_ASPECT_RATIO_MAX = 1.5        # Roughly square, area > 1000
POTHOLE_MIN_AREA = 1000
# Default: 'debris' for other contours

# =============================================================================
# Section 3.2.4 — Traffic Sign Recognition
# =============================================================================

# HSV color ranges for sign detection
# Red signs (stop, speed limit, warning) — dual threshold
RED_LOWER_1 = (0, 100, 100)
RED_UPPER_1 = (10, 255, 255)
RED_LOWER_2 = (160, 100, 100)
RED_UPPER_2 = (180, 255, 255)

# Blue signs (informational)
BLUE_LOWER = (100, 100, 100)
BLUE_UPPER = (130, 255, 255)

# Yellow signs (warning)
YELLOW_LOWER = (20, 100, 100)
YELLOW_UPPER = (30, 255, 255)

# Sign contour area thresholds
SIGN_AREA_MIN = 800
SIGN_AREA_MAX = 30000

# Traffic sign type mapping (expanded)
TRAFFIC_SIGNS = {
    'stop': 'Stop Sign',
    'yield': 'Yield Sign',
    'speed_limit_30': 'Speed Limit 30',
    'speed_limit_40': 'Speed Limit 40',
    'speed_limit_50': 'Speed Limit 50',
    'speed_limit_60': 'Speed Limit 60',
    'speed_limit_80': 'Speed Limit 80',
    'no_entry': 'No Entry',
    'pedestrian_crossing': 'Pedestrian Crossing',
    'school_zone': 'School Zone',
    'no_overtaking': 'No Overtaking',
    'traffic_signal': 'Traffic Signal Ahead',
    'bump': 'Speed Bump Ahead',
    'slippery_road': 'Slippery Road',
    'roadwork': 'Road Work Ahead',
    'narrow_road': 'Narrow Road Ahead',
    'turn_left': 'Turn Left',
    'turn_right': 'Turn Right',
    'roundabout': 'Roundabout Ahead',
    'parking': 'Parking Allowed',
    'no_parking': 'No Parking'
}

# =============================================================================
# Section 3.4 — Kalman Filter-Based Sensor Fusion
# =============================================================================

# Sensor Fusion weights (Section 3.4.2)
FUSION_ALPHA = 0.7    # Weight for camera data
FUSION_BETA = 0.3     # Weight for sensor data

# Variance estimation (Eq. 11, 12)
CAMERA_VARIANCE_SCALE = 10        # σ²_camera = (1 - c) × 10
SENSOR_VARIANCE = 2.0             # σ²_sensor = 2.0 (HC-SR04 reliability)

# Fusion history buffer size
FUSION_HISTORY_SIZE = 50

# Sensor-only detection threshold (cm)
SENSOR_ONLY_DETECTION_RANGE = 200   # 2 meters
SENSOR_ONLY_ALERT_RANGE = 100       # 1 meter
NEARBY_CAMERA_THRESHOLD = 250       # Consider camera detection nearby

# =============================================================================
# Section 3.5 — Threat Level Assessment (Tables 4, 5)
# =============================================================================

# Distance-based threat levels (Table 4)
THREAT_DISTANCE_THRESHOLDS = [
    (50, 1.0),    # < 50cm  → Critical
    (100, 0.8),   # < 100cm → High
    (200, 0.5),   # < 200cm → Medium
    (400, 0.3),   # < 400cm → Low
]
THREAT_DISTANCE_DEFAULT = 0.1      # > 400cm → Minimal

# Object type multipliers (Table 5)
THREAT_TYPE_MULTIPLIERS = {
    'heavy-vehicle': 1.2,
    'car': 1.0,
    'two-wheeler': 0.9,
    'pothole': 1.1,
    'speed_bump': 0.8,
    'debris': 1.0,
    'unknown_obstacle': 0.9
}

# Velocity factor: F_velocity = 1.0 + (v / 100)
VELOCITY_FACTOR_DIVISOR = 100

# Threat alert threshold
THREAT_ALERT_THRESHOLD = 0.6       # Trigger alerts when T > 0.6

# =============================================================================
# Section 4.2 — Server Configuration
# =============================================================================

SERVER_HOST = '0.0.0.0'
SERVER_PORT = 5000
SERVER_DEBUG = True

# Frame processing
FRAME_SEND_INTERVAL_MS = 200       # Send frame every 200ms
MAX_VIDEO_FRAMES = 100             # Limit frames for demo processing
FRAME_SKIP_INTERVAL = 5           # Process every Nth frame in video upload
JPEG_QUALITY = 0.8                # JPEG encoding quality

# Queue sizes
VIDEO_QUEUE_SIZE = 2
SENSOR_QUEUE_SIZE = 10
FUSION_RESULTS_SIZE = 100

# ESP32 data read interval
ESP32_READ_INTERVAL = 0.1         # 100ms between reads
