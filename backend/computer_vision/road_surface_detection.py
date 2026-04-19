"""
Road Surface Anomaly Detection — Section 3.2.3
================================================
Detects road surface obstacles (potholes) using the fine-tuned YOLOv8n model 
instead of legacy edge-based analysis, delivering significantly higher accuracy.

Reference: Section 3.2.3
"""

import os
import sys
import glob
import logging
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import (
    POTHOLE_MODEL_PATH,
    CONE_MODEL_PATH,
    POTHOLE_CONFIDENCE_THRESHOLD,
    CONE_CONFIDENCE_THRESHOLD,
    ROI_TOP_FRACTION,
    CONE_ROI_TOP_FRACTION
)

logger = logging.getLogger(__name__)

# Try importing YOLO and initializing the model
try:
    from ultralytics import YOLO
except ImportError:
    logger.error("ultralytics package not found. Pothole and Cone detection will fail.")

# Load the models globally
pothole_model = None
cone_model = None


def _resolve_model_path(configured_path):
    """Resolve model paths from backend root, project root, or absolute path."""
    if not configured_path:
        return None, []

    backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    project_root = os.path.abspath(os.path.join(backend_root, '..'))

    candidates = []
    if os.path.isabs(configured_path):
        candidates.append(configured_path)

    for root in (backend_root, project_root, os.getcwd()):
        candidates.append(os.path.join(root, configured_path))

    checked = []
    seen = set()
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        checked.append(normalized)
        if os.path.exists(normalized):
            return normalized, checked

    return None, checked


def _find_cone_model_path():
    """Find the best available cone model path, preferring configured path first."""
    resolved_path, checked = _resolve_model_path(CONE_MODEL_PATH)
    if resolved_path is not None:
        return resolved_path, checked

    backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    project_root = os.path.abspath(os.path.join(backend_root, '..'))

    search_patterns = [
        os.path.join(project_root, 'runs', 'detect', '*', 'weights', 'best.pt'),
        os.path.join(project_root, 'runs', 'detect', '*', 'weights', 'last.pt'),
        os.path.join(project_root, 'Cone-Detection', 'runs', 'detect', '*', 'weights', 'best.pt'),
        os.path.join(project_root, 'Cone-Detection', 'runs', 'detect', '*', 'weights', 'last.pt'),
    ]

    discovered = []
    seen = set()
    for pattern in search_patterns:
        for path in glob.glob(pattern):
            normalized = os.path.abspath(path)
            if normalized in seen or not os.path.exists(normalized):
                continue
            seen.add(normalized)
            discovered.append(normalized)

    if not discovered:
        return None, checked

    # Prefer cone-specific runs and then newest weights.
    discovered.sort(
        key=lambda p: (
            'cone' in p.lower(),
            os.path.getmtime(p)
        ),
        reverse=True
    )

    chosen = discovered[0]
    logger.warning(
        "Configured cone model not found, auto-selected: %s",
        chosen
    )
    return chosen, checked + discovered

def _initialize_model():
    global pothole_model, cone_model
    # Load Pothole Model
    if pothole_model is None:
        model_path, checked = _resolve_model_path(POTHOLE_MODEL_PATH)
        if model_path is not None:
            try:
                import sys
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                pothole_model = YOLO(model_path)
                sys.stdout = old_stdout
            except Exception as e:
                logger.error(f"Failed to load pothole YOLO model: {e}")
        else:
            logger.warning(f"Pothole model not found. Checked: {checked}")
            
    # Load Fine-Tuned Cone Model
    if cone_model is None:
        cone_path, checked = _find_cone_model_path()
        if cone_path is not None:
            try:
                import sys
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                cone_model = YOLO(cone_path)
                sys.stdout = old_stdout
            except Exception as e:
                logger.error(f"Failed to load traffic cone YOLO model: {e}")
        else:
            logger.warning(f"Traffic cone model not found. Checked: {checked}")

def detect_road_surface(frame):
    """
    Detect road surface obstacles (potholes, speed bumps, debris, traffic cones).
    """
    obstacles = []
    
    _initialize_model()

    height, width = frame.shape[:2]
    roi_start = int(height * ROI_TOP_FRACTION)
    
    # We only care about the bottom half of the road
    roi = frame[roi_start:, :]

    # ---------------------------------------------------------
    # Step 1a: Deep Learning Pothole Detection (YOLOv8)
    # ---------------------------------------------------------
    if pothole_model is not None:
        try:
            results = pothole_model(roi, conf=POTHOLE_CONFIDENCE_THRESHOLD, verbose=False)
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    xywh = box.xywh[0]
                    cx, cy, w_box, h_box = map(int, xywh)
                    
                    x = int(cx - (w_box / 2))
                    y = int(cy - (h_box / 2))
                    distance_cm = int((height - (y + roi_start)) * 2)

                    obstacles.append({
                        'type': 'pothole',
                        'bbox': [x, y + roi_start, w_box, h_box],
                        'distance': distance_cm,
                        'confidence': conf
                    })
        except Exception as e:
            logger.error(f"Inference error in pothole detection: {e}")

    # ---------------------------------------------------------
    # Step 1b: Deep Learning Traffic Cone Detection (YOLOv8)
    # ---------------------------------------------------------
    # We parse traffic cones separately since they are dynamically fine-tuned
    if cone_model is not None:
        try:
            cone_roi_start = int(height * CONE_ROI_TOP_FRACTION)
            cone_roi_start = max(0, min(cone_roi_start, height - 1))
            cone_roi = frame[cone_roi_start:, :]
            if cone_roi.size == 0:
                return obstacles
            min_cone_area = max(16, int(width * height * 0.00003))

            results = cone_model(
                cone_roi,
                conf=max(0.05, CONE_CONFIDENCE_THRESHOLD),
                iou=0.45,
                verbose=False
            )
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    xywh = box.xywh[0]
                    cx, cy, w_box, h_box = map(int, xywh)

                    if (w_box * h_box) < min_cone_area:
                        continue
                    
                    x = int(cx - (w_box / 2))
                    y = int(cy - (h_box / 2))
                    x = max(0, min(x, width - 1))
                    y_global = max(0, min(y + cone_roi_start, height - 1))
                    w_box = max(1, min(w_box, width - x))
                    h_box = max(1, min(h_box, height - y_global))
                    distance_cm = int((height - y_global) * 2)

                    obstacles.append({
                        'type': 'traffic cone',
                        'bbox': [x, y_global, w_box, h_box],
                        'distance': distance_cm,
                        'confidence': conf
                    })
        except Exception as e:
            logger.error(f"Inference error in cone detection: {e}")

    # ---------------------------------------------------------
    # Step 2: Canny Edge/Contour processing for Speed Bumps & Debris (Legacy Logic)
    # ---------------------------------------------------------
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for c in contours:
        area = cv2.contourArea(c)
        # Filter generic sizes
        if 500 < area < 50000:
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = w / float(h)
            
            # Check for speed bump (very wide aspect ratio + minimum screen width)
            if aspect_ratio >= 4.0 and w > 100:
                distance_cm = int((height - (y + roi_start)) * 2)
                obstacles.append({
                    'type': 'speedbump',
                    'bbox': [x, y + roi_start, w, h],
                    'distance': distance_cm,
                    'confidence': 0.85 # Heuristic confidence
                })
            # Check for debris (if not fitting speed bump profile)
            elif 1.5 < aspect_ratio < 4.0 and area < 2000:
                distance_cm = int((height - (y + roi_start)) * 2)
                obstacles.append({
                    'type': 'debris',
                    'bbox': [x, y + roi_start, w, h],
                    'distance': distance_cm,
                    'confidence': 0.60
                })

    return obstacles

