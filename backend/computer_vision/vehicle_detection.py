"""
YOLOv8 Vehicle Detection — Section 3.2.1
==========================================
YOLOv8n (nano variant) provides optimal balance between detection accuracy
and inference speed for embedded deployment. The model detects multiple
object classes simultaneously, including vehicles (bicycle, motorcycle,
car, bus, truck) which are remapped to our classification scheme (Table 2).

Vehicle Classification Scheme (Table 2):
    bicycle, motorcycle  →  two-wheeler
    car                  →  car
    bus, truck           →  heavy-vehicle

Distance estimation uses Equation 2 (Section 3.2.2):
    D = (k / A) × 100

Reference: Section 3.2.1, Table 2, Equation (2)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ultralytics import YOLO
from config import (
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE_THRESHOLD,
    VEHICLE_CLASSES,
    ANIMAL_CLASSES,
    ALLOWED_OBSTACLE_CLASSES
)
from .distance_estimation import estimate_distance_from_bbox


# Module-level model instance
_vehicle_model = None


def _resolve_base_model_path(configured_path):
    """Resolve base YOLO model path from common runtime locations."""
    backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    project_root = os.path.abspath(os.path.join(backend_root, '..'))

    candidates = []
    if os.path.isabs(configured_path):
        candidates.append(configured_path)

    for root in (project_root, backend_root, os.getcwd()):
        candidates.append(os.path.join(root, configured_path))

    seen = set()
    checked = []
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized in seen:
            continue
        seen.add(normalized)
        checked.append(normalized)
        if os.path.exists(normalized):
            return normalized, checked

    return None, checked


def load_vehicle_model():
    """
    Load the YOLOv8n model for vehicle detection.

    Uses the nano variant (YOLOv8n) as specified in Section 3.2.1 for
    optimal balance between detection accuracy and inference speed.

    Returns
    -------
    YOLO or None
        Loaded YOLO model, or None if loading fails.
    """
    global _vehicle_model
    try:
        model_path, checked = _resolve_base_model_path(YOLO_MODEL_PATH)
        if model_path is None:
            print(f"  [Section 3.2.1] Base YOLO model not found. Checked: {checked}")
            _vehicle_model = None
            return None

        _vehicle_model = YOLO(model_path)
        print(f"  [Section 3.2.1] YOLOv8n vehicle detection model loaded from: {model_path}")
        return _vehicle_model
    except Exception as e:
        print(f"  [Section 3.2.1] Error loading vehicle model: {e}")
        _vehicle_model = None
        return None


def get_vehicle_model():
    """Return the current vehicle model instance."""
    return _vehicle_model


def detect_vehicles(frame):
    """
    Detect and classify vehicles and animals in a video frame using YOLOv8.

    Implements the strict filtered detection pipeline mapping:
    1. Run YOLOv8n inference on the frame
    2. Filter detections to mapped classes only
    3. Remap class names to strict taxonomies ('vehicle' or 'animal')
    4. Estimate distance using bounding box area (Eq. 2)

    Parameters
    ----------
    frame : numpy.ndarray
        BGR image frame from the camera.

    Returns
    -------
    list of dict
    """
    if _vehicle_model is None:
        return []

    vehicles_and_animals = []
    results = _vehicle_model(frame, conf=YOLO_CONFIDENCE_THRESHOLD)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = _vehicle_model.names[cls]
            
            # Map strictly
            mapped_type = None
            if class_name in VEHICLE_CLASSES:
                mapped_type = VEHICLE_CLASSES[class_name]
            elif class_name in ANIMAL_CLASSES:
                mapped_type = ANIMAL_CLASSES[class_name]
            elif class_name in ALLOWED_OBSTACLE_CLASSES:
                mapped_type = class_name
                
            # Final check against allowed classes requested by user
            if mapped_type in ALLOWED_OBSTACLE_CLASSES:
                x1, y1, x2, y2 = box.xyxy[0]
                width = x2 - x1
                height = y2 - y1

                # Distance estimation using Eq. 2 (Section 3.2.2)
                distance_cm = estimate_distance_from_bbox(width, height)

                vehicles_and_animals.append({
                    'type': mapped_type,
                    'class': class_name,
                    'bbox': [int(x1), int(y1), int(width), int(height)],
                    'confidence': conf,
                    'distance': distance_cm
                })

    return vehicles_and_animals
