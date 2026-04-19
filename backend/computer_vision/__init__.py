"""
Computer Vision Pipeline — Section 3.2
=======================================
Implements the complete vision-based detection system:
  - Section 3.2.1: YOLOv8 Object Detection (vehicle_detection)
  - Section 3.2.2: Distance Estimation from Bounding Boxes (distance_estimation)
  - Section 3.2.3: Road Surface Anomaly Detection (road_surface_detection)
  - Section 3.2.4: Traffic Sign Recognition (traffic_sign_recognition)
"""

from .vehicle_detection import detect_vehicles, load_vehicle_model
from .road_surface_detection import detect_road_surface
from .traffic_sign_recognition import detect_traffic_signs
from .distance_estimation import estimate_distance_from_bbox
