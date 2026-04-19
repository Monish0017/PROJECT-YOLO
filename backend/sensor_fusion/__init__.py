"""
Sensor Fusion — Section 3.4
=============================
Implements Kalman filter-based sensor fusion combining visual (camera)
and distance (ultrasonic) sensor data for improved obstacle detection
and tracking.

  - Section 3.4.1: Mathematical Formulation (kalman_filter)
  - Section 3.4.2: Variance Estimation & Weighted Fusion (fusion_algorithm)
"""

from .kalman_filter import KalmanFilter1D
from .fusion_algorithm import SensorFusionAlgorithm
