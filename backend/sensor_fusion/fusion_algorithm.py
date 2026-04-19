"""
Sensor Fusion Algorithm — Section 3.4.2
=========================================
Advanced Sensor Fusion Algorithm combining visual (camera) and distance
(ultrasonic) sensor data for improved obstacle detection and tracking.

Variance Estimation (Section 3.4.2):
    Camera variance adapts to detection confidence:
        σ²_camera = (1 - c) × 10                      (Eq. 11)
    where c ∈ [0,1] is YOLOv8 detection confidence.

    Sensor variance is constant (HC-SR04 specifications):
        σ²_sensor = 2.0                                (Eq. 12)

This formulation automatically weights reliable sensor data higher than
uncertain camera estimates, with Kalman gain K typically ~0.67.

Reference: Section 3.4, Equations (11)–(12)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime
from collections import deque
from config import (
    FUSION_ALPHA,
    FUSION_BETA,
    CAMERA_VARIANCE_SCALE,
    SENSOR_VARIANCE,
    FUSION_HISTORY_SIZE,
    SENSOR_ONLY_DETECTION_RANGE,
    SENSOR_ONLY_ALERT_RANGE,
    NEARBY_CAMERA_THRESHOLD,
    THREAT_ALERT_THRESHOLD
)
from .kalman_filter import KalmanFilter1D


class SensorFusionAlgorithm:
    """
    Advanced Sensor Fusion Algorithm using Kalman Filter.

    Combines visual (camera) and distance (ultrasonic) sensor data
    for improved obstacle detection and tracking (Section 3.4).

    Attributes
    ----------
    tracked_objects : dict
        Currently tracked objects with their states.
    fusion_history : deque
        History of fusion results for analysis (max 50 entries).
    alpha : float
        Weight for camera data (0.7).
    beta : float
        Weight for sensor data (0.3).
    kalman : KalmanFilter1D
        Kalman filter instance for distance fusion.
    """

    def __init__(self):
        """Initialize sensor fusion with Kalman filter (Section 3.4)."""
        self.tracked_objects = {}
        self.fusion_history = deque(maxlen=FUSION_HISTORY_SIZE)
        self.alpha = FUSION_ALPHA
        self.beta = FUSION_BETA
        self.frame_index = 0
        self.next_track_id = 1

    def _get_detection_center(self, detection):
        bbox = detection.get('bbox')
        if not bbox or len(bbox) < 4:
            return None
        x, y, w, h = bbox
        return (x + (w / 2.0), y + (h / 2.0))

    def _cleanup_tracks(self, max_age_frames=15):
        stale = [
            track_id for track_id, track in self.tracked_objects.items()
            if self.frame_index - track.get('last_seen', 0) > max_age_frames
        ]
        for track_id in stale:
            self.tracked_objects.pop(track_id, None)

    def _assign_track_id(self, detection):
        center = self._get_detection_center(detection)
        obj_type = detection.get('type', 'unknown')

        if center is None:
            track_id = f"trk_{self.next_track_id}"
            self.next_track_id += 1
            self.tracked_objects[track_id] = {
                'type': obj_type,
                'center': None,
                'last_seen': self.frame_index,
                'kalman': KalmanFilter1D(),
            }
            return track_id

        best_track_id = None
        best_dist_sq = None
        for track_id, track in self.tracked_objects.items():
            if track.get('type') != obj_type or track.get('center') is None:
                continue
            tx, ty = track['center']
            dx = center[0] - tx
            dy = center[1] - ty
            dist_sq = (dx * dx) + (dy * dy)
            if dist_sq > (90 * 90):
                continue
            if best_dist_sq is None or dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_track_id = track_id

        if best_track_id is None:
            best_track_id = f"trk_{self.next_track_id}"
            self.next_track_id += 1
            self.tracked_objects[best_track_id] = {
                'type': obj_type,
                'center': center,
                'last_seen': self.frame_index,
                'kalman': KalmanFilter1D(),
            }
        else:
            self.tracked_objects[best_track_id]['center'] = center
            self.tracked_objects[best_track_id]['last_seen'] = self.frame_index

        return best_track_id

    def fuse_distance_data(self, camera_distance, sensor_distance, camera_confidence, kalman):
        """
        Fuse camera-based distance with ultrasonic sensor distance.

        Uses Kalman filtering with adaptive variance estimation:
            σ²_camera = (1 - c) × 10                   (Eq. 11)
            σ²_sensor = 2.0                             (Eq. 12)

        Parameters
        ----------
        camera_distance : float or None
            Distance estimated from bounding box (Section 3.2.2).
        sensor_distance : float or None
            Distance from HC-SR04 ultrasonic sensor (Section 3.3.1).
        camera_confidence : float
            YOLOv8 detection confidence c ∈ [0, 1].

        Returns
        -------
        float
            Fused distance estimate, or single-source distance if one is None.
        """
        if camera_distance is None or sensor_distance is None:
            fallback = sensor_distance if sensor_distance is not None else camera_distance
            return fallback, 0.0, False, None

        camera_distance = float(camera_distance)
        sensor_distance = float(sensor_distance)
        camera_confidence = max(0.0, min(1.0, float(camera_confidence)))
        residual = abs(camera_distance - sensor_distance)

        # Hard gating: if sources strongly disagree and camera confidence is decent,
        # avoid dragging all detections toward a single sensor reading.
        if residual > 220 and camera_confidence >= 0.45:
            return camera_distance, 0.0, False, residual

        # Eq. 11: Camera variance adapts to detection confidence
        camera_variance = max(0.5, (1 - camera_confidence) * CAMERA_VARIANCE_SCALE)

        # Eq. 12 baseline with adaptive inflation by disagreement.
        sensor_variance = max(0.5, SENSOR_VARIANCE * (1.0 + (residual / 120.0) ** 2))

        # Apply Kalman filter (Eq. 8-10)
        fused_distance, _, kalman_gain = kalman.filter(
            sensor_distance,
            camera_distance,
            sensor_variance,
            camera_variance
        )

        return fused_distance, kalman_gain, True, residual

    def weighted_fusion(self, camera_data, sensor_data):
        """
        Perform weighted sensor fusion combining multiple data sources.

        For each camera detection, fuses the camera-estimated distance with
        the ultrasonic sensor distance using the Kalman filter. Also handles
        sensor-only detections when no camera detection is nearby.

        Parameters
        ----------
        camera_data : dict
            Contains 'detections' list from computer vision pipeline.
        sensor_data : dict
            Contains 'distance' from ultrasonic sensor.

        Returns
        -------
        dict
            Fusion result containing:
            - timestamp: ISO format timestamp
            - camera_detections: Original camera detections
            - sensor_distance: Raw sensor distance
            - fused_obstacles: List of fused obstacle data with threat levels
        """
        from threat_assessment import ThreatAssessment
        threat_calc = ThreatAssessment()

        fused_result = {
            'timestamp': datetime.now().isoformat(),
            'camera_detections': camera_data.get('detections', []),
            'sensor_distance': sensor_data.get('distance'),
            'fused_obstacles': []
        }

        self.frame_index += 1
        self._cleanup_tracks()

        sensor_distance = sensor_data.get('distance')

        # Process each camera detection
        for detection in camera_data.get('detections', []):
            camera_distance = detection.get('distance')
            confidence = detection.get('confidence', 0.5)
            track_id = self._assign_track_id(detection)
            kalman = self.tracked_objects[track_id]['kalman']

            # Fuse distances using Kalman filter
            fused_distance, kalman_gain, sensor_used, residual = self.fuse_distance_data(
                camera_distance,
                sensor_distance,
                confidence,
                kalman
            )

            # Calculate threat level (Section 3.5, Eq. 13)
            threat_level = threat_calc.calculate_threat_level(
                fused_distance,
                detection.get('type'),
                detection.get('velocity', 0)
            )

            alert_trigger = (
                threat_level >= max(0.7, THREAT_ALERT_THRESHOLD)
                and fused_distance is not None
                and fused_distance <= 120
            )

            fused_obstacle = {
                'id': track_id,
                'type': detection.get('type'),
                'class': detection.get('class', detection.get('type')),
                'bbox': detection.get('bbox'),
                'camera_distance': camera_distance,
                'sensor_distance': sensor_distance,
                'fused_distance': fused_distance,
                'confidence': confidence,
                'threat_level': threat_level,
                'alert': alert_trigger,
                'kalman_gain': round(kalman_gain, 3),
                'sensor_used': sensor_used,
                'distance_residual': None if residual is None else round(residual, 1)
            }

            fused_result['fused_obstacles'].append(fused_obstacle)

        # Sensor-only detection: add if no camera detection nearby
        if sensor_distance and sensor_distance < SENSOR_ONLY_DETECTION_RANGE:
            has_nearby_camera = any(
                (d.get('fused_distance') or 999) < NEARBY_CAMERA_THRESHOLD
                for d in fused_result['fused_obstacles']
            )

            if not has_nearby_camera:
                threat_level = threat_calc.calculate_threat_level(
                    sensor_distance, 'unknown', 0
                )
                fused_result['fused_obstacles'].append({
                    'id': 'sensor_only',
                    'type': 'unknown_obstacle',
                    'class': 'unknown_obstacle',
                    'bbox': None,
                    'camera_distance': None,
                    'sensor_distance': sensor_distance,
                    'fused_distance': sensor_distance,
                    'confidence': 0.8,
                    'threat_level': threat_level,
                    'alert': (
                        threat_level >= max(0.7, THREAT_ALERT_THRESHOLD)
                        and sensor_distance < SENSOR_ONLY_ALERT_RANGE
                    ),
                    'kalman_gain': 0.0,
                    'sensor_used': True,
                    'distance_residual': None
                })

        fused_result['fused_obstacles'].sort(
            key=lambda o: (o.get('alert', False), o.get('threat_level', 0.0)),
            reverse=True
        )

        self.fusion_history.append(fused_result)
        return fused_result
