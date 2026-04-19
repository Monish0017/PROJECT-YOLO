"""
Threat Level Assessment — Section 3.5
=======================================
Multi-factor threat assessment combines distance, object type, and
relative velocity to produce a unified threat score.

Core equation (Eq. 13):
    T = min(T_distance × M_type × F_velocity, 1.0)

Distance-based threat levels (Table 4):
    < 50cm   →  1.0 (Critical)
    < 100cm  →  0.8 (High)
    < 200cm  →  0.5 (Medium)
    < 400cm  →  0.3 (Low)
    > 400cm  →  0.1 (Minimal)

Object type multipliers (Table 5):
    heavy-vehicle: 1.2, car: 1.0, two-wheeler: 0.9,
    pothole: 1.1, speed_bump: 0.8, debris: 1.0

Velocity factor:
    F_velocity = 1.0 + (v / 100)

Alerts are triggered when T > 0.6.

Achieves 91% threat assessment accuracy (Section 5.5).

Reference: Section 3.5, Equation (13), Tables 4-5
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import (
    THREAT_DISTANCE_THRESHOLDS,
    THREAT_DISTANCE_DEFAULT,
    THREAT_TYPE_MULTIPLIERS,
    VELOCITY_FACTOR_DIVISOR,
    THREAT_ALERT_THRESHOLD
)


class ThreatAssessment:
    """
    Multi-factor threat assessment model.

    Combines distance, object type, and velocity into a unified threat
    score T ∈ [0, 1] as described in Section 3.5.

    The model achieves 91% accuracy across threat levels (Section 5.5,
    Table 10), correctly identifying 90% of dangerous situations and
    95% of safe conditions.
    """

    def __init__(self):
        """Initialize threat assessment with parameters from Tables 4-5."""
        self.distance_thresholds = THREAT_DISTANCE_THRESHOLDS
        self.type_multipliers = THREAT_TYPE_MULTIPLIERS
        self.alert_threshold = THREAT_ALERT_THRESHOLD

    def calculate_threat_level(self, distance, object_type, velocity=0):
        """
        Calculate threat level using multi-factor assessment.

        Implements Equation 13 from Section 3.5:
            T = min(T_distance × M_type × F_velocity, 1.0)

        Parameters
        ----------
        distance : float or None
            Fused distance to obstacle in centimeters.
        object_type : str
            Type of detected object (e.g., 'car', 'pothole',
            'heavy-vehicle').
        velocity : float, optional
            Relative velocity of the object. Positive means approaching.
            Default is 0.

        Returns
        -------
        float
            Threat level T ∈ [0, 1]. Alerts trigger when T > 0.6.
        """
        if distance is None:
            return 0.0

        # T_distance: Distance-based threat (Table 4)
        distance_threat = self._get_distance_threat(distance)

        # M_type: Object type multiplier (Table 5)
        type_multiplier = self.type_multipliers.get(object_type, 1.0)

        # F_velocity: Velocity factor — approaching objects are more threatening
        # F_velocity = 1.0 + (v / 100)
        velocity_factor = 1.0 + (velocity / VELOCITY_FACTOR_DIVISOR)

        # Eq. 13: Combined threat
        threat = min(distance_threat * type_multiplier * velocity_factor, 1.0)

        return round(threat, 2)

    def _get_distance_threat(self, distance):
        """
        Determine distance-based threat from thresholds (Table 4).

        Parameters
        ----------
        distance : float
            Distance in centimeters.

        Returns
        -------
        float
            Distance threat component T_distance.
        """
        for threshold, threat in self.distance_thresholds:
            if distance < threshold:
                return threat
        return THREAT_DISTANCE_DEFAULT

    def is_alert(self, threat_level):
        """
        Check if threat level exceeds alert threshold.

        Parameters
        ----------
        threat_level : float
            Calculated threat level.

        Returns
        -------
        bool
            True if threat_level > 0.6 (THREAT_ALERT_THRESHOLD).
        """
        return threat_level > self.alert_threshold
