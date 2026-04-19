"""
1D Kalman Filter — Section 3.4.1 Mathematical Formulation
===========================================================
Implements the Kalman filter for optimal fusion of heterogeneous sensor
data through recursive estimation.

State-space representation:
    x_k = [distance]                                    (Eq. 4)
    z_k = sensor_reading                                (Eq. 5)

Prediction step:
    x̂_{k|k-1} = x̂_{k-1}                               (Eq. 6)
    P_{k|k-1} = P_{k-1} + Q                            (Eq. 7)

Update step:
    K_k = P_{k|k-1} / (P_{k|k-1} + R)                  (Eq. 8)
    x̂_k = x̂_{k|k-1} + K_k × (z_k - x̂_{k|k-1})       (Eq. 9)
    P_k = (1 - K_k) × P_{k|k-1}                        (Eq. 10)

where:
    K_k = Kalman gain
    P   = state covariance (estimation uncertainty)
    Q   = process noise covariance
    R   = measurement noise covariance

Reference: Section 3.4.1, Equations (4)–(10)
"""


class KalmanFilter1D:
    """
    One-dimensional Kalman Filter for sensor fusion.

    This filter optimally combines noisy camera distance estimates with
    precise ultrasonic sensor measurements. The steady-state Kalman gain
    is typically ~0.67, indicating 67% weight on sensor data and 33% on
    camera data (Section 5.3).

    Attributes
    ----------
    estimate : float
        Current state estimate x̂_k.
    variance : float
        Current estimation variance P_k.
    """

    def __init__(self):
        """Initialize Kalman filter with default state."""
        self.estimate = None
        self.variance = None

    def filter(self, measurement, prediction, measurement_variance, prediction_variance):
        """
        Apply one iteration of the 1D Kalman filter.

        Implements the update equations from Section 3.4.1:
            K = P_{pred} / (P_{pred} + R)              (Eq. 8)
            x̂ = x̂_{pred} + K × (z - x̂_{pred})        (Eq. 9)
            P = (1 - K) × P_{pred}                     (Eq. 10)

        Parameters
        ----------
        measurement : float
            Sensor reading z_k (ultrasonic distance).
        prediction : float
            Predicted state x̂_{k|k-1} (camera distance estimate).
        measurement_variance : float
            Measurement noise variance R (σ²_sensor = 2.0, Eq. 12).
        prediction_variance : float
            Prediction variance P_{k|k-1} (σ²_camera, Eq. 11).

        Returns
        -------
        tuple of (float, float)
            (estimate, estimate_variance) — fused distance and uncertainty.
        """
        # Bound variances to keep the filter numerically stable.
        prediction_variance = max(float(prediction_variance), 1e-3)
        measurement_variance = max(float(measurement_variance), 1e-3)

        # Eq. 8: Kalman Gain
        K = prediction_variance / (prediction_variance + measurement_variance)

        # Eq. 9: Update estimate
        estimate = prediction + K * (measurement - prediction)

        # Eq. 10: Update variance
        estimate_variance = (1 - K) * prediction_variance

        # Store state for tracking
        self.estimate = estimate
        self.variance = estimate_variance

        return estimate, estimate_variance, K
