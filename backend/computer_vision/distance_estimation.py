"""
Distance Estimation from Bounding Boxes — Section 3.2.2
========================================================
Camera-based distance estimation using the pinhole camera model.

Equation 1 (known object width):
    D = (f × W_real) / W_pixel

Equation 2 (empirical, bounding box area):
    D = (k / A) × 100
    where k = 10,000 is empirically determined.

This provides distance estimates with ±20-30% error, which is subsequently
refined through Kalman filter-based sensor fusion (Section 3.4).

Reference: Section 3.2.2, Equations (1) and (2)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import DISTANCE_ESTIMATION_K, MAX_DISTANCE_CM


def estimate_distance_from_bbox(bbox_width, bbox_height):
    """
    Estimate distance to an object using bounding box area.

    Implements Equation 2 from Section 3.2.2:
        D = (k / A) × 100
    where:
        k = 10,000 (empirically determined constant)
        A = bbox_width × bbox_height (bounding box area in pixels)

    Parameters
    ----------
    bbox_width : float
        Width of the bounding box in pixels.
    bbox_height : float
        Height of the bounding box in pixels.

    Returns
    -------
    int
        Estimated distance in centimeters, capped at MAX_DISTANCE_CM.
    """
    area = bbox_width * bbox_height
    if area > 0:
        distance_cm = int((DISTANCE_ESTIMATION_K / area) * 100)
        return min(distance_cm, MAX_DISTANCE_CM)
    return MAX_DISTANCE_CM


def estimate_distance_pinhole(focal_length, real_width, pixel_width):
    """
    Estimate distance using the pinhole camera model.

    Implements Equation 1 from Section 3.2.2:
        D = (f × W_real) / W_pixel
    where:
        f = calibrated focal length in pixels
        W_real = real-world width of object
        W_pixel = width of object in image (pixels)

    Parameters
    ----------
    focal_length : float
        Calibrated focal length in pixels.
    real_width : float
        Known real-world width of the object (same unit as desired distance).
    pixel_width : float
        Width of the object in the image in pixels.

    Returns
    -------
    float
        Estimated distance in the same units as real_width.
    """
    if pixel_width > 0:
        return (focal_length * real_width) / pixel_width
    return float('inf')
