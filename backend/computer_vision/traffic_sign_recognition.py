"""
Traffic Sign Recognition — Section 3.2.4
==========================================
Detects traffic signs through color-based segmentation in HSV space
combined with shape analysis.

Color Detection Ranges:
  - Red signs (stop, speed limits): [0°-10°, 160°-180°] hue, S/V > 100
  - Blue signs (informational): [100°-130°] hue
  - Yellow signs (warning): [20°-30°] hue

Shape Analysis:
  - Octagonal (8 vertices) → Stop sign
  - Circular (aspect ratio ~1.0) → Speed limit / parking
  - Rectangular (aspect ratio > 1.5) → Warning / crossing

Achieves 89% accuracy as reported in Section 3.2.4.

Reference: Section 3.2.4
"""

import cv2
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import (
    RED_LOWER_1, RED_UPPER_1,
    RED_LOWER_2, RED_UPPER_2,
    BLUE_LOWER, BLUE_UPPER,
    YELLOW_LOWER, YELLOW_UPPER,
    SIGN_AREA_MIN, SIGN_AREA_MAX,
    TRAFFIC_SIGNS
)


def detect_traffic_signs(frame):
    """
    Detect and classify traffic signs in a video frame.

    Implements the multi-step pipeline described in Section 3.2.4:
    1. Convert frame to HSV color space
    2. Create masks for red, blue, and yellow signs
    3. Find contours in combined mask
    4. Classify by shape (octagon, circle, rectangle) and color

    Parameters
    ----------
    frame : numpy.ndarray
        BGR image frame from the camera.

    Returns
    -------
    list of dict
        Each dict contains:
        - type: Sign type key (e.g., 'stop', 'speed_limit_50')
        - name: Human-readable name (e.g., 'Stop Sign')
        - bbox: [x, y, w, h] bounding box
        - confidence: Detection confidence (0.7 baseline)
    """
    signs = []

    # Restrict ROI to the top 55% of the frame so it ignores orange/red road obstacles (like cones)
    height, width = frame.shape[:2]
    roi_end = int(height * 0.55)
    roi = frame[:roi_end, :]

    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Create color masks
    mask_red = _create_red_mask(hsv)
    mask_blue = _create_color_mask(hsv, BLUE_LOWER, BLUE_UPPER)
    mask_yellow = _create_color_mask(hsv, YELLOW_LOWER, YELLOW_UPPER)

    # Combine all masks
    combined_mask = cv2.bitwise_or(mask_red, cv2.bitwise_or(mask_blue, mask_yellow))

    # Find contours
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)

        if SIGN_AREA_MIN < area < SIGN_AREA_MAX:
            x, y, w, h = cv2.boundingRect(contour)

            # Classify sign by shape and color
            sign_type = _classify_sign(contour, hsv, x, y, w, h)

            if sign_type != 'unknown':
                signs.append({
                    'type': sign_type,
                    'name': TRAFFIC_SIGNS.get(sign_type, 'Unknown Sign'),
                    'bbox': [x, y, w, h],
                    'confidence': 0.7
                })

    return signs


def _create_red_mask(hsv):
    """
    Create mask for red signs using dual-threshold detection.

    Red hue wraps around in HSV, so two ranges are needed:
      Range 1: [0°-10°] hue
      Range 2: [160°-180°] hue
    Both with saturation and value > 100.

    Parameters
    ----------
    hsv : numpy.ndarray
        HSV image.

    Returns
    -------
    numpy.ndarray
        Binary mask for red regions.
    """
    mask1 = cv2.inRange(hsv, np.array(RED_LOWER_1), np.array(RED_UPPER_1))
    mask2 = cv2.inRange(hsv, np.array(RED_LOWER_2), np.array(RED_UPPER_2))
    return cv2.bitwise_or(mask1, mask2)


def _create_color_mask(hsv, lower, upper):
    """
    Create a color mask for a single HSV range.

    Parameters
    ----------
    hsv : numpy.ndarray
        HSV image.
    lower : tuple
        Lower HSV bounds (H, S, V).
    upper : tuple
        Upper HSV bounds (H, S, V).

    Returns
    -------
    numpy.ndarray
        Binary mask.
    """
    return cv2.inRange(hsv, np.array(lower), np.array(upper))


def _classify_sign(contour, hsv, x, y, w, h):
    """
    Classify traffic sign based on shape and color characteristics.

    Shape analysis:
      - 8 vertices (approxPolyDP) → Octagon (Stop sign)
      - Aspect ratio ~1.0 → Circular (speed limit, parking)
      - Aspect ratio > 1.5 → Rectangular (warning, crossing)

    Color analysis:
      - Mean hue determines sub-classification

    Parameters
    ----------
    contour : numpy.ndarray
        Contour points.
    hsv : numpy.ndarray
        HSV image for color analysis.
    x, y, w, h : int
        Bounding rectangle coordinates.

    Returns
    -------
    str
        Sign type key for TRAFFIC_SIGNS lookup.
    """
    aspect_ratio = w / float(h) if h > 0 else 0

    # Polygon approximation for shape analysis
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)

    # Extract color information
    roi_hsv = hsv[y:y+h, x:x+w]
    mean_hue = cv2.mean(roi_hsv)[0]

    # Classification logic
    if len(approx) == 8:
        # Octagonal shape → Stop sign
        return 'stop'
    elif 0.8 < aspect_ratio < 1.2:
        # Circular shape → speed limit or informational
        if mean_hue < 20 or mean_hue > 160:
            return 'speed_limit_50'   # Default speed limit
        elif 100 < mean_hue < 130:
            return 'parking'
        else:
            return 'bump'
    elif aspect_ratio > 1.5:
        # Rectangular shape → warning or crossing
        if 20 < mean_hue < 30:
            return 'roadwork'
        else:
            return 'pedestrian_crossing'

    return 'unknown'
