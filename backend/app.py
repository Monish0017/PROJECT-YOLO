"""
Integrated Road Safety System — Main Application
==================================================
Flask-based backend server combining all system components as described
in the research paper architecture (Section 3.1):

System Architecture (3 Layers):
    1. Input Layer  — Data acquisition (webcam, ESP32 ultrasonic sensors)
    2. Processing Layer — Computer vision (§3.2), Sensor fusion (§3.4),
                          Threat assessment (§3.5)
    3. Output Layer — Real-time alerts and visualization via WebSocket

Software Implementation (Section 4.2):
    Backend : Python 3.8, Flask + Socket.IO, OpenCV 4.8, YOLOv8n
    Frontend: HTML5/JavaScript with Chart.js, WebSocket
    Target  : 10.5 FPS with 95ms average latency

Reference: "Integrated Road Surface and Obstacle Detection System with
Kalman Filter-Based Sensor Fusion for Enhanced Vehicle Safety"
"""

import sys
import os

# Add backend directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import base64
from datetime import datetime
from collections import deque

from config import (
    SERVER_HOST, SERVER_PORT, SERVER_DEBUG,
    VIDEO_QUEUE_SIZE, FUSION_RESULTS_SIZE,
    MAX_VIDEO_FRAMES, FRAME_SKIP_INTERVAL
)
# Section 3.2 — Computer Vision Pipeline
from computer_vision import detect_vehicles, detect_road_surface, detect_traffic_signs
from computer_vision.vehicle_detection import load_vehicle_model, get_vehicle_model

# Section 3.4 — Kalman Filter-Based Sensor Fusion
from sensor_fusion import SensorFusionAlgorithm

# Section 3.3 — Sensor Data Acquisition
from sensor_interface import ESP32Interface

# =============================================================================
# Application Initialization
# =============================================================================

# Resolve frontend path relative to this file
_FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frontend')
_FRONTEND_DIR = os.path.abspath(_FRONTEND_DIR)

app = Flask(__name__, static_folder=_FRONTEND_DIR, static_url_path='')
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global state
fusion_results = deque(maxlen=FUSION_RESULTS_SIZE)
processing_active = False

# Initialize system components
print("=" * 60)
print("  Integrated Road Safety System")
print("  Starting component initialization...")
print("=" * 60)

# Section 3.2.1: Load YOLOv8 model
load_vehicle_model()

# Section 3.4: Initialize sensor fusion algorithm
sensor_fusion = SensorFusionAlgorithm()

# Section 3.3.1: Initialize ESP32 interface
# mock_mode=True: Simulates HC-SR04 sensor data when hardware is unavailable
esp32 = ESP32Interface(mock_mode=True)

print("=" * 60)
print("  All components initialized")
print("=" * 60)


# =============================================================================
# Processing Pipeline — Section 3 Methodology
# =============================================================================

def _normalize_filter_mode(mode):
    if mode in {'all', 'medium_high', 'high'}:
        return mode
    return 'all'


def _include_by_mode(obstacle, mode):
    threat = float(obstacle.get('threat_level', 0.0) or 0.0)
    if mode == 'all':
        return True
    if mode == 'medium_high':
        return threat >= 0.4
    return bool(obstacle.get('alert')) or threat >= 0.7

def process_frame(frame, sensor_distance=None, filter_mode='high'):
    """
    Main processing pipeline combining all detection subsystems.

    Implements the complete methodology from Section 3:
      1. Computer Vision Pipeline (§3.2)
         - Vehicle detection via YOLOv8 (§3.2.1)
         - Road surface anomaly detection (§3.2.3)
         - Traffic sign recognition (§3.2.4)
      2. Sensor Fusion (§3.4)
         - Kalman filter fusion of camera + ultrasonic data
      3. Threat Assessment (§3.5)
         - Multi-factor threat calculation (Eq. 13)
      4. Visualization
         - Annotated frame with bounding boxes and alerts

    Parameters
    ----------
    frame : numpy.ndarray
        BGR image frame from camera input.
    sensor_distance : float or None
        Latest ultrasonic sensor distance in cm (Section 3.3.1).

    Returns
    -------
    dict
        Complete processing result containing annotated frame,
        detected vehicles, obstacles, signs, fusion results.
    """
    # === Section 3.2: Computer Vision Pipeline ===

    # Section 3.2.1: YOLOv8 vehicle detection
    vehicles = detect_vehicles(frame)

    # Section 3.2.3: Road surface anomaly detection
    obstacles = detect_road_surface(frame)

    # Section 3.2.4: Traffic sign recognition
    signs = detect_traffic_signs(frame)

    # === Section 3.4: Sensor Fusion ===

    # Prepare camera data for fusion
    camera_data = {
        'timestamp': datetime.now().isoformat(),
        'detections': vehicles + obstacles
    }

    # Prepare sensor data for fusion
    sensor_data = {
        'distance': sensor_distance,
        'timestamp': datetime.now().isoformat()
    }

    # Apply Kalman filter-based sensor fusion (§3.4)
    fused_result = sensor_fusion.weighted_fusion(camera_data, sensor_data)

    # === Output Layer: Visualization ===
    mode = _normalize_filter_mode(filter_mode)
    annotated_frame = _annotate_frame(
        frame, vehicles, obstacles, signs,
        sensor_distance, fused_result, mode
    )

    return {
        'frame': annotated_frame,
        'vehicles': vehicles,
        'obstacles': obstacles,
        'signs': signs,
        'fusion_result': fused_result,
        'sensor_distance': sensor_distance,
        'filter_mode': mode
    }


def _annotate_frame(frame, vehicles, obstacles, signs,
                     sensor_distance, fused_result, filter_mode='high'):
    """
    Draw detection results on the video frame.

    Color coding:
      - Red: High-risk fusion alerts only (§3.4 + §3.5)
    """
    annotated = frame.copy()

    mode = _normalize_filter_mode(filter_mode)
    candidates = [
        obstacle for obstacle in fused_result.get('fused_obstacles', [])
        if obstacle.get('bbox')
    ]
    display_items = [item for item in candidates if _include_by_mode(item, mode)]

    for obstacle in display_items:
        x, y, w, h = obstacle['bbox']
        distance_cm = obstacle.get('fused_distance')
        distance_text = f"{int(distance_cm)}cm" if distance_cm is not None else "N/A"
        threat = float(obstacle.get('threat_level', 0.0) or 0.0)

        if threat >= 0.7:
            color = (0, 0, 255)  # red
        elif threat >= 0.4:
            color = (0, 165, 255)  # orange
        else:
            color = (0, 200, 0)  # green

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
        cv2.putText(
            annotated,
            f"{obstacle.get('type', 'object')} {distance_text} T:{int(threat * 100)}%",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    if any(item.get('alert') for item in display_items):
        cv2.putText(
            annotated,
            "ALERT: High-risk object nearby",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3,
        )

    return annotated


# =============================================================================
# API Routes — Section 4.2 Software Implementation
# =============================================================================

@app.route('/api/process-video', methods=['POST'])
def process_video_route():
    """
    Process uploaded video file.

    Accepts video upload, processes frames through the full pipeline,
    and returns detection results.
    """
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400

    video_file = request.files['video']

    # Save temporarily
    temp_path = f'temp_upload_{datetime.now().timestamp()}.mp4'
    video_file.save(temp_path)

    # Process video
    cap = cv2.VideoCapture(temp_path)
    results = []

    frame_count = 0
    while cap.isOpened() and frame_count < MAX_VIDEO_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break

        # Process every Nth frame (Section 4.2)
        if frame_count % FRAME_SKIP_INTERVAL == 0:
            result = process_frame(frame, filter_mode='all')
            results.append({
                'frame': frame_count,
                'vehicles': result['vehicles'],
                'obstacles': result['obstacles'],
                'signs': result['signs'],
                'fusion': result['fusion_result']
            })

        frame_count += 1

    cap.release()

    # Clean up temp file
    try:
        os.remove(temp_path)
    except OSError:
        pass

    return jsonify({
        'total_frames': frame_count,
        'processed_frames': len(results),
        'results': results
    })


@app.route('/api/fusion-history', methods=['GET'])
def get_fusion_history():
    """
    Get sensor fusion history for analysis.

    Returns the recent history of fusion results for charting
    and performance analysis (Section 5).
    """
    return jsonify({
        'history': list(sensor_fusion.fusion_history)
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """
    System health check endpoint.

    Reports status of all subsystems:
      - ESP32 connection (Section 3.3)
      - YOLO model loading (Section 3.2.1)
    """
    return jsonify({
        'status': 'healthy',
        'esp32_connected': esp32.is_connected,
        'models_loaded': get_vehicle_model() is not None
    })


@app.route('/')
def serve_frontend():
    """Serve the frontend dashboard (Output Layer — Section 3.1)."""
    return send_from_directory(_FRONTEND_DIR, 'index.html')


# =============================================================================
# WebSocket Handlers — Real-time Communication (Section 4.2)
# =============================================================================

@socketio.on('connect')
def handle_connect():
    """Handle client WebSocket connection."""
    print('  [Output Layer] Client connected')
    emit('connection_response', {'status': 'connected'})


@socketio.on('disconnect')
def handle_disconnect():
    """Handle client WebSocket disconnection."""
    print('  [Output Layer] Client disconnected')


@socketio.on('start_processing')
def handle_start_processing(data):
    """
    Start real-time processing pipeline.

    Initializes ESP32 connection and starts sensor reading thread
    (Section 3.3.1).
    """
    global processing_active
    processing_active = True

    # Section 3.3.1: Connect to ESP32 ultrasonic sensor
    esp32.connect()
    esp32.start_reading()

    emit('processing_started', {'status': 'success'})


@socketio.on('stop_processing')
def handle_stop_processing():
    """Stop real-time processing and disconnect sensors."""
    global processing_active
    processing_active = False

    esp32.stop_reading()

    emit('processing_stopped', {'status': 'success'})


@socketio.on('video_frame')
def handle_video_frame(data):
    """
    Process video frame received from webcam via WebSocket.

    Pipeline:
      1. Decode base64 frame from frontend
      2. Get latest ultrasonic sensor reading (§3.3.1)
      3. Process through full pipeline (§3.2, §3.4, §3.5)
      4. Encode annotated frame and send results back
    """
    try:
        # Decode base64 image from frontend
        img_data = base64.b64decode(data['frame'].split(',')[1])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Section 3.3.1: Get latest ultrasonic sensor distance
        sensor_distance = None
        sensor_reading = esp32.get_latest_distance()
        if sensor_reading:
            sensor_distance = sensor_reading['distance']

        # Process frame through complete pipeline using selected UI mode.
        filter_mode = _normalize_filter_mode(data.get('filter_mode', 'all'))
        result = process_frame(frame, sensor_distance, filter_mode)

        # Encode annotated frame for frontend
        _, buffer = cv2.imencode('.jpg', result['frame'])
        processed_frame = base64.b64encode(buffer).decode('utf-8')

        # Send results to frontend (Output Layer)
        emit('frame_processed', {
            'frame': f"data:image/jpeg;base64,{processed_frame}",
            'vehicles': result['vehicles'],
            'obstacles': result['obstacles'],
            'signs': result['signs'],
            'fusion_result': result['fusion_result'],
            'sensor_distance': result['sensor_distance'],
            'filter_mode': result['filter_mode']
        })

    except Exception as e:
        import traceback
        with open("error_log.txt", "a") as f:
            f.write(traceback.format_exc() + "\n")
        print(f"  [Processing] Error: {e}")
        emit('processing_error', {'error': str(e)})


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  Starting Integrated Road Safety System Backend")
    print(f"  Server: http://localhost:{SERVER_PORT}")
    print("  Architecture: Input → Processing → Output (Section 3.1)")
    print("=" * 60 + "\n")

    socketio.run(
        app,
        host=SERVER_HOST,
        port=SERVER_PORT,
        debug=SERVER_DEBUG,
        allow_unsafe_werkzeug=True
    )
