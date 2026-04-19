"""
ESP32 Serial Interface — Section 3.3.1
========================================
Manages serial communication with the ESP32 microcontroller which reads
HC-SR04 ultrasonic sensor data.

Ultrasonic Distance Measurement (Section 3.3.1):
    D = (t × v_sound) / 2                             (Eq. 3)
    where:
        t = echo pulse duration (μs)
        v_sound = 343 m/s = 0.0343 cm/μs

Protocol:
    - ESP32 sends "DISTANCE:<value>" over serial at 115200 baud
    - Values in range 2–400 cm are valid
    - 999 indicates out-of-range reading
    - HC-SR04 provides ±3mm accuracy with 15° beam angle

Mock Mode:
    When hardware is unavailable, the interface can run in mock mode,
    generating simulated ultrasonic sensor readings that mimic realistic
    distance patterns (approaching/receding objects). This allows full
    system testing without physical hardware.

Reference: Section 3.3.1, Equation (3), Section 4.1 Hardware Configuration
"""

import serial
import serial.tools.list_ports
import threading
import time
import queue
import random
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import (
    ESP32_BAUD_RATE,
    ESP32_SERIAL_TIMEOUT,
    ESP32_READ_INTERVAL,
    SENSOR_QUEUE_SIZE
)


class ESP32Interface:
    """
    Interface for ESP32 ultrasonic sensor communication.

    Handles serial connection, data reading, and filtering for the
    HC-SR04 ultrasonic sensors connected via ESP32 (Section 3.3.1).

    Supports a mock mode for testing without hardware, which generates
    realistic simulated distance readings.

    Attributes
    ----------
    serial_connection : serial.Serial or None
        Active serial connection to ESP32.
    data_queue : queue.Queue
        Thread-safe queue for sensor readings.
    is_reading : bool
        Flag to control the reader thread.
    mock_mode : bool
        If True, generates simulated sensor data.
    """

    def __init__(self, mock_mode=False):
        """
        Initialize ESP32 interface.

        Parameters
        ----------
        mock_mode : bool
            If True, skip hardware and use simulated sensor data.
        """
        self.serial_connection = None
        self.data_queue = queue.Queue(maxsize=SENSOR_QUEUE_SIZE)
        self.is_reading = False
        self._reader_thread = None
        self.mock_mode = mock_mode
        self._mock_time_start = None

    def connect(self):
        """
        Auto-detect and connect to ESP32 via serial.

        In mock mode, simulates a successful connection.
        Scans all available COM ports and attempts connection at
        115200 baud (Section 4.1).

        Returns
        -------
        bool
            True if connection succeeded (or mock mode), False otherwise.
        """
        if self.mock_mode:
            print("  [Section 3.3.1] MOCK MODE — Simulating ESP32 + HC-SR04 sensor")
            print("  [Section 3.3.1] Mock sensor range: 2–400cm (matching HC-SR04 specs)")
            return True

        ports = serial.tools.list_ports.comports()
        for port in ports:
            try:
                self.serial_connection = serial.Serial(
                    port.device,
                    ESP32_BAUD_RATE,
                    timeout=ESP32_SERIAL_TIMEOUT
                )
                print(f"  [Section 3.3.1] Connected to ESP32 on {port.device}")
                return True
            except Exception:
                continue

        print("  [Section 3.3.1] ESP32 not found — switching to MOCK MODE")
        self.mock_mode = True
        return True

    def disconnect(self):
        """Close the serial connection and stop the reader thread."""
        self.is_reading = False
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2)
        if self.serial_connection:
            self.serial_connection.close()
            self.serial_connection = None
            print("  [Section 3.3.1] ESP32 disconnected")
        if self.mock_mode:
            print("  [Section 3.3.1] Mock sensor stopped")

    def start_reading(self):
        """
        Start background thread for continuous sensor reading.

        In mock mode, starts the mock data generator instead.
        The reader thread polls every 100ms and pushes valid
        distance readings to the data queue.
        """
        self.is_reading = True
        self._mock_time_start = time.time()

        if self.mock_mode:
            self._reader_thread = threading.Thread(
                target=self._mock_read_loop,
                daemon=True
            )
        else:
            self._reader_thread = threading.Thread(
                target=self._read_loop,
                daemon=True
            )
        self._reader_thread.start()

    def stop_reading(self):
        """Stop the background reader thread."""
        self.is_reading = False

    def get_latest_distance(self):
        """
        Get the most recent sensor distance reading.

        Returns
        -------
        dict or None
            {'distance': int, 'timestamp': float} or None if no data.
        """
        try:
            return self.data_queue.get_nowait()
        except queue.Empty:
            return None

    def _read_loop(self):
        """
        Continuous reading loop for real ESP32 sensor data.

        Reads serial data in format "DISTANCE:<value>" as sent by
        the ESP32 firmware. Valid readings are pushed to the queue.
        """
        while self.is_reading:
            try:
                if self.serial_connection and self.serial_connection.in_waiting:
                    line = self.serial_connection.readline().decode('utf-8').strip()
                    if line.startswith("DISTANCE:"):
                        distance = int(line.split(":")[1])
                        self.data_queue.put(
                            {'distance': distance, 'timestamp': time.time()}
                        )
            except Exception as e:
                print(f"  [Section 3.3.1] Error reading ESP32: {e}")

            time.sleep(ESP32_READ_INTERVAL)

    def _mock_read_loop(self):
        """
        Mock sensor data generator for testing without hardware.

        Generates realistic ultrasonic distance patterns simulating:
        1. Sinusoidal approach/recede cycle (2-400cm range)
        2. Gaussian noise (±3mm, matching HC-SR04 ±3mm accuracy)
        3. Occasional close-proximity events (simulating obstacles)

        This allows full pipeline testing:
        - Computer vision pipeline (§3.2) processes real camera frames
        - Sensor fusion (§3.4) combines real camera + mock sensor
        - Threat assessment (§3.5) evaluates fused distances

        The mock pattern creates a realistic driving scenario:
        - Object slowly approaches from 300cm to ~50cm
        - Then recedes back to 300cm
        - Cycle repeats every ~10 seconds
        """
        print("  [Section 3.3.1] Mock sensor generating data...")
        while self.is_reading:
            try:
                elapsed = time.time() - self._mock_time_start

                # Sinusoidal distance pattern: oscillates 50cm – 300cm
                # Period ~10 seconds, simulating approach/recede
                base_distance = 175 + 125 * math.sin(elapsed * 0.6)

                # Add Gaussian noise (±3mm = ±0.3cm, matching HC-SR04 spec)
                noise = random.gauss(0, 0.3)
                distance = max(2, min(400, int(base_distance + noise)))

                # Occasionally simulate sudden close obstacle (5% chance)
                if random.random() < 0.05:
                    distance = random.randint(20, 80)

                # Push to queue (same format as real sensor)
                if not self.data_queue.full():
                    self.data_queue.put(
                        {'distance': distance, 'timestamp': time.time()}
                    )
            except Exception as e:
                print(f"  [Section 3.3.1] Mock sensor error: {e}")

            time.sleep(ESP32_READ_INTERVAL)

    @property
    def is_connected(self):
        """Check if ESP32 is currently connected (or in mock mode)."""
        return self.serial_connection is not None or self.mock_mode
