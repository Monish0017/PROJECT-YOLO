/**
 * UI Updater — DOM Update Functions
 * ====================================
 * Handles all DOM updates for detection results display.
 * Implements the Output Layer visualization (Section 3.1).
 *
 * Display sections:
 *   - Vehicle list (§3.2.1 detections)
 *   - Obstacle list (§3.2.3 detections)
 *   - Traffic sign list (§3.2.4 detections)
 *   - Sensor fusion analysis (§3.4 results)
 *   - Statistics counters
 *
 * Reference: Section 3.1 (Output Layer)
 */

/**
 * Handle a fully processed frame result from the backend.
 *
 * Updates all UI sections with the latest detection data:
 * processed video display, stats counters, detection lists,
 * fusion display, and the real-time chart.
 *
 * @param {Object} data - Processed frame data from backend
 */
function handleProcessedFrame(data) {
    // Display annotated frame
    document.getElementById('processedVideo').src = data.frame;
    document.getElementById('processedVideo').style.display = 'block';
    document.getElementById('videoElement').style.display = 'none';

    const vehicles = (data.vehicles || []).filter(v => (v.confidence || 0) >= 0.45);
    const obstacleTypes = new Set(['traffic cone', 'pothole', 'debris', 'speedbump']);
    const obstacles = (data.obstacles || []).filter(o => {
        if (!obstacleTypes.has(o.type)) {
            return false;
        }
        const conf = o.confidence || 0;
        if (o.type === 'traffic cone') {
            return conf >= 0.08;
        }
        if (o.type === 'pothole') {
            return conf >= 0.12;
        }
        return conf >= 0.45;
    });
    const signs = (data.signs || []).filter(s => s.confidence >= 0.35);

    // Update stats counters
    document.getElementById('vehicleCount').textContent = vehicles.length;
    document.getElementById('obstacleCount').textContent = obstacles.length;
    document.getElementById('sensorDistance').textContent =
        data.sensor_distance ? `${data.sensor_distance} cm` : '--';

    // Count active alerts (§3.5 threat level > 0.6)
    const fusedAlerts = ((data.fusion_result && data.fusion_result.fused_obstacles) || [])
        .filter(o => o.alert);
    const alertCount = fusedAlerts.length;
    document.getElementById('alertCount').textContent = alertCount;

    // Update detection lists
    updateVehicleList(vehicles);
    updateObstacleList(obstacles);
    updateSignList(signs);

    // Update sensor fusion display (§3.4)
    updateFusionDisplay(data.fusion_result);

    // Update real-time chart
    updateFusionChart(data.fusion_result);
}

function includeByMode(obstacle, mode) {
    const threat = obstacle.threat_level || 0;
    if (mode === 'all') {
        return true;
    }
    if (mode === 'medium_high') {
        return threat >= 0.4;
    }
    return obstacle.alert || threat >= 0.7;
}

/**
 * Update vehicle detection list — Section 3.2.1
 *
 * Displays detected vehicles with classification (Table 2),
 * distance (Eq. 2), and threat-based color coding.
 *
 * @param {Array} vehicles - Detected vehicles from YOLOv8
 */
function updateVehicleList(vehicles) {
    const container = document.getElementById('vehicleList');

    if (vehicles.length === 0) {
        container.innerHTML = '<div style="color: #999; text-align: center; padding: 20px;">No vehicles detected</div>';
        return;
    }

    container.innerHTML = vehicles.map(v => {
        const distance = Math.round(v.fused_distance || v.distance || 0);
        const alertClass = distance < 100 ? 'alert' : (distance < 200 ? 'warning' : '');
        const badge = distance < 100 ? 'alert-badge' : (distance < 200 ? 'warning-badge' : 'safe-badge');
        const badgeText = distance < 100 ? 'ALERT' : (distance < 200 ? 'WARNING' : 'SAFE');

        return `
            <div class="detection-item ${alertClass}">
                <div>
                    <strong>${v.type}</strong> (${v.class || v.type})<br>
                    <small>Distance: ${distance}cm | Confidence: ${((v.confidence || 0) * 100).toFixed(0)}% | Threat: ${((v.threat_level || 0) * 100).toFixed(0)}%</small>
                </div>
                <span class="${badge}">${badgeText}</span>
            </div>
        `;
    }).join('');
}

/**
 * Update road obstacle list — Section 3.2.3
 *
 * Displays detected road surface anomalies (potholes, speed bumps,
 * debris) classified by aspect ratio (Table 3).
 *
 * @param {Array} obstacles - Detected road obstacles
 */
function updateObstacleList(obstacles) {
    const container = document.getElementById('obstacleList');

    if (obstacles.length === 0) {
        container.innerHTML = '<div style="color: #999; text-align: center; padding: 20px;">No obstacles detected</div>';
        return;
    }

    container.innerHTML = obstacles.map(o => {
        const distance = Math.round(o.fused_distance || o.distance || 0);
        const alertClass = distance < 150 ? 'alert' : 'warning';
        const badge = distance < 150 ? 'alert-badge' : 'warning-badge';
        const badgeText = distance < 150 ? 'DANGER' : 'CAUTION';

        return `
            <div class="detection-item ${alertClass}">
                <div>
                    <strong>${o.type.toUpperCase()}</strong><br>
                    <small>Distance: ${distance}cm | Confidence: ${((o.confidence || 0) * 100).toFixed(0)}% | Threat: ${((o.threat_level || 0) * 100).toFixed(0)}%</small>
                </div>
                <span class="${badge}">${badgeText}</span>
            </div>
        `;
    }).join('');
}

/**
 * Update traffic sign list — Section 3.2.4
 *
 * Displays detected traffic signs with classification and confidence.
 *
 * @param {Array} signs - Detected traffic signs
 */
function updateSignList(signs) {
    const container = document.getElementById('signList');

    if (signs.length === 0) {
        container.innerHTML = '<div style="color: #999; text-align: center; padding: 20px;">No signs detected</div>';
        return;
    }

    container.innerHTML = signs.map(s => `
        <div class="detection-item">
            <div>
                <strong>🚦 ${s.name}</strong><br>
                <small>Confidence: ${(s.confidence * 100).toFixed(0)}%</small>
            </div>
        </div>
    `).join('');
}

/**
 * Update sensor fusion analysis display — Section 3.4
 *
 * Shows Kalman filter status, per-obstacle fusion results including
 * camera distance, sensor distance, fused distance, and threat level.
 *
 * @param {Object} fusionResult - Fusion algorithm output
 */
function updateFusionDisplay(fusionResult) {
    const container = document.getElementById('fusionGrid');

    const mode = typeof getDetectionFilterMode === 'function' ? getDetectionFilterMode() : 'high';

    const obstacles = (fusionResult.fused_obstacles || []).filter(obstacle => includeByMode(obstacle, mode));

    let html = `
        <div class="fusion-card">
            <h4>Fusion Algorithm Status</h4>
            <p style="color: #4CAF50; font-weight: bold;">✓ Active - Kalman Filter Running</p>
            <small>Fused ${obstacles.length} obstacle(s)</small>
        </div>
    `;

    obstacles.forEach((obstacle, index) => {
        const threatPercent = (obstacle.threat_level * 100).toFixed(0);
        const progressClass = obstacle.threat_level > 0.7 ? 'danger' :
                              (obstacle.threat_level > 0.4 ? 'warning' : '');

        html += `
            <div class="fusion-card">
                <h4>Object ${index + 1}: ${obstacle.type}</h4>
                <p><strong>Camera:</strong> ${obstacle.camera_distance || 'N/A'} cm</p>
                <p><strong>Sensor:</strong> ${obstacle.sensor_distance || 'N/A'} cm</p>
                <p><strong>Fused:</strong> ${obstacle.fused_distance ? obstacle.fused_distance.toFixed(0) : 'N/A'} cm</p>
                <div class="progress-bar">
                    <div class="progress-fill ${progressClass}" style="width: ${threatPercent}%">
                        Threat: ${threatPercent}%
                    </div>
                </div>
                ${obstacle.alert ? '<p style="color: #f44336; font-weight: bold;">⚠️ ALERT: Too Close!</p>' : ''}
            </div>
        `;
    });

    container.innerHTML = html;
}
