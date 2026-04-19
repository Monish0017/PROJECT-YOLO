/**
 * Fusion Chart — Sensor Fusion Visualization
 * =============================================
 * Real-time Chart.js visualization of sensor fusion data.
 * Displays camera distance, sensor distance, and Kalman-fused
 * distance over time.
 *
 * This visualization demonstrates the Kalman filter convergence
 * described in Section 5.3 (Table 8), showing how fused estimates
 * stabilize between camera and sensor readings.
 *
 * Reference: Section 3.4 (Sensor Fusion), Section 5.3 (Convergence)
 */

let fusionChart;

// Data buffers for the chart
const fusionData = {
    labels: [],
    cameraDistances: [],
    sensorDistances: [],
    fusedDistances: []
};

/**
 * Initialize the sensor fusion chart.
 *
 * Creates a line chart with three datasets:
 *   1. Camera Distance (cm) — teal — vision-based estimate (§3.2.2)
 *   2. Sensor Distance (cm) — orange — ultrasonic measurement (§3.3.1)
 *   3. Fused Distance (cm)  — purple — Kalman-filtered result (§3.4)
 *
 * The fused line (bold) should converge between camera and sensor,
 * demonstrating Kalman filter behavior.
 */
function initFusionChart() {
    const ctx = document.getElementById('fusionChart').getContext('2d');
    fusionChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: fusionData.labels,
            datasets: [
                {
                    label: 'Camera Distance (cm) — §3.2.2',
                    data: fusionData.cameraDistances,
                    borderColor: 'rgb(75, 192, 192)',
                    backgroundColor: 'rgba(75, 192, 192, 0.1)',
                    tension: 0.4
                },
                {
                    label: 'Sensor Distance (cm) — §3.3.1',
                    data: fusionData.sensorDistances,
                    borderColor: 'rgb(255, 159, 64)',
                    backgroundColor: 'rgba(255, 159, 64, 0.1)',
                    tension: 0.4
                },
                {
                    label: 'Fused Distance (cm) — §3.4 Kalman',
                    data: fusionData.fusedDistances,
                    borderColor: 'rgb(153, 102, 255)',
                    backgroundColor: 'rgba(153, 102, 255, 0.1)',
                    tension: 0.4,
                    borderWidth: 3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                title: {
                    display: true,
                    text: 'Real-time Sensor Fusion Data (Kalman Filter — Section 3.4)'
                },
                legend: {
                    display: true,
                    position: 'top'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Distance (cm)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Time'
                    }
                }
            }
        }
    });
}

/**
 * Update the fusion chart with new data.
 *
 * Maintains a sliding window of the last 20 data points,
 * plotting camera, sensor, and fused distances over time.
 *
 * @param {Object} fusionResult - Fusion algorithm output
 */
function updateFusionChart(fusionResult) {
    const timestamp = new Date().toLocaleTimeString();

    // Keep last 20 data points (sliding window)
    if (fusionData.labels.length >= 20) {
        fusionData.labels.shift();
        fusionData.cameraDistances.shift();
        fusionData.sensorDistances.shift();
        fusionData.fusedDistances.shift();
    }

    fusionData.labels.push(timestamp);

    // Calculate average distances from fused obstacles
    const obstacles = fusionResult.fused_obstacles || [];
    const avgCamera = obstacles.reduce((sum, o) => sum + (o.camera_distance || 0), 0) / Math.max(obstacles.length, 1);
    const avgSensor = fusionResult.sensor_distance || 0;
    const avgFused = obstacles.reduce((sum, o) => sum + (o.fused_distance || 0), 0) / Math.max(obstacles.length, 1);

    fusionData.cameraDistances.push(avgCamera);
    fusionData.sensorDistances.push(avgSensor);
    fusionData.fusedDistances.push(avgFused);

    fusionChart.update();
}
