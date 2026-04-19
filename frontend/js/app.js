/**
 * Main Application — Initialization
 * ====================================
 * Entry point for the frontend application.
 * Initializes WebSocket connection and Chart.js visualization.
 *
 * Reference: Section 4.2 (Software Implementation)
 */

// Initialize all components on page load
window.onload = function() {
    const modeSelect = document.getElementById('riskFilterMode');
    if (modeSelect && typeof setDetectionFilterMode === 'function') {
        setDetectionFilterMode(modeSelect.value);
    }
    initSocket();       // Connect to backend (socket_handler.js)
    initFusionChart();  // Initialize chart (fusion_chart.js)
};
