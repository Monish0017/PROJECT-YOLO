/**
 * Socket Handler — WebSocket Communication
 * ==========================================
 * Manages Socket.IO connection to the Flask backend.
 * Handles bidirectional real-time data flow as described
 * in Section 4.2 (Software Implementation).
 *
 * Reference: Section 4.2
 */

let socket;

/**
 * Initialize Socket.IO connection to the backend server.
 * Sets up event handlers for connection status and data reception.
 */
function initSocket() {
    socket = io('http://localhost:5000');

    // Handle successful connection
    socket.on('connect', () => {
        console.log('[Output Layer] Connected to backend server');
        document.getElementById('statusIndicator').className = 'status-indicator connected';
        document.getElementById('connectionStatus').textContent = 'Connected';
    });

    // Handle disconnection
    socket.on('disconnect', () => {
        console.log('[Output Layer] Disconnected from server');
        document.getElementById('statusIndicator').className = 'status-indicator disconnected';
        document.getElementById('connectionStatus').textContent = 'Disconnected';
    });

    // Handle processed frame results from backend
    socket.on('frame_processed', (data) => {
        handleProcessedFrame(data);
    });

    // Handle processing errors
    socket.on('processing_error', (data) => {
        console.error('[Processing] Error:', data.error);
        alert('Error: ' + data.error);
    });
}
