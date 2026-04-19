/**
 * Video Processor — Webcam & Video Input
 * ========================================
 * Handles webcam access, frame capture, and video upload.
 * Implements the Input Layer of the system architecture (Section 3.1).
 *
 * Camera Configuration (Section 4.1):
 *   - Resolution: 1280×720 (Logitech C920 HD)
 *   - Frame rate: 30 FPS
 *   - FOV: 78°
 *
 * Frame processing sends captured frames to the backend at 200ms
 * intervals via WebSocket for real-time processing.
 *
 * Reference: Section 3.1 (Input Layer), Section 4.1 (Hardware Config)
 */

let videoStream;
let processingInterval;
let detectionFilterMode = 'all';

function setDetectionFilterMode(mode) {
    if (mode === 'all' || mode === 'medium_high' || mode === 'high') {
        detectionFilterMode = mode;
    }
}

function getDetectionFilterMode() {
    return detectionFilterMode;
}

/**
 * Start webcam video capture.
 *
 * Requests camera access at 1280×720 resolution (Section 4.1),
 * displays the live feed, and begins sending frames to the backend
 * every 200ms for real-time processing.
 */
async function startWebcam() {
    try {
        // Section 4.1: Camera resolution 1280×720
        videoStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 1280, height: 720 }
        });

        const videoElement = document.getElementById('videoElement');
        videoElement.srcObject = videoStream;
        videoElement.style.display = 'block';
        document.getElementById('placeholder').style.display = 'none';
        document.getElementById('processedVideo').style.display = 'none';

        // Start real-time processing pipeline
        socket.emit('start_processing', { filter_mode: detectionFilterMode });

        // Send frames to backend every 200ms (~5 FPS to backend)
        processingInterval = setInterval(() => {
            captureAndSendFrame();
        }, 200);

    } catch (error) {
        console.error('[Input Layer] Error accessing webcam:', error);
        alert('Could not access webcam. Please check permissions.');
    }
}

/**
 * Capture current video frame and send to backend via WebSocket.
 *
 * Uses canvas to extract frame as JPEG base64, then sends via
 * Socket.IO 'video_frame' event for processing through the
 * computer vision pipeline (Section 3.2).
 */
function captureAndSendFrame() {
    const videoElement = document.getElementById('videoElement');
    if (!videoElement || !videoElement.videoWidth || !videoElement.videoHeight) return;

    const canvas = document.createElement('canvas');
    canvas.width = videoElement.videoWidth;
    canvas.height = videoElement.videoHeight;

    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoElement, 0, 0);

    const frameData = canvas.toDataURL('image/jpeg', 0.8);
    socket.emit('video_frame', {
        frame: frameData,
        filter_mode: detectionFilterMode
    });
}

/**
 * Stop all video processing and release resources.
 *
 * Stops the webcam stream, clears the processing interval, and
 * notifies the backend to stop sensor reading (Section 3.3.1).
 */
function stopProcessing() {
    if (processingInterval) {
        clearInterval(processingInterval);
    }

    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
        videoStream = null;
    }

    socket.emit('stop_processing', {});

    document.getElementById('videoElement').style.display = 'none';
    document.getElementById('processedVideo').style.display = 'none';
    document.getElementById('placeholder').style.display = 'block';
}

/**
 * Upload and process a video file by playing it through the real-time pipeline.
 *
 * Simulates a webcam feed by playing the video locally and sending
 * frames to the backend via WebSocket at the same 200ms interval.
 *
 * @param {File} file - Video file to process
 */
function uploadVideo(file) {
    if (!file) return;

    try {
        const videoURL = URL.createObjectURL(file);
        const videoElement = document.getElementById('videoElement');

        videoElement.srcObject = null;
        videoElement.src = videoURL;
        videoElement.loop = false;
        videoElement.muted = true;
        videoElement.style.display = 'block';

        document.getElementById('placeholder').style.display = 'none';
        document.getElementById('processedVideo').style.display = 'none';

        videoElement.play();

        // Start processing pipeline
        socket.emit('start_processing', { filter_mode: detectionFilterMode });

        // Clear any old interval just in case
        if (processingInterval) {
            clearInterval(processingInterval);
        }

        // Send frames to backend every 200ms
        processingInterval = setInterval(() => {
            if (videoElement.paused || videoElement.ended) {
                // Stop if video finishes
                clearInterval(processingInterval);
                return;
            }
            captureAndSendFrame();
        }, 200);

    } catch (error) {
        console.error('[Input Layer] Error processing video file:', error);
        alert('Error playing uploaded video file.');
    }
}
