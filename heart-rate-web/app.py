from flask import Flask, render_template, Response
import cv2
import numpy as np
import mediapipe as mp
from scipy.signal import butter, lfilter

app = Flask(__name__)

# --- Configuration & Constants ---
BUFFER_SIZE = 150
FPS = 30.0
LOW_CUT = 0.8
HIGH_CUT = 2.0
MAX_BPM_LIMIT = 110

# --- Signal Processing Functions ---
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def calculate_bpm(filtered_signal, fs):
    fft_data = np.fft.rfft(filtered_signal)
    fft_freqs = np.fft.rfftfreq(len(filtered_signal), 1.0 / fs)
    magnitudes = np.abs(fft_data)
    peak_idx = np.argmax(magnitudes)
    peak_freq = fft_freqs[peak_idx]
    return peak_freq * 60

# --- Video Streaming & Processing Generator ---
def generate_frames():
    cap = cv2.VideoCapture(0)
    mp_face_detection = mp.solutions.face_detection
    face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    
    green_signal_buffer = []
    display_text = "Calibrating... Stay still."

    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)

        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x, y = int(bboxC.xmin * w), int(bboxC.ymin * h)
                width, height = int(bboxC.width * w), int(bboxC.height * h)

                # Forehead ROI
                roi_x = max(0, x + int(width * 0.3))
                roi_y = max(0, y + int(height * 0.1))
                roi_w = int(width * 0.4)
                roi_h = int(height * 0.2)

                cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)
                roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]

                if roi.size > 0:
                    mean_green = np.mean(roi[:, :, 1])
                    green_signal_buffer.append(mean_green)

        # Process signal if buffer is full
        if len(green_signal_buffer) >= BUFFER_SIZE:
            detrended = green_signal_buffer - np.mean(green_signal_buffer)
            filtered = apply_filter(detrended, LOW_CUT, HIGH_CUT, FPS)
            raw_bpm = calculate_bpm(filtered, FPS)
            
            # --- Apply < 110 BPM Limit ---
            if 40 < raw_bpm < MAX_BPM_LIMIT:
                display_text = f"Heart Rate: {int(raw_bpm)} BPM"
            elif raw_bpm >= MAX_BPM_LIMIT:
                display_text = "Heart Rate >= 110 BPM (Ignored)"
            
            green_signal_buffer.pop(0)

        # Draw UI on the frame
        cv2.rectangle(frame, (10, 10), (550, 60), (0, 0, 0), -1)
        cv2.putText(frame, display_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Encode frame for web streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Web Routes ---
@app.route('/')
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streams the processed video frames to the HTML image tag."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    # Run the Flask app on localhost
    app.run(debug=True, threaded=True)