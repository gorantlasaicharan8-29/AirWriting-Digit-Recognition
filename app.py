"""
app.py  ──  Flask backend for Air-Writing Digit Recognition
============================================================
Endpoints
---------
GET  /                     → serve index.html
GET  /video_feed           → MJPEG webcam stream (with hand landmarks drawn)
POST /predict              → receive base64 canvas PNG, return predicted digit
POST /clear                → clear the server-side drawing canvas
GET  /get_canvas           → return the current canvas as a base64 PNG

Run:
    python app.py
"""

import os, base64, io, threading, time
import numpy as np
import cv2
import mediapipe as mp
from flask import Flask, Response, render_template, request, jsonify
from flask_cors import CORS

# ── optional TF / Keras import (graceful fallback) ────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras    
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False
    print("[WARN] TensorFlow not found – prediction endpoint will return dummy results.")

# ─────────────────────────────────────────────────────────────────────────────
# Flask app
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────────────────────
# Load MNIST CNN model
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH_KERAS = os.path.join(os.path.dirname(__file__), "model", "mnist_cnn_model.keras")
MODEL_PATH_H5 = os.path.join(os.path.dirname(__file__), "model", "mnist_cnn_model.h5")
model = None

if _TF_AVAILABLE:
    if os.path.exists(MODEL_PATH_KERAS):
        print(f"[INFO] Loading model from {MODEL_PATH_KERAS} …")
        model = keras.models.load_model(MODEL_PATH_KERAS)
        print("[INFO] Model loaded successfully.")
    elif os.path.exists(MODEL_PATH_H5):
        print(f"[INFO] Loading model from {MODEL_PATH_H5} …")
        model = keras.models.load_model(MODEL_PATH_H5)
        print("[INFO] Model loaded successfully.")
    else:
        print(f"[WARN] Model file not found at {MODEL_PATH_KERAS} or {MODEL_PATH_H5}")
        print("[WARN] Run  python model/train_model.py  first to train the model.")

# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe Hands
# ─────────────────────────────────────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17), (5, 9), (9, 13), (13, 17)
]

# ─────────────────────────────────────────────────────────────────────────────
# Shared state (protected by a lock for thread safety)
# ─────────────────────────────────────────────────────────────────────────────
CANVAS_W, CANVAS_H = 480, 480   # virtual drawing canvas size (square)

lock           = threading.Lock()
canvas         = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
prev_point     = None           # previous index-fingertip position
drawing_active = False          # is the index finger "up" (pen-down)?
last_frame_jpg = None           # latest encoded webcam frame for MJPEG

# ─────────────────────────────────────────────────────────────────────────────
# Camera capture thread
# ─────────────────────────────────────────────────────────────────────────────
cap = None

def _is_index_up(lm, handedness_label):
    """Return True when only the index finger is extended (pen-down gesture)."""

    # Index tip y < index PIP y  →  finger pointing up
    # Flip for mirrored image: we already flip the frame horizontally.
    index_up  = lm[8].y  < lm[6].y   # index tip above PIP
    middle_up = lm[12].y < lm[10].y  # middle tip above PIP
    ring_up   = lm[16].y < lm[14].y
    pinky_up  = lm[20].y < lm[18].y

    # Drawing: index up, rest down
    return index_up and not middle_up and not ring_up and not pinky_up


def capture_loop():
    """Background thread: read frames, run MediaPipe, update canvas."""
    global cap, prev_point, drawing_active, last_frame_jpg

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Webcam capture started.")
    start_time_ms = int(time.time() * 1000)
    last_timestamp_ms = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # Mirror horizontally for natural "mirror" feel
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── MediaPipe hand detection ──────────────────────────────────────────
        timestamp_ms = int(time.time() * 1000) - start_time_ms
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect_for_video(mp_image, timestamp_ms)

        h_frame, w_frame = frame.shape[:2]

        with lock:
            if getattr(result, 'hand_landmarks', None):
                for idx, hand_lm in enumerate(result.hand_landmarks):
                    # Draw hand skeleton on the webcam feed
                    for connection in HAND_CONNECTIONS:
                        start_idx = connection[0]
                        end_idx = connection[1]
                        start_point = (int(hand_lm[start_idx].x * w_frame), int(hand_lm[start_idx].y * h_frame))
                        end_point = (int(hand_lm[end_idx].x * w_frame), int(hand_lm[end_idx].y * h_frame))
                        cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
                    for lmm in hand_lm:
                        cv2.circle(frame, (int(lmm.x * w_frame), int(lmm.y * h_frame)), 4, (0, 0, 255), -1)

                    # Index fingertip (landmark 8)
                    tip = hand_lm[8]
                    cx = int(tip.x * w_frame)
                    cy = int(tip.y * h_frame)

                    # Map fingertip coords → canvas coords
                    cx_c = int(tip.x * CANVAS_W)
                    cy_c = int(tip.y * CANVAS_H)

                    # Determine gesture
                    handedness_label = ""
                    if getattr(result, 'handedness', None):
                        handedness_label = result.handedness[idx][0].category_name

                    is_drawing = _is_index_up(hand_lm, handedness_label)

                    if is_drawing:
                        drawing_active = True
                        if prev_point is not None:
                            cv2.line(canvas, prev_point, (cx_c, cy_c),
                                     (255, 255, 255), thickness=36,
                                     lineType=cv2.LINE_AA)
                        prev_point = (cx_c, cy_c)

                        # Draw cursor on webcam feed
                        cv2.circle(frame, (cx, cy), 12, (0, 255, 100), -1)
                        cv2.circle(frame, (cx, cy), 14, (255, 255, 255), 2)
                    else:
                        prev_point = None
                        drawing_active = False
                        # Show tracking dot (not drawing)
                        cv2.circle(frame, (cx, cy), 10, (0, 120, 255), -1)
            else:
                prev_point = None
                drawing_active = False

        # ── Status overlay ────────────────────────────────────────────────────
        status_text = "Drawing" if drawing_active else "Tracking"
        color = (0, 255, 100) if drawing_active else (0, 175, 255)
        cv2.rectangle(frame, (0, 0), (200, 36), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

        # Encode frame as JPEG
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with lock:
            last_frame_jpg = jpeg.tobytes()


# Start capture thread
capture_thread = threading.Thread(target=capture_loop, daemon=True)
capture_thread.start()

# ─────────────────────────────────────────────────────────────────────────────
# MJPEG generator
# ─────────────────────────────────────────────────────────────────────────────
def _gen_frames():
    while True:
        with lock:
            frame_bytes = last_frame_jpg
        if frame_bytes is None:
            time.sleep(0.03)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.033)   # ≈ 30 fps cap


# ─────────────────────────────────────────────────────────────────────────────
# Helper: preprocess canvas for the model
# ─────────────────────────────────────────────────────────────────────────────
def _preprocess_canvas(canvas_bgr: np.ndarray) -> np.ndarray:
    """
    Convert the white-on-black canvas to a 28×28 float32 array
    that matches the MNIST input format (black background, white digit).
    """
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)

    # Find bounding box of the drawn content
    coords = cv2.findNonZero(gray)
    if coords is None:
        return None   # nothing drawn

    x, y, w, h = cv2.boundingRect(coords)

    # Crop the exact digit
    cropped = gray[y:y+h, x:x+w]
    
    # Scale such that the largest dimension is 20 pixels (MNIST standard inner size)
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Place roughly in the center of a 28x28 bounding box
    padded = np.zeros((28, 28), dtype=np.uint8)
    off_y = (28 - new_h) // 2
    off_x = (28 - new_w) // 2
    padded[off_y:off_y+new_h, off_x:off_x+new_w] = resized

    # Calculate center of mass to perfectly center the digit (as MNIST does)
    M = cv2.moments(padded)
    if M["m00"] != 0:
        cX = M["m10"] / M["m00"]
        cY = M["m01"] / M["m00"]
        
        shift_x = int(round(14.0 - cX))
        shift_y = int(round(14.0 - cY))
        
        M_trans = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        padded = cv2.warpAffine(padded, M_trans, (28, 28))

    # Normalize
    img = padded.astype("float32") / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream of the webcam with hand landmarks."""
    return Response(
        _gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict the digit drawn on the server-side canvas.
    Returns JSON: { digit, confidence, probabilities, canvas_image }
    """
    with lock:
        current_canvas = canvas.copy()

    # Always return the canvas image (for frontend display)
    _, buf = cv2.imencode(".png", current_canvas)
    canvas_b64 = base64.b64encode(buf).decode("utf-8")

    # Check if anything was drawn
    gray_check = cv2.cvtColor(current_canvas, cv2.COLOR_BGR2GRAY)
    if gray_check.max() == 0:
        return jsonify({
            "success": False,
            "message": "Canvas is empty – please draw a digit first.",
            "canvas_image": canvas_b64,
        })

    if model is None:
        return jsonify({
            "success": False,
            "message": "Model not loaded. Run: python model/train_model.py",
            "canvas_image": canvas_b64,
        })

    img = _preprocess_canvas(current_canvas)
    if img is None:
        return jsonify({
            "success": False,
            "message": "Failed to preprocess the canvas image.",
            "canvas_image": canvas_b64,
        })

    probs = model.predict(img, verbose=0)[0]
    digit = int(np.argmax(probs))
    confidence = float(probs[digit]) * 100

    return jsonify({
        "success":       True,
        "digit":         digit,
        "confidence":    round(confidence, 2),
        "probabilities": [round(float(p) * 100, 2) for p in probs],
        "canvas_image":  canvas_b64,
    })


@app.route("/clear", methods=["POST"])
def clear():
    """Reset the drawing canvas."""
    global canvas, prev_point
    with lock:
        canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        prev_point = None
    return jsonify({"success": True, "message": "Canvas cleared."})


@app.route("/get_canvas")
def get_canvas():
    """Return the current canvas as a base64 PNG for live preview."""
    with lock:
        current_canvas = canvas.copy()
    _, buf = cv2.imencode(".png", current_canvas)
    canvas_b64 = base64.b64encode(buf).decode("utf-8")
    return jsonify({"canvas_image": canvas_b64})


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Air-Writing Digit Recognition  –  Flask Backend")
    print("  Open  http://127.0.0.1:5000  in your browser")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
