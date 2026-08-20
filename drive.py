import os
import base64
from io import BytesIO

import numpy as np
import cv2
from PIL import Image
from flask import Flask
from flask_socketio import SocketIO
from keras.models import load_model

# ---------------- FORCE CPU ----------------
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ---------------- SERVER SETUP & CONFIG ----------------
app = Flask(__name__)
sio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Control parameters for smoother driving
speed_limit = 13.0          # Slower speed for stable, non-violent driving (default was 30)
steering_multiplier = 1.05  # Restored full turning power for sharp curves
steering_bias = 0.22        # Significantly increased bias to pull the car into the right lane (correct lane)
steering_history = []      # For 5-frame moving average smoothing

# ---------------- IMAGE PREPROCESSING ----------------
def img_preprocess(img):
    """Crop, resize, blur, and convert to YUV (normalization is handled by model Lambda layer)."""
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    return img

# ---------------- CONTROL FUNCTION ----------------
def send_control(steering_angle, throttle):
    """Send steering and throttle commands to the simulator."""
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })

# ---------------- SOCKETIO EVENTS ----------------
@sio.on('connect')
def connect():
    print("[INFO] Client connected")
    send_control(0, 0)

@sio.on('telemetry')
def telemetry(data):
    if not data:
        print("[WARNING] Empty telemetry data received")
        return

    try:
        # Extract speed and image
        speed = float(data.get('speed', 0))
        image_str = data.get('image')
        if image_str is None:
            print("[WARNING] No image data received")
            return

        # Preprocess image
        image_pil = Image.open(BytesIO(base64.b64decode(image_str)))
        image_np = np.asarray(image_pil)
        
        # Calculate road portion brightness (narrow box directly in front, avoiding side grass/curbs)
        # Asphalt is dark (~50 to 70), concrete bridge is light grey (~110 to 130)
        road_portion = image_np[120:145, 120:200, :]
        road_gray = cv2.cvtColor(road_portion, cv2.COLOR_RGB2GRAY)
        avg_brightness = float(np.mean(road_gray))
        
        # Detect bridge (threshold set to 95.0 for the narrow road-only crop)
        on_bridge = avg_brightness > 95.0
        
        # Dynamic parameter scaling based on environment
        current_speed_limit = 8.5 if on_bridge else speed_limit
        current_multiplier = 1.25 if on_bridge else steering_multiplier
        history_window = 3 if on_bridge else 5

        # Perform standard image preprocessing
        image = img_preprocess(image_np)
        image = image.reshape((1, 66, 200, 3))

        # Predict steering
        raw_steering = float(model.predict(image))
        
        # Apply scaling and bias correction
        raw_steering = (raw_steering * current_multiplier) + steering_bias

        # Dynamic-frame moving average smoothing to prevent sudden/violent jerks
        global steering_history
        steering_history.append(raw_steering)
        
        # Trim queue if we transition environments
        while len(steering_history) > history_window:
            steering_history.pop(0)
            
        steering_angle = sum(steering_history) / len(steering_history)

        # Adaptive throttle: slow down automatically when steering sharply
        target_speed = current_speed_limit - (abs(steering_angle) * 10.0)
        target_speed = max(6.0 if on_bridge else 7.0, target_speed)  # Ensure speed doesn't drop too low
        throttle = 1.0 - speed / target_speed
        
        # Clamp throttle to prevent negative values (which trigger brakes/reverse in simulator)
        throttle = max(0.05, throttle)

        # Print debug logs
        bridge_str = " [BRIDGE]" if on_bridge else ""
        print(f"[INFO] Speed: {speed:.2f}, Steering: {steering_angle:.4f}, Throttle: {throttle:.4f}, Brightness: {avg_brightness:.1f}{bridge_str}")

        # Send control commands
        send_control(steering_angle, throttle)

    except Exception as e:
        print("[ERROR] Telemetry processing failed:", e)

# ---------------- MAIN ----------------
if __name__ == '__main__':
    print("[INFO] Loading model...")
    model = load_model('model/model_fixed.h5')
    print("[INFO] Model loaded successfully!")

    print("[INFO] Starting server on port 4567...")
    # Properly start Flask-SocketIO server
    sio.run(app, host='0.0.0.0', port=4567)
