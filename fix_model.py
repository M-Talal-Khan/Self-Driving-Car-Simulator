import h5py
import numpy as np
from keras.models import Sequential
from keras.layers import Conv2D, Dense, Flatten, Lambda, Dropout
import os

# ---------------- FORCE CPU ----------------
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# ---------------- PATHS ----------------
old_model_path = 'model/model.h5'
new_model_path = 'model/model_fixed.h5'

# ---------------- OPEN OLD MODEL ----------------
print("[INFO] Inspecting old model...")
with h5py.File(old_model_path, 'r') as f:
    print("Keys in the old model:", list(f.keys()))
    # usually keys are: ['model_weights', 'optimizer_weights']

# ---------------- DEFINE NEW MODEL ----------------
# Make sure this architecture matches your old model
model = Sequential()
model.add(Lambda(lambda x: x/255.0, input_shape=(66, 200, 3)))  # normalize
model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='relu', name='conv1'))
model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='relu', name='conv2'))
model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='relu', name='conv3'))
model.add(Conv2D(64, (3, 3), activation='relu', name='conv4'))
model.add(Conv2D(64, (3, 3), activation='relu', name='conv5'))
model.add(Flatten())
model.add(Dense(100, activation='relu', name='fc1'))
model.add(Dropout(0.5))
model.add(Dense(50, activation='relu', name='fc2'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='relu', name='fc3'))
model.add(Dense(1, activation='linear', name='output'))

# ---------------- LOAD WEIGHTS ----------------
print("[INFO] Loading weights from old model...")
with h5py.File(old_model_path, 'r') as f:
    weights_group = f['model_weights']
    for layer in model.layers:
        if layer.name in weights_group:
            print(f"[INFO] Loading weights for layer: {layer.name}")
            g = weights_group[layer.name]
            # sort keys to ensure proper order
            weights = [g[wn][:] for wn in sorted(g.keys())]
            try:
                layer.set_weights(weights)
            except Exception as e:
                print(f"[WARNING] Could not load weights for layer {layer.name}: {e}")

# ---------------- SAVE FIXED MODEL ----------------
print(f"[INFO] Saving fixed model to: {new_model_path}")
model.save(new_model_path)
print("[INFO] Model fixed successfully!")
