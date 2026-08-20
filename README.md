# 🚗 Self-Driving Car Simulator — Deep Learning Autonomous Steering

A deep learning project that trains a convolutional neural network (CNN) to autonomously steer a car in the [Udacity Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim). The model predicts steering angles from dashboard camera images in real time, enabling the car to drive itself around the track without human intervention.

![Python](https://img.shields.io/badge/Python-3.7-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-1.15-orange?logo=tensorflow)
![Keras](https://img.shields.io/badge/Keras-2.2.4-red?logo=keras)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5-green?logo=opencv)
![Flask](https://img.shields.io/badge/Flask--SocketIO-4.1-lightgrey?logo=flask)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Environment Setup](#environment-setup)
- [How to Run](#how-to-run)
- [Training the Model](#training-the-model)
- [How It Works](#how-it-works)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project implements an **end-to-end deep learning** approach for self-driving cars, inspired by [NVIDIA's paper on End-to-End Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316). The system:

1. **Collects** dashboard camera images and corresponding steering angles from the simulator (training mode)
2. **Trains** a CNN model on Google Colab to predict steering angles from images
3. **Drives** the car autonomously in the simulator using the trained model via a real-time SocketIO connection

The autonomous driving server (`drive.py`) includes several advanced features:
- **Bridge detection** using road surface brightness analysis
- **Adaptive speed control** that slows down on bridges and sharp turns
- **Steering smoothing** with a dynamic moving-average filter to prevent jerky movements
- **Right-lane bias correction** to keep the car in the correct lane

---

## Project Architecture

```
┌──────────────────┐     SocketIO      ┌──────────────────┐
│                  │  ←── telemetry ──  │                  │
│   drive.py       │   (camera image,  │  Unity Simulator  │
│   (Python)       │    speed, etc.)   │   (Game Engine)   │
│                  │                   │                  │
│  ┌────────────┐  │  ── steering ──→  │                  │
│  │ CNN Model  │  │    throttle       │                  │
│  │ (Keras)    │  │                   │                  │
│  └────────────┘  │                   │                  │
└──────────────────┘                   └──────────────────┘
```

---

## Model Architecture

The CNN is based on the **NVIDIA self-driving car architecture** with modifications:

| Layer | Type | Output Shape | Parameters |
|-------|------|-------------|------------|
| 1 | Lambda (Normalization x/255) | (66, 200, 3) | 0 |
| 2 | Conv2D (24 filters, 5×5, stride 2) | (31, 98, 24) | 1,824 |
| 3 | Conv2D (36 filters, 5×5, stride 2) | (14, 47, 36) | 21,636 |
| 4 | Conv2D (48 filters, 5×5, stride 2) | (5, 22, 48) | 43,248 |
| 5 | Conv2D (64 filters, 3×3) | (3, 20, 64) | 27,712 |
| 6 | Conv2D (64 filters, 3×3) | (1, 18, 64) | 36,928 |
| 7 | Flatten | (1152) | 0 |
| 8 | Dense (100) + ReLU | (100) | 115,300 |
| 9 | Dropout (0.5) | (100) | 0 |
| 10 | Dense (50) + ReLU | (50) | 5,050 |
| 11 | Dropout (0.5) | (50) | 0 |
| 12 | Dense (10) + ReLU | (10) | 510 |
| 13 | Dense (1) — Linear output | (1) | 11 |

**Total Parameters:** ~252,219

---

## Project Structure

```
├── drive.py                              # Autonomous driving server (connects to simulator)
├── fix_model.py                          # Script to rebuild & fix the .h5 model file
├── Driving Simulator code.ipynb          # Jupyter notebook for training (Google Colab)
├── model/
│   ├── model.h5                          # Original trained model
│   └── model_fixed.h5                    # Fixed/rebuilt model (used by drive.py)
├── environment.yml                       # Conda environment specification
├── requirements.txt                      # Python package requirements
├── Default Windows desktop 64-bit.exe    # Udacity Simulator (Windows) *
├── Default Windows desktop 64-bit_Data/  # Simulator data files *
└── README.md                             # This file
```

> \* The simulator executable and its data files are **not included** in this repository due to file size limits. See [Prerequisites](#prerequisites) for download instructions.

---

## Prerequisites

1. **Anaconda or Miniconda** — [Download here](https://www.anaconda.com/download)
2. **Udacity Self-Driving Car Simulator** — [Download from GitHub Releases](https://github.com/udacity/self-driving-car-sim/releases)
   - Download the **Windows 64-bit** build (or your platform's build)
   - Extract it into the project root directory
3. **Git** — [Download here](https://git-scm.com/downloads)

---

## Environment Setup

This project uses **Python 3.7** with **TensorFlow 1.15** and **Keras 2.2.4**. Follow the steps below to set up the conda environment.

### Option 1: Create from `environment.yml` (Recommended)

```bash
# Clone this repository
git clone https://github.com/<your-username>/self-driving-car-simulator.git
cd self-driving-car-simulator

# Create the conda environment
conda env create -f environment.yml

# Activate the environment
conda activate tf1
```

### Option 2: Manual Setup

```bash
# Create a new conda environment with Python 3.7
conda create -n tf1 python=3.7 -y

# Activate the environment
conda activate tf1

# Install the required packages
pip install tensorflow==1.15.0
pip install keras==2.2.4
pip install opencv-python==4.5.5.64
pip install numpy==1.19.5
pip install flask==1.1.4
pip install flask-socketio==4.1.1
pip install python-socketio==4.3.0
pip install python-engineio==3.14.2
pip install eventlet==0.33.3
pip install pillow==8.4.0
pip install h5py==2.10.0
pip install matplotlib==3.3.4
pip install scipy==1.7.3
```

### Key Python Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.7.16 | Runtime |
| TensorFlow | 1.15.0 | Deep learning backend |
| Keras | 2.2.4 | Neural network API |
| OpenCV | 4.5.5.64 | Image preprocessing |
| NumPy | 1.19.5 | Numerical operations |
| Flask | 1.1.4 | Web server |
| Flask-SocketIO | 4.1.1 | Real-time communication with simulator |
| python-socketio | 4.3.0 | SocketIO client/server |
| python-engineio | 3.14.2 | Engine.IO protocol |
| eventlet | 0.33.3 | Async networking |
| Pillow | 8.4.0 | Image decoding |
| h5py | 2.10.0 | HDF5 model file I/O |

> ⚠️ **Important:** The specific versions listed above are critical. TensorFlow 1.15 requires Python 3.7 and is incompatible with newer Python versions.

---

## How to Run

### Step 1: Activate the Environment

```bash
conda activate tf1
```

### Step 2: Start the Driving Server

```bash
python drive.py
```

You should see:
```
[INFO] Loading model...
[INFO] Model loaded successfully!
[INFO] Starting server on port 4567...
```

### Step 3: Launch the Simulator

1. Open `Default Windows desktop 64-bit.exe` (the Udacity simulator)
2. Select a **screen resolution** and click **Play**
3. Choose **Autonomous Mode**
4. The simulator will connect to the Python server automatically

Once connected, you'll see real-time telemetry in the terminal:
```
[INFO] Client connected
[INFO] Speed: 4.68, Steering: -0.3102, Throttle: 0.2193, Brightness: 213.5 [BRIDGE]
```

### Step 4: Watch the Car Drive Itself! 🎉

The car will autonomously navigate the track using the trained CNN model.

---

## Training the Model

The model was trained on **Google Colab** using the notebook `Driving Simulator code.ipynb`.

### Training Data Collection

1. Open the simulator in **Training Mode**
2. Drive the car manually around the track (multiple laps recommended)
3. The simulator records dashboard images (center, left, right cameras) and steering angles to a CSV file

### Training Pipeline

1. **Data loading** — Combines CSV logs from multiple training sessions
2. **Data balancing** — Reduces zero-steering samples from the dataset to prevent bias toward straight driving
3. **Data augmentation** — Applies random flips, brightness changes, and zooms to increase training variety
4. **Image preprocessing** — Resizes images to 66×200, converts BGR→RGB
5. **Model training** — Trains the NVIDIA-architecture CNN for 15+ epochs with MSE loss
6. **Model export** — Saves as `.h5` file for use with `drive.py`

### Fixing the Model (if needed)

If the exported `.h5` model has compatibility issues, run:

```bash
python fix_model.py
```

This rebuilds the model architecture, loads the trained weights, and saves a clean `model/model_fixed.h5`.

---

## How It Works

### Image Preprocessing Pipeline (`drive.py`)

```
Raw Image (320×160×3)
    ↓ Crop (rows 60-135) — removes sky and car hood
    ↓ Convert RGB → YUV — better color space for driving
    ↓ Gaussian Blur (3×3) — reduces noise
    ↓ Resize to 200×66 — match model input
    ↓ Feed to CNN → Predicted steering angle
```

### Driving Control Logic

- **Bridge detection:** Analyzes road surface brightness (asphalt ~50-70 vs bridge ~110-130) to dynamically adjust driving parameters
- **Speed control:** Limits speed to 13 mph normally, 8.5 mph on bridges; further reduces speed during sharp turns
- **Steering smoothing:** Applies a 5-frame moving average (3-frame on bridges) to prevent jerky steering
- **Right-lane bias:** Adds a +0.22 steering offset to keep the car in the correct lane
- **Throttle clamping:** Ensures throttle never goes negative to avoid braking/reversing

---

## Troubleshooting

### `ImportError: DLL load failed` (SSL related)

This happens when running Python directly without conda activation. Make sure to:
```bash
conda activate tf1
python drive.py
```

Or add the conda environment's Library/bin to your PATH:
```bash
set PATH=C:\Users\<user>\.conda\envs\tf1\Library\bin;%PATH%
```

### `Could not load dynamic library 'cudart64_100.dll'`

This is a harmless warning — it means no GPU is detected and TensorFlow will use CPU. The code already sets `CUDA_VISIBLE_DEVICES=-1` to force CPU mode.

### Simulator doesn't connect

- Make sure `drive.py` is running **before** launching the simulator
- Ensure the server is listening on port **4567** (the default)
- Check that no firewall is blocking the connection

### Model loading warnings

Warnings like `No training configuration found in save file` are normal and can be safely ignored — the model weights are loaded correctly.

---

## License

This project is for educational purposes as part of a Machine Learning course project.

---

## Acknowledgements

- [NVIDIA End-to-End Deep Learning for Self-Driving Cars](https://arxiv.org/abs/1604.07316)
- [Udacity Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim)
- [Udacity Self-Driving Car Nanodegree](https://www.udacity.com/course/self-driving-car-engineer-nanodegree--nd0013)
