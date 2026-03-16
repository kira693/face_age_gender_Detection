# 🎭 Face Recognition · Age · Gender · Landmarks

Real-time face recognition with age estimation, gender classification, and 68-point facial landmark detection — all running live from your webcam.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=flat-square&logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## ✨ Features

| Feature | Details |
|---|---|
| **Face Recognition** | Identifies known faces from images in the project folder |
| **Age Estimation** | Predicts age bracket using a Caffe deep learning model |
| **Gender Classification** | Male / Female prediction with DNN |
| **Facial Landmarks** | 68-point dlib landmark overlay |
| **Threaded Camera** | Background frame reader — no buffer lag |
| **Smart Throttling** | Heavy ML runs every N frames; drawing runs every frame for smooth video |

---

## 🗂️ Project Structure

```
face-recognition-live/
│
├── face_age_gender.py                   # Main script
│
├── advaith.jpg                          # Known face (add your own .jpg/.png here)
│
├── deploy.prototxt                      # Face detection model config
├── res10_300x300_ssd_iter_140000.caffemodel
│
├── age_deploy.prototxt                  # Age model config
├── age_net.caffemodel
│
├── gender_deploy.prototxt               # Gender model config
├── gender_net.caffemodel
│
└── shape_predictor_68_face_landmarks.dat   # dlib landmark model
```

---

## ⚙️ Requirements

```
Python 3.8+
opencv-python
face_recognition
dlib
cmake          # required to build dlib
numpy
```

Install everything at once:

```bash
pip install cmake dlib face_recognition opencv-python numpy
```

> **Windows users:** If `dlib` fails to build, install the pre-built wheel:
> ```bash
> pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.0-cp310-cp310-win_amd64.whl
> ```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/face-recognition-live.git
cd face-recognition-live
```

### 2. Add your known faces
Drop any `.jpg` or `.png` photo of a person into the project folder.
The **filename** (without extension) becomes the displayed name.

```
advaith.jpg   →   displays "Advaith"
alice.png     →   displays "Alice"
```

### 3. Download model files
The `.caffemodel` and `.dat` files are too large for Git.
Download them and place them in the project root:

| File | Source |
|---|---|
| `res10_300x300_ssd_iter_140000.caffemodel` | [OpenCV GitHub](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector) |
| `age_net.caffemodel` + `gender_net.caffemodel` | [Tal Hassner's models](https://talhassner.github.io/home/projects/Adience/Adience-data.html) |
| `shape_predictor_68_face_landmarks.dat` | [dlib model zoo](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) |

### 4. Run
```bash
python face_age_gender.py
```

Press **Q** to quit.

---

## 🛠️ Configuration

At the top of `face_age_gender.py` you can tune these constants:

| Constant | Default | Effect |
|---|---|---|
| `PROCESS_EVERY_N` | `3` | Run ML every N frames (higher = faster, less accurate) |
| `SCALE_FACTOR` | `0.5` | Downscale ratio for recognition step |
| `TOLERANCE` | `0.50` | Face match threshold (lower = stricter) |

---

## 🧠 How It Works

```
Webcam frame (background thread)
        │
        ▼
  Every N frames:
  ┌─────────────────────────────────┐
  │  Downscale → face_recognition   │
  │  Face locations + encodings     │
  │  Compare against known faces    │
  │  Age / Gender DNN inference     │
  └─────────────────────────────────┘
        │
  Every frame:
  ┌─────────────────────────────────┐
  │  Draw cached bounding boxes     │
  │  Draw 68-pt landmarks (dlib)    │
  │  Overlay name / age / gender    │
  └─────────────────────────────────┘
        │
        ▼
    cv2.imshow()
```

The **threaded reader** always grabs the latest frame from the camera buffer, eliminating the stale-frame lag that makes the video feel delayed.

---

## 📸 Adding More Faces

Just drop a clear, front-facing photo into the project folder:

```bash
cp /path/to/friend.jpg ./
```

No code changes needed — the script auto-discovers all `.jpg`/`.png` files at startup.

---

## 📄 License

MIT — free to use, modify, and distribute.
