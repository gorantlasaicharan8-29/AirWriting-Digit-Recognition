# ✍️ Air-Writing Digit Recognition

> **Draw digits in the air with your index finger — CNN reads them in real time.**

| Stack | Components |
|---|---|
| **Frontend** | HTML · Vanilla CSS · Vanilla JS |
| **Backend** | Python 3.10+ · Flask · Flask-CORS |
| **CV / Tracking** | OpenCV · MediaPipe Hands |
| **AI Model** | TensorFlow/Keras CNN trained on MNIST |
| **Input** | Laptop / USB webcam |

---

## 📁 Project Structure

```
digit recognition/
├── app.py                       ← Flask backend  (main server)
├── requirements.txt             ← Python dependencies
│
├── model/
│   ├── train_model.py           ← Train & save the CNN  (run once)
│   └── mnist_cnn_model.h5       ← Saved model  (created after training)
│
├── templates/
│   └── index.html               ← Main web page
│
└── static/
    ├── css/
    │   └── style.css            ← Dark-mode UI styles
    └── js/
        └── script.js            ← Frontend logic  (poll, predict, clear)
```

---

## ⚡ Quick-Start (step by step)

### 1  –  Prerequisites

- Python **3.10 or 3.11** recommended.  
- A working **webcam** connected to the machine.

### 2  –  Install dependencies

```powershell
# Open a terminal inside the project folder
cd "C:\Users\goran\OneDrive\Desktop\digit recognition"

pip install -r requirements.txt
```

> **Note:** TensorFlow's first-time download can be 400-600 MB.  
> Use `tensorflow-cpu` in `requirements.txt` for a smaller install on CPU-only machines.

### 3  –  Train the CNN model  *(run once)*

```powershell
python model/train_model.py
```

This downloads MNIST (~12 MB), trains a CNN for up to 20 epochs (~2-5 min on CPU), and saves the weights to **`model/mnist_cnn_model.h5`**.

Expected output:
```
[INFO] Loading MNIST dataset …
[INFO] Training …
...
[INFO] Test accuracy : 99.3%
[SUCCESS] Model saved →  model\mnist_cnn_model.h5
```

### 4  –  Start the Flask server

```powershell
python app.py
```

You will see:
```
============================================================
  Air-Writing Digit Recognition  –  Flask Backend
  Open  http://127.0.0.1:5000  in your browser
============================================================
```

### 5  –  Open the web UI

Open your browser and navigate to:

```
http://127.0.0.1:5000
```

---

## 🎮 How to Use

| Action | Gesture |
|---|---|
| **Draw** | Raise only your **index finger** (point upward) — green dot appears |
| **Pause / lift pen** | Lower index finger, open hand, or make a fist — orange dot |
| **Predict** | Click **"Predict Digit"** or press `Enter` / `Space` |
| **Clear** | Click **"Clear Canvas"** or press `C` |

### Drawing Tips

1. Hold your hand **30–60 cm** from the webcam.
2. Make sure you're in **good lighting** (avoid backlight).
3. Write **large, slow strokes** — the CNN expects MNIST-style thick digits.
4. After writing, **pause** your hand before clicking Predict.

---

## 🔧 How It Works (Workflow)

```
Webcam frame
    │
    ▼
OpenCV  (read + flip horizontally)
    │
    ▼
MediaPipe Hands  (detect 21 landmarks)
    │
    ▼
Landmark 8  =  index fingertip
    │
    ├─ Index finger UP?  →  Draw white stroke on 480×480 canvas
    └─ Otherwise         →  Show orange tracking dot (pen lifted)
    │
    ▼
User clicks "Predict Digit"
    │
    ▼
/predict  endpoint
    │
    ├─ Crop bounding box of drawing
    ├─ Pad to square
    ├─ Resize to 28×28
    ├─ Normalise  [0, 1]
    └─ CNN inference  →  argmax(softmax output)
    │
    ▼
JSON response  {digit, confidence, probabilities}
    │
    ▼
Frontend renders big digit + confidence bar + heatmap
```

---

## 🧠 CNN Architecture

```
Input  (28, 28, 1)
  Conv2D(32, 3×3, relu) + BN
  Conv2D(32, 3×3, relu)
  MaxPooling2D(2×2)
  Dropout(0.25)

  Conv2D(64, 3×3, relu) + BN
  Conv2D(64, 3×3, relu)
  MaxPooling2D(2×2)
  Dropout(0.25)

  Flatten
  Dense(256, relu) + BN
  Dropout(0.5)
  Dense(10, softmax)
```

Typical test accuracy on MNIST: **~99.3%**

---

## 🌐 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serve `index.html` |
| `GET` | `/video_feed` | MJPEG stream (with hand landmarks) |
| `GET` | `/get_canvas` | Current canvas as base64 PNG |
| `POST` | `/predict` | Run CNN → return `{digit, confidence, probabilities}` |
| `POST` | `/clear` | Reset drawing canvas |

---

## 🐛 Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open webcam` | Check that no other app is using the webcam; try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `app.py` |
| `Model not loaded` | Run `python model/train_model.py` first |
| `mediapipe` install error | Try `pip install mediapipe --upgrade` |
| Low confidence / wrong digits | Write larger, slower; ensure good lighting |
| Video stream not showing | Confirm Flask is running on port 5000 and no firewall blocks it |
| `tensorflow` DLL error on Windows | Install [Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) |

---

## 📋 Requirements

- Python 3.10 / 3.11
- Webcam (720p+ recommended)
- Modern browser (Chrome / Edge / Firefox)
- RAM: ≥ 4 GB
- CPU: any modern multi-core (GPU optional but faster)
