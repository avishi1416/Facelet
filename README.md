<div align="center">

# 🎭 Facelet

### Be seen without being on camera.

**A live 3D avatar that copies your face in real time — in any browser, on any laptop or phone.**<br>
Your video never leaves your device. A call would send **61 bytes per frame** instead of video.

<br>

## 👉 [**Try it live: avishi1416.github.io/Facelet**](https://avishi1416.github.io/Facelet/) 👈

*Open the link, allow the camera, and the avatar copies you. No install, no sign-up.*

<br>

![Runs in the browser](https://img.shields.io/badge/runs%20in-any%20browser-4f7cff)
![No GPU needed](https://img.shields.io/badge/GPU-not%20needed-2ea44f)
![Video never uploaded](https://img.shields.io/badge/video-never%20uploaded-8a2be2)
![61 bytes per frame](https://img.shields.io/badge/data-61%20bytes%2Fframe-orange)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![three.js](https://img.shields.io/badge/three.js-r170-000000?logo=threedotjs)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-0097A7)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx)

</div>

<!-- Tip: record a 5-second screen clip of you smiling and turning your head, save it as docs/demo.gif,
     and replace this comment with:  <p align="center"><img src="docs/demo.gif" width="720"></p> -->

---

## 💡 The problem

In online classes and meetings on weak internet, most students **switch their cameras off**. Video takes too much data, the call freezes, or they don't want to show their face or their room. The teacher ends up talking to a wall of black boxes and can't see who is confused, smiling or lost.

**Facelet keeps your reactions visible without sending your video.** Your webcam drives a 3D avatar that blinks, smiles, talks, raises its eyebrows and turns its head with you. Others only ever see the avatar.

| | 📹 Normal video call | 🎭 Facelet |
|---|---|---|
| What is sent | Your full camera picture | 52 expression numbers + 3 head angles |
| Data per frame | Thousands of bytes (compressed video) | **61 bytes** |
| Your face and room | Visible to everyone | **Never leave your device** |
| Hardware | Webcam + good internet | Any webcam, any laptop or phone |
| Works when the network is bad | Freezes and blurs | Keeps working: one frame fits in a single tiny packet |

---

## 🚀 What makes Facelet different

Research on digital avatars in 2025–26 is racing towards **photoreal 3D heads** (Gaussian-splatting and neural head avatars such as LAM 2025 and FastGHA 2026). They look stunning, but they need a powerful GPU, a phone scan of your head or a VR headset. Apple Memoji needs an iPhone with a depth camera.

**Facelet goes the other way: an avatar for everyone.**

| | Photoreal research avatars | Apple Memoji | **Facelet** |
|---|:---:|:---:|:---:|
| Runs on an ordinary laptop, no GPU | ❌ | ❌ | ✅ |
| Runs in a browser, no install | ❌ | ❌ | ✅ |
| Works on any phone or laptop | ❌ | iPhone only | ✅ |
| Camera video stays on the device | varies | ✅ | ✅ |
| Data a call needs | high | — | **~1.8 KB/s** at 30 FPS |
| Own trained emotion model | — | — | ✅ |
| Open source | some | ❌ | ✅ |

**Three ideas sit at the heart of Facelet:**

1. 🖥️ **Any device.** It runs on a normal CPU with a basic webcam, entirely inside the browser.
2. 🔒 **Private by design.** Face tracking runs locally. The website never uploads a single camera pixel. In the Python version the camera picture is served only to the laptop itself, and other devices get "403 Forbidden".
3. 📉 **Ultra-low data.** The face is reduced to numbers and packed into a **61-byte binary frame**, about 1.8 KB/s at 30 frames per second.

---

## 🧠 How it works

```mermaid
flowchart LR
    A[📷 Webcam] --> B[BlazeFace<br/>CNN<br/><i>find the face</i>]
    B --> C[Face Mesh<br/>CNN<br/><i>478 3D points</i>]
    C --> D[Blendshape<br/>MLP-Mixer<br/><i>52 expressions</i>]
    C --> E[Head pose<br/><i>yaw · pitch · roll</i>]
    C --> F[Emotion CNN<br/><i>trained by me</i><br/>7 emotions]
    D --> G[Smoothing<br/>+ gains]
    E --> G
    G --> H[📦 61-byte frame]
    F --> H
    H --> I[🎭 3D avatar<br/>three.js + VRM]
```

1. **See:** the webcam frame goes into Google's MediaPipe Face Landmarker, which runs three deep networks one after another (table below).
2. **Understand:** out come **52 expression scores** between 0 and 1 (left blink, jaw open, smile, brow raise and so on) and a **4×4 head transformation matrix**. That matrix is turned into yaw, pitch and roll angles.
3. **Clean up:** an exponential moving-average filter removes jitter. Expressions that cameras under-read (smiles, brows) get a small boost, so the avatar looks as lively as you.
4. **Pack:** everything fits in one 61-byte frame (layout below).
5. **Animate:** three.js renders the avatar.
   - The *Realistic head* uses all 52 expressions directly as morph targets (pre-sculpted face shapes blended together).
   - The *Girl* and *Boy* VRoid avatars have about 12 face shapes, so Facelet maps the 52 scores onto them. For example, a closed-mouth smile stays closed rather than opening the jaw.

### 🤖 Deep-learning models

| # | Model | Architecture | What it does | Trained by |
|---|---|---|---|---|
| 1 | **BlazeFace** | Lightweight single-shot CNN detector | Finds the face in the frame | Google (MediaPipe) |
| 2 | **Face Mesh** | MobileNet-style CNN | Predicts 478 3D landmarks on the face | Google (MediaPipe) |
| 3 | **Blendshape model** | MLP-Mixer | Turns the landmarks into 52 ARKit-style expression scores | Google (MediaPipe) |
| 4 | **Emotion CNN** | 4-block convolutional network | Classifies 7 emotions: angry, disgust, fear, happy, sad, surprise, neutral | **This project:** trained on FER-2013 in [`training/train_emotion.ipynb`](training/train_emotion.ipynb), exported to ONNX |

The emotion CNN runs locally with ONNX Runtime: in Python on the laptop, and as WebAssembly in the browser. It runs on every 5th frame, because emotions change more slowly than blinks.

### 📦 The 61-byte frame

```
┌─────────┬───────────────────────────┬──────────────────┬─────────┬────────────┐
│ version │   52 expression scores    │ yaw  pitch  roll │ emotion │ time (ms)  │
│ 1 byte  │   52 bytes (0–255 each)   │ 3 bytes (±127°)  │ 1 byte  │  4 bytes   │
└─────────┴───────────────────────────┴──────────────────┴─────────┴────────────┘
                                   = 61 bytes
```

The format is defined once in [`facelet/protocol.py`](facelet/protocol.py) (`struct "<B52B3bBI"`) and mirrored in the browser.

---

## ✨ Features

- 🎭 **Three avatars:** Girl, Boy (VRoid, head-and-shoulders framing) and a Realistic head with all 52 expressions
- 🎨 **Skin tones and styling:** six skin tones. Hair, eye and clothing colours are recoloured in code.
- 🪞 **Mirror view:** your camera and the avatar side by side, and the avatar turns the way you turn
- 📊 **Live stats:** data use per second and camera-to-screen latency
- 📞 **Avatar call (Python version):** a second laptop sees only the avatar, receiving frames over WebSocket
- 📱 **Responsive:** the panes stack vertically on phones
- 🧪 **Tested:** 25 Python tests and 9 JavaScript tests. The browser's head-angle maths was checked against the Python version on the same photo, and they agree within about 2°.

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| Face tracking | MediaPipe Face Landmarker (Python 0.10.21 · Web tasks-vision 0.10.21) |
| Own model | TensorFlow/Keras CNN → ONNX · ONNX Runtime (Python) · onnxruntime-web (WASM) |
| 3D rendering | three.js r170 · @pixiv/three-vrm 3.4.4 · glTF / VRM models |
| Backend (Python mode) | Python 3.11 · OpenCV · NumPy · websockets · built-in HTTP server |
| Measurement | FFmpeg (H.264 baseline via imageio-ffmpeg) · per-second CSV logs |
| Hosting | GitHub Pages, deployed by GitHub Actions on every push |
| Testing | pytest · Node.js test runner |

---

## 📏 Measurements

| Metric | Result |
|---|---|
| Data per frame | **61 bytes** (fixed size) |
| Avatar data rate | about **1 KB/s** measured; at most ~1.8 KB/s at 30 FPS |
| Same webcam as H.264 video (640×480, 30 fps, CRF 23) | 42.5 KB/s, on a short still clip, *before* any movement |
| Camera-to-screen latency | about **78 ms** |
| Frame rate | 12–17 FPS on a laptop running on battery; 27 FPS in testing |

> The comparison uses **compressed** H.264 video, the way real video calls send it, not raw video, so the comparison is fair. Movement makes video much bigger, but the avatar stays at 61 bytes per frame. Run the full 60-second comparison yourself with `measure/video_baseline.py` (see below).

---

## 🏃 Run it yourself

### Option 1: website (no install)

Open **https://avishi1416.github.io/Facelet/** and allow the camera.

URL options: `?avatar=girl`, `?avatar=boy` or `?avatar=head`.

### Option 2: Python version (with avatar calls and measurements)

Windows, Python 3.11:

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Then **double-click `run.bat`**. The browser opens with your camera on the left and the avatar on the right.

- **Avatar call:** on a second laptop on the same Wi-Fi (or a phone hotspot), open the "Viewer (call)" address printed in the terminal, e.g. `http://192.168.x.x:8000/?role=viewer`. It shows only the avatar. When Windows asks, allow Python through the firewall. College Wi-Fi often blocks laptop-to-laptop connections, so use a hotspot if it doesn't connect.
- **Preview the website locally:** double-click `preview_website.bat`. Close `run.bat` first, because both use port 8000.
- **To stop:** press Ctrl+C in the black window.

MediaPipe is pinned to 0.10.21 because Windows Smart App Control blocks the newer version's library.

### Train the emotion CNN

Open [`training/train_emotion.ipynb`](training/train_emotion.ipynb) in Google Colab with a T4 GPU and select **Run all**. Then unzip the downloaded `facelet_emotion.zip`:
- Put `emotion_cnn.onnx` in `models/`, and in `web/models/` for the website.
- Put the `results/` files (accuracy, confusion matrix) in `training/results/`.

Until then, Facelet runs without the emotion label.

### Measure data use against video

Run Facelet for about 60 seconds, then:

```
.venv\Scripts\python -m measure.video_baseline --seconds 60 --avatar-log logs\session-XXXX.csv
```

This records the same webcam as H.264 video and prints how many times less data Facelet uses. Move naturally in both recordings.

### Tests

```
.venv\Scripts\python -m pytest
node --test tests/js/tracking.test.mjs
```

---

## 📁 Project layout

```
facelet/     protocol.py (61-byte frame) · filters.py (angles, smoothing) · tracker.py (MediaPipe)
             emotion.py (ONNX emotion CNN) · server.py (HTTP + WebSocket)
web/         index.html · avatar.js (three.js + VRM) · tracking.js (browser tracking) · models/ · vendor/
training/    train_emotion.ipynb (Colab: FER-2013 → CNN → ONNX)
measure/     video_baseline.py (H.264 comparison)
tests/       Python tests · js/ browser-maths tests
docs/        design and plan
```

---

## 🌍 Where it can be used

- 🎓 **Online classes on weak internet:** students stay "present" with their reactions, at almost no data cost
- 🔒 **Privacy:** for people who don't want to show their face or home
- 💬 **Counselling and support calls:** people can express themselves without being on camera
- 🎥 **Streaming and VTubing:** a free avatar with no special hardware
- 🧒 **Emotion learning:** children can see expressions and emotion labels mirrored back

---

## 🙏 Credits

- **Girl and boy avatars:** the VRoid Studio sample models "Sendagaya Shino" and "Sakurada Fumiriya" by VRoid Project (pixiv). Their licence allows anyone to use, modify and redistribute them. Restyled in code: hair, eye and top colours changed, uniform bow and tie hidden. Shown with [three-vrm](https://github.com/pixiv/three-vrm) (MIT).
- **3D head:** "facecap.glb" from the three.js examples, by [Face Cap](https://www.bannaflak.com/face-cap). See `web/models/LICENSE.txt`.
- [three.js](https://threejs.org) (MIT) · [MediaPipe](https://ai.google.dev/edge/mediapipe) by Google (Apache 2.0) · [ONNX Runtime](https://onnxruntime.ai) (MIT) · FER-2013 dataset

<div align="center">

**Built by Avishi Mehrotra as a pre-final year project.**

</div>
