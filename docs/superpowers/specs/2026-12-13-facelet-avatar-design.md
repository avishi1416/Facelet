# Facelet — Live Webcam Avatar ("Memoji for everyone") — Design

Date: 2026-12-13
Owner: solo student, pre-final year project, ~1 week
Primary language: Python (one small JavaScript page for 3D display)

## 1. Intent — what and why

A live avatar that copies the user's face in real time (blinks, smiles, mouth, brows, head turns) using only an ordinary laptop webcam, like Apple Memoji but with no iPhone, no GPU, no VR headset.

**Why it is different from 2025–26 research:** recent work (LAM 2025, FastGHA 2026, HRM²Avatar 2025, Mon3tr 2026, Privatar 2026) pushes toward photoreal 3D heads that need GPUs, phone scans or VR headsets. This project goes the other way:

1. **Any device** — runs on a normal laptop CPU with a basic webcam.
2. **Private** — the user's camera video never leaves the laptop; only the avatar is seen by others.
3. **Ultra-low data** — sends ~55 bytes per frame (expression numbers) instead of video. Target: ≥ 50× less data than compressed webcam video, measured.

**Headline use case (for report and viva):** online classes / meetings on weak internet, where students turn cameras off today. With the avatar, their reactions stay visible at almost no data cost. Secondary: privacy (people uncomfortable showing face/room), counselling, VTubers, children's emotion-learning.

**One-line claim:** *"Wherever people need to communicate face-to-face but can't or don't want to share video, this lets them be present as a live avatar using only an ordinary laptop webcam — and we measure that it works."*

## 2. Goals, non-goals, anti-goals

**Goals (must ship)**
- G1. Live avatar: webcam → face tracking → 3D head in the browser copying expressions and head rotation, ≥ 20 FPS on the user's laptop.
- G2. Own trained deep-learning model: emotion CNN trained on FER-2013 (7 classes), label shown above the avatar.
- G3. Avatar "call": a second viewer (other laptop, or second browser window) sees only the avatar, receiving only expression numbers over the network.
- G4. Measurements for the report: data rate (avatar vs compressed video), FPS, end-to-end latency, emotion CNN accuracy + confusion matrix, short user survey (10–15 people).

**Stretch (only if time is left)**
- S1. Option 2 "face replaced": avatar drawn over the user's face in the webcam video, following head position and size.
- S2. Show the avatar as a camera in Google Meet / Zoom via OBS Virtual Camera (no code — OBS window capture of the viewer page).

**Non-goals**
- Photoreal avatars, LivePortrait, Gaussian heads.
- Full body or hand tracking.
- Mobile app.
- Training our own face tracker.
- Audio. (Calls use the normal meeting app's audio or none; this project transmits face only.)
- Two-way call UI. One-way sender → viewer is enough; two-way = both people run the app.

**Anti-goals (failure even if it "works")**
- Avatar jitters or lags so badly it doesn't feel like "it copies me".
- Viewer path secretly sends any video/image data (breaks the privacy claim).
- Data comparison against raw/uncompressed video (unfair, would be caught in viva).
- Time spent beautifying the avatar before G1–G4 work.

## 3. Constraints

- Windows 11 laptop, CPU only, built-in webcam.
- Python **3.11** (MediaPipe wheels are unreliable on newest Pythons).
- One developer, ~7 days.
- Emotion CNN training on **Google Colab** (free GPU); only the saved model is used locally.
- Everything must run offline except the optional two-laptop call (same Wi-Fi or phone hotspot).

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | All-Python 2D cartoon (OpenCV/pygame) | Simplest, 100% Python, but looks flat — not "Memoji". Kept as fallback: Python half is identical. |
| **B (chosen)** | **Python does all AI + networking; a small three.js page renders a 3D head** | Looks like Memoji; all real work and report content stays in Python; ~100–150 lines of JS the student must be able to explain. |
| C | Python driving Blender/Unity | Learning the engine eats the week. Rejected. |

Chosen by the student: **B**. Display: **Option 1, side by side** (webcam window + avatar page); Option 2 (face replaced) is stretch S1.

## 5. Deep-learning models used

| # | Model | Network type | Role | Trained by |
|---|---|---|---|---|
| 1 | BlazeFace | Lightweight CNN, SSD-style single-shot detector | Find face in frame | Google (pretrained, inside MediaPipe) |
| 2 | Face Mesh | MobileNet-style CNN, coordinate regression | 478 3D face landmarks | Google (pretrained) |
| 3 | Blendshapes model ("Blendshapes GHUM") | MLP-Mixer | 52 ARKit-style expression scores (0–1) | Google (pretrained) |
| 4 | **Emotion CNN** | Small CNN (conv blocks + batch-norm + dropout + dense, softmax 7) | Emotion label | **Student, on FER-2013** |

Models 1–3 come from the MediaPipe **Face Landmarker** task (`face_landmarker.task`), configured with `output_face_blendshapes=True` and `output_facial_transformation_matrixes=True`.

## 6. System design

```
 Webcam ─► tracker.py (MediaPipe Face Landmarker) ─► 52 blendshapes + head yaw/pitch/roll
                │                                         │
                ├─► emotion.py (student CNN, every 5th frame) ─► emotion id
                │                                         │
                ▼                                         ▼
       OpenCV preview window              protocol.py packs one frame → ~56 bytes
       (webcam + landmarks + FPS)                         │
                                         server.py: WebSocket broadcast to all viewers
                                                          │
                                   ┌──────────────────────┴───────────────────┐
                                   ▼                                          ▼
                         web/ page on same laptop                 web/ page on other laptop
                         (avatar + emotion + data meter)          (avatar only — "call" view)
```

### 6.1 Python parts

- **`tracker.py`** — opens the webcam (OpenCV), runs Face Landmarker in VIDEO mode, returns per frame: 52 blendshape scores (ordered by name), head yaw/pitch/roll in degrees (from the transformation matrix), face bounding box, or `None` when no face. Mirrors left/right once so the avatar behaves like a mirror.
- **Smoothing** — exponential moving average on blendshapes and angles (one factor, e.g. 0.5) to stop jitter. Some blendshapes (smile, brows) get a gain >1, clamped to 0–1; gains live in one dict.
- **`emotion.py`** — crops the face box, grayscale, 48×48, normalised exactly like training; runs the CNN every 5th frame; returns class id + confidence.
- **`protocol.py`** — one frame = header byte + 52 blendshapes as uint8 (score×255) + 3 angles as int8/int16 + emotion id byte ≈ 56–60 bytes. `pack()` / `unpack()` pair; the JS page implements the same `unpack`. No image data ever enters this format — this is the privacy guarantee.
- **`server.py`** — entry point. Runs the capture loop in a thread; an asyncio WebSocket server (`websockets` library) broadcasts each packed frame to all connected viewers; also serves `web/` over HTTP (stdlib `http.server`) so the GLB loads. Counts bytes sent per second and logs FPS + bytes/sec to a CSV for the report. If no face: send nothing (viewers hold last pose).
- **Two-laptop call** — viewer opens `http://<sender-ip>:8000/?role=viewer`. Same Wi-Fi or phone hotspot; Windows Firewall must allow Python.

### 6.2 Browser part (`web/`)

- `index.html` + `avatar.js` using three.js (vendored locally, no CDN, so it works offline).
- 3D head: the three.js example face model with the 52 ARKit morph targets (`facecap.glb`) — builder must confirm its licence and morph-target names match MediaPipe's names; MediaPipe's own `raccoon_head.glb` sample is the fallback.
- On each WebSocket message: unpack, set `morphTargetInfluences` by name, set head rotation from yaw/pitch/roll.
- Sender view (default): avatar + emotion label + live "data used: X KB/s" meter.
- Viewer view (`?role=viewer`): avatar + emotion label only.
- Every JS block commented so the student can explain it in the viva.

### 6.3 Emotion CNN training (`training/train_emotion.ipynb`, Colab)

- Dataset: FER-2013 (Kaggle), 48×48 grayscale, 7 classes, standard train/test split.
- Model: 4 conv blocks (Conv-BN-ReLU-Conv-BN-ReLU-MaxPool-Dropout), dense 256, softmax 7. Keras/TensorFlow.
- Augmentation: flips, small rotations/shifts. Class weights for "disgust" imbalance (or merge disgust → angry; record the choice).
- Expected test accuracy 60–68% (published SOTA ≈ 73%). Outputs saved for report: accuracy, per-class report, confusion matrix, loss/accuracy curves, model file.
- Local inference loads the saved model. If TensorFlow is too heavy locally, export to TFLite/ONNX and run that instead.

## 7. Measurements (report evidence)

| Metric | How |
|---|---|
| Avatar data rate | Bytes/sec counted in `server.py` over a 60 s session |
| Video baseline | Record the same 60 s of webcam at 640×480, 30 fps; encode with H.264 (libx264 via `imageio-ffmpeg`, CRF 23 / typical video-call bitrate); file size ÷ duration. Never compare against raw frames. |
| FPS | Logged in `server.py`; report on the student's laptop |
| Latency | Timestamp in sender vs time drawn in viewer on same machine (approximate, ms) |
| Emotion CNN | Test accuracy, confusion matrix, per-class precision/recall |
| User survey | Google Form, 10–15 classmates, 1–5 scale: "avatar copied my expressions", "felt natural", "would use on weak internet / for privacy" |

## 8. Tests

- `protocol.pack` → `unpack` round-trip (values within quantisation error, size as expected).
- Smoothing and gain/clamp functions.
- Head-angle extraction from a known rotation matrix.
- Emotion pre-processing produces a 48×48×1 float array in the training range.
No tests for the webcam loop or the browser rendering — checked by running.

## 9. Project layout

```
Facelet/
  facelet/        tracker.py  emotion.py  protocol.py  server.py
  web/            index.html  avatar.js  vendor/three.*  models/*.glb
  models/         face_landmarker.task  emotion_cnn.(keras|tflite)
  training/       train_emotion.ipynb
  measure/        video_baseline.py
  tests/
  requirements.txt  README.md
```

## 10. Week plan (rough)

- Day 1–2: G1 live avatar end-to-end on one laptop.
- Day 3–4: G2 emotion CNN (Colab training runs in background) + integration.
- Day 5: G3 viewer / two-laptop call.
- Day 6–7: G4 measurements, survey, report material. Stretch only after this.

## 11. Known risks

MediaPipe install on wrong Python version; webcam busy/blocked; avatar jitter/mirroring; weak smile/brow values; tracking loss in dim light; GLB must be served over HTTP; FER-2013 low accuracy and weak "disgust"; webcam domain gap for the CNN; CPU load (CNN every 5th frame); firewall / college Wi-Fi blocking the call (use hotspot); unfair video comparison (use H.264). Biggest project risk: spending time on looks before G1–G4.

## 12. Left to the builder

- Exact smoothing factor and per-blendshape gains (tune by eye).
- Exact byte layout of a frame, as long as Python and JS agree and it is ≤ ~64 bytes.
- Threading vs asyncio details in `server.py`.
- Port numbers (suggest 8000 HTTP, 8765 WebSocket).
- Which GLB model, after licence and morph-name check.

## 13. Decisions to check

- Python 3.11; Colab for training; Keras for the CNN.
- One-way sender → viewer call; no audio.
- uint8 quantised binary frames instead of JSON (smaller, the point of the project).
- Webcam preview in an OpenCV window, avatar in the browser, placed side by side on screen (simpler than streaming webcam into the page).
- Emotion CNN runs every 5th frame.
- Survey via Google Form.
