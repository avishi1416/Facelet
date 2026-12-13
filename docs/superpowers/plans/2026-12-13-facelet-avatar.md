# Facelet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A live webcam avatar: Python tracks the face with MediaPipe, sends ~61-byte frames over WebSocket, and a three.js page renders a 3D head copying the user, plus a student-trained emotion CNN and measurements for the report.

**Architecture:** Python (`facelet/`) does capture, MediaPipe Face Landmarker, smoothing, emotion CNN, binary packing, and serves both the static web page (HTTP) and frames (WebSocket). The browser (`web/`) only unpacks frames and drives morph targets + head rotation. No image data ever leaves Python.

**Tech Stack:** Python 3.11, mediapipe (Tasks API), numpy, websockets ≥ 13, onnxruntime, imageio-ffmpeg, pytest; three.js (vendored); Keras/TensorFlow + tf2onnx in Google Colab for training only.

**Spec:** `docs/superpowers/specs/2026-12-13-facelet-avatar-design.md`

## Global Constraints

- Python **3.11** in a venv at `.venv`. Do **not** add `opencv-python` — mediapipe already installs `opencv-contrib-python`; both together conflict.
- CPU only, Windows 11, built-in webcam; must run offline (three.js and models vendored, no CDN).
- Avatar ≥ **20 FPS** on the student's laptop.
- One frame on the wire ≤ ~64 bytes; **no image data** in the wire format (privacy claim).
- Emotion CNN runs every **5th** frame.
- Ports: HTTP **8000**, WebSocket **8765**, bound to `0.0.0.0` so a second laptop can connect.
- Video baseline uses **H.264 (libx264), 640×480, 30 fps, CRF 23** — never raw frames.
- Every JS block commented so the student can explain it in a viva.
- Work on branch `facelet-build`, not `main`.

## Review Focus

1. **No face in frame / face leaves mid-session** → tracker returns `None`, server sends nothing, avatar holds last pose; nothing crashes. (Task 2 test `test_extract_no_face_returns_none`.)
2. **Face partly outside the frame** → emotion crop box is clamped to the image, never empty or negative. (Task 7 test `test_face_box_clamped_at_edges`.)
3. **Out-of-range values** (blendshape > 1 after gain, < 0, head yaw beyond ±127°) → packing clamps instead of raising `struct.error`. (Task 1 test `test_pack_clamps_out_of_range`.)
4. **Viewer closes tab / reconnects mid-stream** → server keeps broadcasting to remaining viewers. (Task 4 test `test_client_disconnect_does_not_stop_broadcast`.)
5. **Webcam busy or blocked** → clear message "Could not open webcam (index N). Close other apps using the camera or check Windows camera privacy settings." and non-zero exit, not a traceback. (Task 3 test `test_open_camera_failure_message`.)

---

## File Structure

```
facelet/__init__.py
facelet/protocol.py     BLENDSHAPE_NAMES, EMOTIONS, pack(), unpack()        (Task 1)
facelet/filters.py      matrix_to_angles(), Smoother, apply_gains()        (Task 2)
facelet/tracker.py      FaceFrame, extract_face_frame(), Tracker, open_camera()  (Tasks 2–3)
facelet/server.py       serve_frames(), serve_static(), main()             (Task 4, 7)
facelet/emotion.py      face_box(), preprocess(), EmotionModel             (Task 7)
web/index.html, web/avatar.js, web/vendor/…, web/models/face.glb          (Task 5)
models/face_landmarker.task, models/emotion_cnn.onnx                       (Tasks 3, 6)
training/train_emotion.ipynb                                               (Task 6)
measure/video_baseline.py                                                  (Task 8)
tests/test_protocol.py, test_filters.py, test_tracker.py, test_server.py, test_emotion.py
requirements.txt, README.md, .gitignore
```

---

### Task 1: Project scaffold + wire protocol

**Files:**
- Create: `requirements.txt`, `.gitignore`, `facelet/__init__.py`, `facelet/protocol.py`
- Test: `tests/test_protocol.py`

**Interfaces:**
- Produces:
  - `BLENDSHAPE_NAMES: list[str]` — 52 names in MediaPipe output order (below).
  - `EMOTIONS: list[str] = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]` (FER-2013 label order); `NO_EMOTION = 255`.
  - `FRAME_SIZE: int = 61`
  - `pack(blendshapes: Sequence[float], yaw: float, pitch: float, roll: float, emotion: int, t_ms: int) -> bytes`
  - `unpack(data: bytes) -> dict` with keys `blendshapes: list[float]` (0–1), `yaw`, `pitch`, `roll` (int degrees), `emotion: int`, `t_ms: int`.

Wire format, `struct` format `"<B52B3bBI"` = 61 bytes: version byte `1`; 52 × uint8 (`round(clamp(v,0,1)*255)`); yaw, pitch, roll as int8 whole degrees clamped to −127..127; emotion uint8; `t_ms` uint32 = `int(time.time()*1000) % 2**32` (for latency measurement).

`BLENDSHAPE_NAMES` (MediaPipe order, copy exactly):
`_neutral, browDownLeft, browDownRight, browInnerUp, browOuterUpLeft, browOuterUpRight, cheekPuff, cheekSquintLeft, cheekSquintRight, eyeBlinkLeft, eyeBlinkRight, eyeLookDownLeft, eyeLookDownRight, eyeLookInLeft, eyeLookInRight, eyeLookOutLeft, eyeLookOutRight, eyeLookUpLeft, eyeLookUpRight, eyeSquintLeft, eyeSquintRight, eyeWideLeft, eyeWideRight, jawForward, jawLeft, jawOpen, jawRight, mouthClose, mouthDimpleLeft, mouthDimpleRight, mouthFrownLeft, mouthFrownRight, mouthFunnel, mouthLeft, mouthLowerDownLeft, mouthLowerDownRight, mouthPressLeft, mouthPressRight, mouthPucker, mouthRight, mouthRollLower, mouthRollUpper, mouthShrugLower, mouthShrugUpper, mouthSmileLeft, mouthSmileRight, mouthStretchLeft, mouthStretchRight, mouthUpperUpLeft, mouthUpperUpRight, noseSneerLeft, noseSneerRight`

- [ ] **Step 1: Create branch, venv, requirements**

```bash
git checkout -b facelet-build
py -3.11 -m venv .venv && .venv/Scripts/activate
```
`requirements.txt`: `mediapipe`, `numpy`, `websockets>=13`, `onnxruntime`, `imageio-ffmpeg`, `pytest`. `.gitignore`: `.venv/`, `__pycache__/`, `logs/`, `*.mp4`.
Run: `pip install -r requirements.txt` → Expected: installs without error; `python -c "import mediapipe, cv2"` prints nothing.

- [ ] **Step 2: Write failing tests** in `tests/test_protocol.py`

```python
def test_names_count():
    assert len(BLENDSHAPE_NAMES) == 52 and BLENDSHAPE_NAMES[25] == "jawOpen"

def test_round_trip():
    bs = [i / 51 for i in range(52)]
    data = pack(bs, yaw=30.4, pitch=-12.6, roll=5, emotion=3, t_ms=123456)
    assert len(data) == FRAME_SIZE == 61
    out = unpack(data)
    assert all(abs(a - b) <= 1 / 255 for a, b in zip(out["blendshapes"], bs))
    assert (out["yaw"], out["pitch"], out["roll"]) == (30, -13, 5)
    assert out["emotion"] == 3 and out["t_ms"] == 123456

def test_pack_clamps_out_of_range():
    data = pack([1.4] + [-0.2] * 51, yaw=200, pitch=-200, roll=0, emotion=NO_EMOTION, t_ms=2**32 + 5)
    out = unpack(data)
    assert out["blendshapes"][0] == 1.0 and out["blendshapes"][1] == 0.0
    assert (out["yaw"], out["pitch"]) == (127, -127)
    assert out["t_ms"] == 5
```

- [ ] **Step 3: Run** `pytest tests/test_protocol.py -v` → Expected: FAIL (ImportError).
- [ ] **Step 4: Implement `facelet/protocol.py`** per the Interfaces block (`struct.pack("<B52B3bBI", ...)`).
- [ ] **Step 5: Run** `pytest tests/test_protocol.py -v` → Expected: 3 passed.
- [ ] **Step 6: Commit** `git add requirements.txt .gitignore facelet tests && git commit -m "Add project scaffold and wire protocol"`

---

### Task 2: Filters and face-frame extraction (pure functions)

**Files:**
- Create: `facelet/filters.py`, `facelet/tracker.py` (only `FaceFrame` + `extract_face_frame` in this task)
- Test: `tests/test_filters.py`, `tests/test_tracker.py`

**Interfaces:**
- Consumes: `BLENDSHAPE_NAMES` (Task 1).
- Produces:
  - `matrix_to_angles(m: np.ndarray) -> tuple[float, float, float]` — 4×4 (or 3×3) rotation → `(yaw, pitch, roll)` in degrees, YXZ order: `yaw = atan2(R[0,2], R[2,2])`, `pitch = asin(-R[1,2])`, `roll = atan2(R[1,0], R[1,1])`. Signs are corrected later in the avatar, not here.
  - `class Smoother(alpha: float = 0.5)`, method `update(values: np.ndarray) -> np.ndarray` — exponential moving average; first call returns input unchanged.
  - `GAINS: dict[str, float] = {"mouthSmileLeft": 1.5, "mouthSmileRight": 1.5, "browInnerUp": 1.5, "browOuterUpLeft": 1.5, "browOuterUpRight": 1.5, "browDownLeft": 1.3, "browDownRight": 1.3}` (starting values; tuned by eye in Task 5).
  - `apply_gains(values: np.ndarray, gains: dict[str, float] = GAINS) -> np.ndarray` — multiplies by name, clamps 0–1.
  - `@dataclass FaceFrame: blendshapes: np.ndarray  # shape (52,)`, `yaw: float`, `pitch: float`, `roll: float`, `landmarks: np.ndarray  # (478, 2) normalised x,y`
  - `extract_face_frame(result) -> FaceFrame | None` — takes a MediaPipe `FaceLandmarkerResult`; returns `None` if `result.face_landmarks` is empty; orders blendshapes by `category_name` into `BLENDSHAPE_NAMES` order.

- [ ] **Step 1: Write failing tests**

`tests/test_filters.py`:
```python
def test_identity_matrix_angles():
    assert np.allclose(matrix_to_angles(np.eye(4)), (0, 0, 0))

def test_yaw_30_degrees():
    a = np.radians(30)
    m = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    yaw, pitch, roll = matrix_to_angles(m)
    assert abs(yaw - 30) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6

def test_smoother_first_then_average():
    s = Smoother(alpha=0.5)
    assert np.allclose(s.update(np.array([1.0])), [1.0])
    assert np.allclose(s.update(np.array([0.0])), [0.5])

def test_apply_gains_clamps():
    v = np.full(52, 0.8)
    out = apply_gains(v, {"jawOpen": 2.0})
    assert out[BLENDSHAPE_NAMES.index("jawOpen")] == 1.0 and out[0] == 0.8
```

`tests/test_tracker.py` (fake result via `types.SimpleNamespace`):
```python
def test_extract_no_face_returns_none():
    assert extract_face_frame(SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])) is None

def test_extract_orders_by_name():
    cats = [SimpleNamespace(category_name=n, score=0.1 if n != "jawOpen" else 0.9) for n in reversed(BLENDSHAPE_NAMES)]
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0)] * 478
    f = extract_face_frame(SimpleNamespace(face_landmarks=[lm], face_blendshapes=[cats], facial_transformation_matrixes=[np.eye(4)]))
    assert f.blendshapes[25] == 0.9 and f.landmarks.shape == (478, 2) and f.yaw == 0
```

- [ ] **Step 2: Run** `pytest tests/test_filters.py tests/test_tracker.py -v` → Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `facelet/filters.py` and `FaceFrame` / `extract_face_frame` in `facelet/tracker.py` per Interfaces.
- [ ] **Step 4: Run** same command → Expected: 6 passed.
- [ ] **Step 5: Commit** `git commit -m "Add head-angle, smoothing, gain filters and face-frame extraction"` (add the four files).

---

### Task 3: Live tracker with webcam preview

**Files:**
- Modify: `facelet/tracker.py`
- Create: `models/face_landmarker.task` (downloaded)
- Test: `tests/test_tracker.py`

**Interfaces:**
- Consumes: `extract_face_frame`, `Smoother`, `apply_gains`, `matrix_to_angles` (Task 2).
- Produces:
  - `open_camera(index: int = 0) -> cv2.VideoCapture` — sets 640×480; raises `RuntimeError("Could not open webcam (index N). Close other apps using the camera or check Windows camera privacy settings.")` if `not cap.isOpened()`.
  - `class Tracker(model_path: str = "models/face_landmarker.task", camera_index: int = 0)`, method `read() -> tuple[np.ndarray, FaceFrame | None]` — returns the **horizontally flipped** BGR frame (`cv2.flip(frame, 1)`, which makes the avatar a mirror; do this before detection) and the smoothed, gained `FaceFrame` or `None`. Uses `FaceLandmarker` in `RunningMode.VIDEO` with `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`, `num_faces=1`, timestamps from `time.monotonic()` in ms (strictly increasing). `close()` releases camera and landmarker.
  - `python -m facelet.tracker` — preview window with landmarks dots, FPS, and `jawOpen` value; `q` quits.

- [ ] **Step 1: Download the model**

```bash
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```
Expected: file ~3.6 MB.

- [ ] **Step 2: Write failing test** (monkeypatch `cv2.VideoCapture` to an object whose `isOpened()` returns `False`):

```python
def test_open_camera_failure_message(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", lambda i, *a: SimpleNamespace(isOpened=lambda: False, set=lambda *a: None))
    with pytest.raises(RuntimeError, match="Could not open webcam \\(index 3\\)"):
        open_camera(3)
```

- [ ] **Step 3: Run** `pytest tests/test_tracker.py -v` → Expected: new test FAILS.
- [ ] **Step 4: Implement** `open_camera`, `Tracker`, and the `__main__` preview. Use `cv2.CAP_DSHOW` on Windows (`cv2.VideoCapture(index, cv2.CAP_DSHOW)`) for fast open. In `__main__`, catch `RuntimeError`, print it, `sys.exit(1)`.
- [ ] **Step 5: Run** `pytest -v` → Expected: all pass.
- [ ] **Step 6: Manual check** `python -m facelet.tracker` → Expected: mirrored preview, green dots on the face, FPS ≥ 20, `jawOpen` goes near 1 when the mouth opens and near 0 when closed; covering the face shows "no face" and does not crash.
- [ ] **Step 7: Commit** `git commit -m "Add live MediaPipe tracker with preview"` (tracker, test, and `models/face_landmarker.task`).

---

### Task 4: Server — WebSocket broadcast, static HTTP, main loop

**Files:**
- Create: `facelet/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `Tracker` (Task 3), `pack` (Task 1).
- Produces:
  - `async def serve_frames(frames: asyncio.Queue[bytes], host: str = "0.0.0.0", port: int = 8765) -> None` — accepts any number of clients; each item taken from `frames` is sent to all connected clients with `websockets.broadcast` (which skips closed connections). Runs forever.
  - `serve_static(directory: str = "web", port: int = 8000) -> None` — starts `http.server.ThreadingHTTPServer` with `SimpleHTTPRequestHandler` rooted at `web/` in a daemon thread. Add `.glb → model/gltf-binary`, `.js → text/javascript`, `.wasm → application/wasm` to the handler's `extensions_map`.
  - `main()` / `python -m facelet.server [--camera N]` — the OpenCV loop runs in the **main thread** (`cv2.imshow` needs it on Windows); the asyncio loop with `serve_frames` runs in a background thread; frames reach it via `loop.call_soon_threadsafe(queue.put_nowait, data)`. If `FaceFrame` is `None`, send nothing. Emotion is `NO_EMOTION` until Task 7. Every second append one row to `logs/session-<YYYYmmdd-HHMMSS>.csv`: `time_s,fps,bytes_sent`. Print the URLs `http://localhost:8000/` and `http://<LAN-IP>:8000/?role=viewer` at start (LAN IP via a UDP socket `connect(("8.8.8.8", 80))` trick, no packets sent).

- [ ] **Step 1: Write failing tests** (use `asyncio.run` inside each test; pick a free port with `socket.bind(("",0))`):

```python
def test_client_receives_frame():
    async def run():
        q = asyncio.Queue(); port = free_port()
        task = asyncio.create_task(serve_frames(q, "127.0.0.1", port)); await asyncio.sleep(0.2)
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await asyncio.sleep(0.1); await q.put(b"x" * 61)
            assert await asyncio.wait_for(ws.recv(), 2) == b"x" * 61
        task.cancel()
    asyncio.run(run())

def test_client_disconnect_does_not_stop_broadcast():
    # client A connects and closes; client B connects; a queued frame still reaches B
    ...
```
(Second test: same setup, open/close client A, then connect B, put frame, assert B receives it.)

- [ ] **Step 2: Run** `pytest tests/test_server.py -v` → Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `facelet/server.py` per Interfaces.
- [ ] **Step 4: Run** `pytest -v` → Expected: all pass.
- [ ] **Step 5: Manual check** `python -m facelet.server`; in another terminal run a throwaway 5-line script that connects to `ws://localhost:8765` and prints `unpack(await ws.recv())["blendshapes"][25]` in a loop → Expected: number changes as the mouth opens; `logs/session-*.csv` gains a row per second with `bytes_sent` ≈ 61 × fps.
- [ ] **Step 6: Commit** `git commit -m "Add frame server with WebSocket broadcast and static hosting"`

---

### Task 5: Browser avatar page

**Files:**
- Create: `web/index.html`, `web/avatar.js`, `web/vendor/` (three.js files), `web/models/face.glb`, `web/models/LICENSE.txt`

**Interfaces:**
- Consumes: wire format and `BLENDSHAPE_NAMES` order (Task 1) — copy the 52-name array into `avatar.js` exactly; WebSocket on port 8765 of `location.hostname`.
- Produces: page at `http://localhost:8000/` (sender view) and `?role=viewer` (call view).

- [ ] **Step 1: Vendor three.js + choose the head model**
  - Download a three.js release (same version for all files) into `web/vendor/`: `three.module.js`, `addons/loaders/GLTFLoader.js`, `addons/loaders/KTX2Loader.js`, `addons/libs/meshopt_decoder.module.js`, `addons/libs/basis/` (transcoder `.js` + `.wasm`), `addons/controls/OrbitControls.js` only if wanted. Use an `<script type="importmap">` mapping `three` and `three/addons/` to `vendor/`.
  - Model: `examples/models/gltf/facecap.glb` from the same three.js release (it is KTX2 + meshopt compressed — that is why those loaders are vendored). Check its credit/licence in the three.js repo and write it to `web/models/LICENSE.txt`. If the licence does not allow use, fall back to MediaPipe's `raccoon_head.glb` sample and record its licence instead.

- [ ] **Step 2: Write `web/avatar.js`** — scene, camera, lights, load GLB, find the mesh(es) with `morphTargetDictionary`; open `WebSocket` with `binaryType = "arraybuffer"`; `unpack(buffer)` with a `DataView` matching `"<B52B3bBI"` (offsets: 0 version, 1–52 blendshapes, 53–55 int8 yaw/pitch/roll, 56 emotion, 57–60 uint32 little-endian t_ms). For each name, if present in `morphTargetDictionary`, set `morphTargetInfluences[idx] = value`; on load, `console.warn` the list of names with no matching morph target (expect at most `_neutral`). Rotate the head node by yaw/pitch/roll in radians (flip signs here if the head turns the wrong way). Show: emotion label (`EMOTIONS[id]`, hidden for 255); in sender view also "Data: X.X KB/s" (bytes received over last 1 s) and "Latency: N ms" (`(Date.now() % 2**32) - t_ms`). In `?role=viewer`, hide the data meter. On socket close, show "Disconnected — retrying" and reconnect every 2 s. Comment every block.
- [ ] **Step 3: Manual check** run `python -m facelet.server`, open `http://localhost:8000/` → Expected: head loads with no console errors except the unmatched-name warning; blink/smile/open mouth/raise brows/turn head are copied in the **same direction** as the mirrored preview; Data ≈ 61 × FPS / 1024 KB/s (≈ 1.8 KB/s at 30 FPS). Tune `GAINS` and `Smoother` alpha in Task 2's file until it looks natural; re-run `pytest`.
- [ ] **Step 4: Commit** `git commit -m "Add three.js avatar page"` (web/ and any GAINS changes).

---

### Task 6: Train the emotion CNN (Google Colab)

**Files:**
- Create: `training/train_emotion.ipynb`, `models/emotion_cnn.onnx`, `training/results/` (confusion_matrix.png, curves.png, classification_report.txt)

**Interfaces:**
- Produces: `models/emotion_cnn.onnx` — input `float32 [1,48,48,1]` with pixel values **/255.0**, output `[1,7]` softmax in `EMOTIONS` order (Task 1).

- [ ] **Step 1: Notebook** — download FER-2013 from Kaggle (`kaggle datasets download msambare/fer2013`, folders `train/` and `test/` of 48×48 grayscale), load with `keras.utils.image_dataset_from_directory(color_mode="grayscale", image_size=(48,48), class_names=[e.lower() for e in EMOTIONS])` so label order matches `EMOTIONS`; rescale /255.
- [ ] **Step 2: Model** — 4 blocks of `Conv(k)-BN-ReLU-Conv(k)-BN-ReLU-MaxPool-Dropout(0.25)` with k = 64,128,256,512 filters (3×3), then `Flatten-Dense(256)-BN-ReLU-Dropout(0.5)-Dense(7, softmax)`. Augment: `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomTranslation(0.1,0.1)`. Adam lr 1e-3, `ReduceLROnPlateau`, `EarlyStopping(patience=8, restore_best_weights=True)`, up to 60 epochs, class weights from training counts (handles "Disgust").
- [ ] **Step 3: Evaluate** on `test/` → Expected: accuracy **60–68%**. Save confusion matrix, accuracy/loss curves, `classification_report` to `training/results/`.
- [ ] **Step 4: Export** with `tf2onnx.convert.from_keras(model, input_signature=[tf.TensorSpec([1,48,48,1], tf.float32)], opset=13)`; in the notebook, check that onnxruntime output matches Keras on 10 test images (`np.allclose(atol=1e-4)`).
- [ ] **Step 5: Commit** notebook, results, and `models/emotion_cnn.onnx`: `git commit -m "Add emotion CNN training notebook and trained model"`

---

### Task 7: Emotion inference + integration

**Files:**
- Create: `facelet/emotion.py`
- Modify: `facelet/server.py`
- Test: `tests/test_emotion.py`

**Interfaces:**
- Consumes: `FaceFrame.landmarks` (Task 2), `models/emotion_cnn.onnx` (Task 6), `NO_EMOTION` (Task 1).
- Produces:
  - `face_box(landmarks: np.ndarray, width: int, height: int, pad: float = 0.1) -> tuple[int, int, int, int]` — `(x0, y0, x1, y1)` pixel box from normalised landmarks, padded by `pad` × box size, clamped to `[0,width]`/`[0,height]`, always `x1 > x0` and `y1 > y0`.
  - `preprocess(frame_bgr: np.ndarray, box: tuple[int,int,int,int]) -> np.ndarray` — crop, grayscale, resize 48×48, `float32 /255`, shape `(1,48,48,1)`.
  - `class EmotionModel(path: str = "models/emotion_cnn.onnx")`, `predict(frame_bgr, landmarks) -> tuple[int, float]` — class id, confidence.
  - `server.main` calls `predict` every 5th frame with a face and reuses the last id in between; `NO_EMOTION` while no face. Preview window shows the label too.

- [ ] **Step 1: Write failing tests**

```python
def test_preprocess_shape_and_range():
    img = np.full((480, 640, 3), 255, np.uint8)
    x = preprocess(img, (100, 100, 300, 300))
    assert x.shape == (1, 48, 48, 1) and x.dtype == np.float32 and x.max() <= 1.0

def test_face_box_clamped_at_edges():
    lm = np.array([[-0.1, -0.1], [0.2, 0.3]])   # face partly off the top-left
    x0, y0, x1, y1 = face_box(lm, 640, 480)
    assert x0 == 0 and y0 == 0 and x1 > x0 and y1 > y0 and x1 <= 640 and y1 <= 480

def test_face_box_fully_outside_still_valid():
    x0, y0, x1, y1 = face_box(np.array([[1.2, 1.2], [1.3, 1.3]]), 640, 480)
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
```

- [ ] **Step 2: Run** `pytest tests/test_emotion.py -v` → Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `facelet/emotion.py` (onnxruntime `InferenceSession`, CPU provider) and wire it into `server.main`.
- [ ] **Step 4: Run** `pytest -v` → Expected: all pass.
- [ ] **Step 5: Manual check** `python -m facelet.server` → Expected: a big smile shows "Happy" on the avatar page and in the preview; FPS still ≥ 20.
- [ ] **Step 6: Commit** `git commit -m "Add emotion CNN inference every 5th frame"`

---

### Task 8: Two-laptop call, video baseline, README

**Files:**
- Create: `measure/video_baseline.py`, `README.md`

**Interfaces:**
- Consumes: `open_camera` (Task 3); server CSV logs (Task 4).
- Produces: `python measure/video_baseline.py --seconds 60 [--camera N]` → writes `logs/baseline.mp4`, prints `H.264 video: X KB/s`; and, if given `--avatar-log logs/session-*.csv`, also prints the avatar mean KB/s and the ratio `video / avatar`.

- [ ] **Step 1: Implement `video_baseline.py`** — capture 640×480 frames at 30 fps for N seconds, pipe raw BGR into `imageio_ffmpeg.get_ffmpeg_exe()` with `-f rawvideo -pix_fmt bgr24 -s 640x480 -r 30 -i - -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p logs/baseline.mp4`; KB/s = file size / 1024 / seconds.
- [ ] **Step 2: Manual check** run the server for 60 s (move face naturally), then run the baseline for 60 s with similar movement and pass `--avatar-log` → Expected: avatar ≈ 1.5–2 KB/s, video in the tens to hundreds of KB/s, ratio ≥ 50×. Record the numbers for the report.
- [ ] **Step 3: Two-laptop check** — on laptop A run the server (allow Python through Windows Firewall when prompted); on laptop B, same Wi-Fi or a phone hotspot, open the printed `http://<LAN-IP>:8000/?role=viewer` → Expected: B shows only the avatar, moving with A's face; B's browser network tab shows no image/video requests after the page load. Fallback: second browser window on A.
- [ ] **Step 4: Write `README.md`** — what Facelet is (one paragraph from spec §1), setup (Python 3.11 venv, `pip install -r requirements.txt`), run (`python -m facelet.server`), viewer URL, firewall/hotspot note, the four DL models table (spec §5), where the results live, the head model's licence credit.
- [ ] **Step 5: Commit** `git commit -m "Add video baseline measurement and README"`

---

## Not in this plan (spec stretch goals, after G1–G4)

- S1 "face replaced" overlay, S2 OBS virtual camera (no code; documented in README if done), user survey (Google Form, done by the student outside the code).
