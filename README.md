# Facelet — a live avatar for everyone

Facelet turns your webcam into a live 3D avatar that copies your face: blinks, smiles, mouth, eyebrows and head turns. It works like Apple Memoji, but runs on any ordinary laptop with no iPhone, no GPU and no VR headset.

Your camera video **never leaves your laptop**. Only 52 small expression numbers are sent (61 bytes per frame, about **1–2 KB/s**), far less than a normal video call. That makes it useful for online classes and meetings on weak internet, and for people who don't want to show their face or room.

## Website version (no install)

Open the Facelet website link, allow the camera, and the avatar copies you. It works on laptops and phones. Face tracking runs **inside your browser**: the same MediaPipe models as the Python version, ported in `web/tracking.js`. Your camera picture is never uploaded anywhere. The website is just files, served by GitHub Pages from the `web/` folder (see `.github/workflows/pages.yml`).

- **Preview locally:** double-click `preview_website.bat`, which opens `http://localhost:8000/`. Close `run.bat` first, because both use port 8000.
- **Emotion label on the website:** once you add `models/emotion_cnn.onnx` to `web/models/`, it runs in the browser with onnxruntime-web.
- The data meter shows what a call *would* send (61 bytes per frame); nothing is actually sent.
- JavaScript tests: `node --test tests/js/tracking.test.mjs`. They use the same cases as the Python tests. The head-angle maths was also checked against the Python version on the same photo.

## Setup (once)

Windows, Python 3.11:

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

MediaPipe is pinned to 0.10.21 because Windows Smart App Control blocks the newer version's library.

## Run

**Double-click `run.bat`** (or run `.venv\Scripts\python -m facelet.server`).

- The browser opens `http://localhost:8000/?source=python`: **your camera on the left, the avatar on the right**, with the emotion label, data use and latency. The camera picture is served only to this laptop (other devices get "403"); a viewer never receives it.
- Pick the avatar (**Girl**, **Boy**, or the **Realistic head**, which has all 52 expressions) and a **skin tone** at the top right. Your choice is remembered.
- To stop: press **Ctrl+C** in the black window, or close it.
- **Avatar call:** on a second laptop on the same Wi-Fi (or a phone hotspot), open the "Viewer (call)" address printed in the terminal, e.g. `http://192.168.x.x:8000/?role=viewer`. It shows only the avatar. When Windows asks, allow Python through the firewall. College Wi-Fi often blocks laptop-to-laptop connections, so use a hotspot if it doesn't connect.

## Deep-learning models

| # | Model | Network | Role | Trained by |
|---|---|---|---|---|
| 1 | BlazeFace | Lightweight CNN (SSD-style detector) | Finds the face | Google (MediaPipe) |
| 2 | Face Mesh | MobileNet-style CNN | 478 3D face points | Google (MediaPipe) |
| 3 | Blendshapes model | MLP-Mixer | 52 expression scores | Google (MediaPipe) |
| 4 | **Emotion CNN** | 4-block CNN | 7 emotions (FER-2013) | **This project** — `training/train_emotion.ipynb` |

**Train the emotion CNN:** open `training/train_emotion.ipynb` in Google Colab with a T4 GPU and select **Run all**. Then unzip the downloaded `facelet_emotion.zip`: `emotion_cnn.onnx` goes in `models/` and the `results/` files go in `training/results/`. Until then, Facelet runs without the emotion label.

## Measurements (for the report)

- **Avatar data, FPS:** every run writes `logs/session-*.csv` (one row per second: time, FPS, bytes sent).
- **Compare with video:** run Facelet for about 60 s, then
  `.venv\Scripts\python -m measure.video_baseline --seconds 60 --avatar-log logs\session-XXXX.csv`
  This records the same webcam as H.264 video (640×480, 30 fps, CRF 23, as video calls use) and prints how many times less data Facelet uses. Move naturally in both recordings.
- **Latency:** shown on the avatar page (sender and page on the same laptop).

## Tests

`.venv\Scripts\python -m pytest`

## Project layout

```
facelet/    protocol.py (61-byte frame), filters.py, tracker.py (MediaPipe), emotion.py, server.py
web/        index.html, avatar.js (three.js), vendor/ (three.js r170), models/face.glb
models/     face_landmarker.task, emotion_cnn.onnx (after training)
training/   train_emotion.ipynb, results/
measure/    video_baseline.py
docs/       design and plan
```

## Credits

Girl and boy avatars (restyled in code in `web/avatar.js`: hair, eye and top colours changed, uniform bow/tie hidden): VRoid Studio sample models "Sendagaya Shino" and "Sakurada Fumiriya" by VRoid Project (pixiv). Their embedded licence allows everyone to use, modify and redistribute them, with no credit required. They are shown with three-vrm (pixiv, MIT). VRoid faces have about 12 expressions, so Facelet combines MediaPipe's 52 scores into them: blink, mouth open, "o"/"u"/"e" shapes, smile, sad and angry.
3D head model: "facecap.glb" from the three.js examples. The model is by Face Cap (https://www.bannaflak.com/face-cap); see `web/models/LICENSE.txt`. three.js is MIT licensed. MediaPipe is by Google (Apache 2.0).
