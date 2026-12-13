# Facelet website version — design + plan

Date: 2026-12-13. Approved by the student in chat ("2, make it a website").

## Intent
Anyone can open a link (laptop or phone, no install) and get the live avatar. The camera never leaves their device. This keeps the project's main claim: "Memoji for everyone, private, on any device".

## Decisions
- **Tracking in the browser:** MediaPipe Tasks Vision for the web, v0.10.21, the same version as the Python side. It uses the same `face_landmarker.task` (BlazeFace + Face Mesh + Blendshapes) and outputs 52 blendshapes and the head matrix. All files are vendored, with no CDN, the same as three.js.
- **One page, two sources:**
  - Default (website): the browser runs tracking on `<video>` from `getUserMedia`.
  - `?source=python`: the existing Python server provides the frames over WebSocket. `run.bat` opens this.
  - `?role=viewer`: unchanged, avatar only over WebSocket.
- **Mirror:** Python flips the image before detection. The browser detects on the raw video and then mirrors the result: it swaps the Left/Right blendshape pairs and negates yaw and roll. The video element is shown mirrored with CSS.
- **Shared logic** (`web/tracking.js`, pure functions) is ported 1:1 from `facelet/filters.py` and `facelet/tracker.py`: `matrixToAngles`, `Smoother`, `applyGains`, `blendshapesFromResult`, `mirror`. It is tested with `node --test` against the same values as the Python tests.
- **Emotion CNN in browser:** onnxruntime-web, loaded only if `models/emotion_cnn.onnx` exists. Preprocessing is the same as `facelet/emotion.py`: landmark box, padding 0.1, grayscale, 48×48, /255. It runs every 5th frame.
- **Data meter** in website mode shows what a call would send: 61 bytes × frames per second.
- **Hosting:** GitHub Pages serves the `web/` folder over https, which camera access needs. Publishing is outward-facing, so ask the student before pushing.

## Non-goals
Internet calls between two people (option 3). Mobile-specific layout beyond the panes stacking on narrow screens.

## Plan
1. Vendor tasks-vision (bundle + wasm) and copy `face_landmarker.task` into `web/models/`.
2. `web/tracking.js` + `tests/js/tracking.test.mjs`: test first with `node --test`.
3. `avatar.js`: add website source (camera button, video pane, detect loop, mirror, smoothing, emotion hook). Python and viewer sources stay as they are.
4. Emotion in browser (onnxruntime-web, optional model).
5. Local check that behaves like the website (`python -m http.server` from `web/`, localhost counts as a secure origin), plus a headless check with a fake camera.
6. README "Website" section. Publish to GitHub Pages after the student confirms.
