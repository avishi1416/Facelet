# Facelet

Real-time 3D face avatar driven by an ordinary webcam. Facelet copies the user's expressions and head movement and recognises their emotion with a custom-trained CNN. It runs entirely in the browser, keeps video on the device, and encodes each frame of facial motion and emotion in 61 bytes.

**Live demo:** [avishi1416.github.io/Facelet](https://avishi1416.github.io/Facelet/)

<!-- Add a short demo recording here: <p align="center"><img src="docs/demo.gif" width="720"></p> -->

## Motivation

In online classes and meetings on poor connections, participants usually turn their cameras off. Video costs too much bandwidth, and many people would rather not show their face or surroundings. Facelet keeps non-verbal feedback visible through an avatar, without sending video. That feedback includes expressions, head movement and the detected emotion (for example happy, surprised or sad).

## How it differs

Recent avatar research (for example LAM, 2025; FastGHA, 2026) targets photoreal neural and Gaussian heads that need a GPU, a 3D scan or a VR headset. Apple Memoji requires an iPhone with a depth camera. Facelet takes the opposite trade-off: a stylised avatar that any device can run.

|                                   | Photoreal research avatars | Apple Memoji | Facelet          |
|-----------------------------------|----------------------------|--------------|------------------|
| Hardware                          | GPU, scan or headset       | iPhone       | Any webcam       |
| Installation                      | Required                   | Built-in     | None (browser)   |
| Video leaves the device           | Varies                     | No           | No               |
| Data per frame                    | High                       | n/a          | 61 bytes         |
| Emotion label shared with viewers | No                         | No           | Yes, custom CNN  |

## Architecture

```mermaid
flowchart LR
    A[Webcam] --> B[BlazeFace]
    B --> C[Face Mesh]
    C --> D[Blendshape model]
    C --> E[Head pose]
    C --> F[Emotion CNN]
    D --> G[Smoothing and gains]
    E --> G
    G --> H[61-byte frame]
    F --> H
    H --> I[three.js avatar]
```

1. MediaPipe Face Landmarker detects the face and produces 52 expression coefficients (0 to 1) and a 4×4 head transform.
2. The transform is converted to yaw, pitch and roll. An exponential moving average removes jitter, and small gains boost expressions that cameras tend to under-read.
3. The result is packed into a fixed 61-byte frame.
4. three.js renders the avatar. The realistic head uses the 52 coefficients directly as morph targets. The VRoid avatars have about 12 face shapes, so Facelet maps the coefficients onto those.

## Models

| Model            | Architecture                 | Output                       | Source                  |
|------------------|------------------------------|------------------------------|-------------------------|
| BlazeFace        | Single-shot CNN detector     | Face bounding box            | Google MediaPipe        |
| Face Mesh        | MobileNet-style CNN          | 478 3D landmarks             | Google MediaPipe        |
| Blendshape model | MLP-Mixer                    | 52 ARKit-style coefficients  | Google MediaPipe        |
| Emotion CNN      | 4-block convolutional network | 7 emotion classes           | Trained in this project |

## Emotion recognition

Alongside the avatar, Facelet classifies the user's facial emotion into seven classes: angry, disgust, fear, happy, sad, surprise and neutral. The predicted label is shown above the avatar and sent as one byte of every frame, so a remote viewer sees it too.

This is the project's own deep-learning model, trained from scratch rather than taken from MediaPipe.

| Stage          | Details |
|----------------|---------|
| Dataset        | FER-2013: 48×48 grayscale faces in 7 classes. 10% of the training set is held out for validation; the test set is used once, for the final report. |
| Network        | Four convolutional blocks (64, 128, 256, 512 filters). Each block is two 3×3 convolutions with batch normalisation and ReLU, then max pooling and dropout. These feed a 256-unit dense layer and a 7-way softmax. |
| Training       | Adam optimiser; class weights to offset FER-2013's class imbalance; flip, rotation and translation augmentation; learning-rate reduction and early stopping. |
| Deployment     | Exported to ONNX. Runs locally through ONNX Runtime in Python and through onnxruntime-web (WebAssembly) in the browser, so the face image never leaves the device. |
| Inference      | The face is cropped using the tracker's landmarks, converted to 48×48 grayscale and scaled to 0–1, the same preprocessing used in training. It runs on every fifth frame, because emotions change more slowly than blinks. |
| Evaluation     | Test accuracy, per-class precision and recall, a confusion matrix and training curves, saved to `training/results/`. |

Training runs in Google Colab: [`training/train_emotion.ipynb`](training/train_emotion.ipynb).

### Emotion model results (FER-2013 test set, 7,178 images)

**Test accuracy: 64.9%** (macro F1 0.623). Human accuracy on FER-2013 is reported at around 65%.

| Emotion  | Precision | Recall | F1    |
|----------|-----------|--------|-------|
| Angry    | 0.576     | 0.603  | 0.589 |
| Disgust  | 0.482     | 0.712  | 0.575 |
| Fear     | 0.532     | 0.385  | 0.446 |
| Happy    | 0.905     | 0.818  | 0.859 |
| Sad      | 0.551     | 0.512  | 0.531 |
| Surprise | 0.712     | 0.805  | 0.756 |
| Neutral  | 0.542     | 0.689  | 0.607 |

<p align="center">
  <img src="training/results/confusion_matrix.png" width="440" alt="Confusion matrix">
  <img src="training/results/curves.png" width="520" alt="Training and validation curves">
</p>

## Frame format

Defined in [`facelet/protocol.py`](facelet/protocol.py) as `struct "<B52B3bBI"`:

| Field                 | Type         | Bytes |
|-----------------------|--------------|-------|
| Version               | uint8        | 1     |
| Expression coefficients | 52 × uint8 | 52    |
| Yaw, pitch, roll      | 3 × int8 (degrees) | 3 |
| Emotion class         | uint8        | 1     |
| Capture time (ms)     | uint32       | 4     |
| **Total**             |              | **61** |

## Results

| Metric                       | Value                                                     |
|------------------------------|-----------------------------------------------------------|
| Payload                      | 61 bytes per frame; about 1.8 KB/s at 30 FPS              |
| H.264 baseline, same camera  | 42.5 KB/s (640×480, 30 FPS, CRF 23; short static clip)    |
| Camera-to-screen latency     | About 78 ms                                               |
| Frame rate                   | 12–17 FPS on a laptop on battery                          |
| Emotion CNN test accuracy    | 64.9% on FER-2013 (7 classes)                             |

The baseline is compressed H.264, as real calls use, not raw video. Movement increases the video bitrate, while the avatar payload stays fixed.

## Getting started

**Browser:** open the [live demo](https://avishi1416.github.io/Facelet/) and allow camera access. Choose an avatar with `?avatar=girl`, `?avatar=boy` or `?avatar=head`.

**Python version** (Windows, Python 3.11). This adds avatar calls between laptops and data logging.

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
run.bat
```

- **Viewer on another device:** on the same network, open the viewer URL printed in the terminal (`http://<ip>:8000/?role=viewer`). It shows only the avatar.
- **Bandwidth comparison:** run Facelet for about 60 seconds, then:

  ```
  .venv\Scripts\python -m measure.video_baseline --seconds 60 --avatar-log logs\session-XXXX.csv
  ```

- **Emotion model:** the trained model is included in the repository. To retrain it, run the notebook in Google Colab and replace `emotion_cnn.onnx` in both `models/` and `web/models/`.
- **Tests:**

  ```
  .venv\Scripts\python -m pytest
  node --test tests/js/tracking.test.mjs
  ```

MediaPipe is pinned to 0.10.21 because Windows Smart App Control blocks the native library in later releases.

## Project structure

```
facelet/    protocol, filters, tracker, emotion model, HTTP and WebSocket server
web/        browser app: rendering (avatar.js), in-browser tracking (tracking.js), models, vendored libraries
training/   emotion CNN training notebook
measure/    H.264 bandwidth baseline
tests/      Python and JavaScript tests
```

## Tech stack

Python, MediaPipe, OpenCV, NumPy, websockets, TensorFlow/Keras, ONNX Runtime, three.js, three-vrm, GitHub Actions and Pages.

## Credits

- **Avatars:** the VRoid sample models "Sendagaya Shino" and "Sakurada Fumiriya" by VRoid Project (pixiv), restyled in code. Their licence permits use, modification and redistribution.
- **Realistic head:** "facecap.glb" by [Face Cap](https://www.bannaflak.com/face-cap), from the three.js examples.
- **Libraries:** [three.js](https://threejs.org) and [three-vrm](https://github.com/pixiv/three-vrm) (MIT), [MediaPipe](https://ai.google.dev/edge/mediapipe) (Apache 2.0), [ONNX Runtime](https://onnxruntime.ai) (MIT).
- **Dataset:** FER-2013.

Built by Avishi Mehrotra.
