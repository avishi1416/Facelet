"""Emotion label from the student-trained CNN (models/emotion_cnn.onnx, trained in training/train_emotion.ipynb)."""
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "emotion_cnn.onnx"


def face_box(landmarks, width, height, pad=0.1):
    """Pixel box (x0, y0, x1, y1) around normalised landmarks, padded and clamped inside the image."""
    xs, ys = landmarks[:, 0] * width, landmarks[:, 1] * height
    px, py = (xs.max() - xs.min()) * pad, (ys.max() - ys.min()) * pad
    x0 = int(np.clip(xs.min() - px, 0, width - 1))
    y0 = int(np.clip(ys.min() - py, 0, height - 1))
    x1 = int(np.clip(xs.max() + px, x0 + 1, width))
    y1 = int(np.clip(ys.max() + py, y0 + 1, height))
    return x0, y0, x1, y1


def preprocess(frame_bgr, box):
    """Crop -> grayscale -> 48x48 -> /255, exactly like the training data."""
    x0, y0, x1, y1 = box
    gray = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    face = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) / 255.0).reshape(1, 48, 48, 1)


class EmotionModel:
    def __init__(self, path=DEFAULT_MODEL):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame_bgr, landmarks):
        """Returns (class id in EMOTIONS order, confidence)."""
        h, w = frame_bgr.shape[:2]
        probs = self.session.run(None, {self.input_name: preprocess(frame_bgr, face_box(landmarks, w, h))})[0][0]
        i = int(probs.argmax())
        return i, float(probs[i])


def load_emotion_model(path=DEFAULT_MODEL):
    """EmotionModel, or None if it hasn't been trained yet (the avatar still works without it)."""
    if not Path(path).exists():
        print(f"No emotion model at {path} - running without emotion labels. Train it with training/train_emotion.ipynb.")
        return None
    return EmotionModel(path)
