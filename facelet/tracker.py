"""Webcam -> MediaPipe Face Landmarker -> FaceFrame (52 expression scores + head angles).

Run `python -m facelet.tracker` for a preview window (press q to quit).
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from facelet.filters import Smoother, apply_gains, matrix_to_angles
from facelet.protocol import BLENDSHAPE_NAMES


@dataclass
class FaceFrame:
    blendshapes: np.ndarray  # shape (52,), BLENDSHAPE_NAMES order, 0-1
    yaw: float
    pitch: float
    roll: float
    landmarks: np.ndarray  # shape (478, 2), normalised x, y
    captured_ms: int = 0  # wall-clock ms when the camera frame was grabbed (for end-to-end latency)


def extract_face_frame(result):
    """MediaPipe FaceLandmarkerResult -> FaceFrame, or None when no face was found."""
    if not result.face_landmarks:
        return None
    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
    blendshapes = np.array([scores.get(n, 0.0) for n in BLENDSHAPE_NAMES])
    yaw, pitch, roll = matrix_to_angles(result.facial_transformation_matrixes[0])
    landmarks = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
    return FaceFrame(blendshapes, yaw, pitch, roll, landmarks)


def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow opens fast on Windows
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # A busy camera can "open" yet send nothing; a privacy-blocked one sends black frames.
        # Cameras also send a few black frames while warming up, so try several.
        for _ in range(30):
            ok, frame = cap.read()
            if ok and frame is not None and frame.max() > 0:
                return cap
    cap.release()
    raise RuntimeError(
        f"Could not open webcam (index {index}). Close other apps using the camera "
        "or check Windows camera privacy settings."
    )


class Tracker:
    def __init__(self, model_path=Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task", camera_index=0):
        self.cap = open_camera(camera_index)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.blend_smoother = Smoother()
        self.angle_smoother = Smoother()
        self.last_ts = -1

    def read(self):
        """Returns (mirrored BGR frame, FaceFrame or None)."""
        ok, frame = self.cap.read()
        captured_ms = int(time.time() * 1000)
        if not ok:
            raise RuntimeError("Webcam stopped sending frames.")
        frame = cv2.flip(frame, 1)  # mirror before detection, so the avatar behaves like a mirror
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self.last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face = extract_face_frame(self.landmarker.detect_for_video(image, ts))
        if face is not None:
            face.captured_ms = captured_ms
            face.blendshapes = apply_gains(self.blend_smoother.update(face.blendshapes))
            face.yaw, face.pitch, face.roll = self.angle_smoother.update([face.yaw, face.pitch, face.roll])
        return frame, face

    def close(self):
        self.cap.release()
        self.landmarker.close()


def draw_preview(frame, face, fps, extra=""):
    h, w = frame.shape[:2]
    if face is None:
        cv2.putText(frame, "no face", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        for x, y in face.landmarks[::4]:
            cv2.circle(frame, (int(x * w), int(y * h)), 1, (0, 255, 0), -1)
        jaw = face.blendshapes[BLENDSHAPE_NAMES.index("jawOpen")]
        cv2.putText(frame, f"jawOpen {jaw:.2f} {extra}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS {fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)


def main():
    try:
        tracker = Tracker()
    except RuntimeError as e:
        print(e)
        sys.exit(1)
    last, fps = time.perf_counter(), 0.0
    try:
        while True:
            frame, face = tracker.read()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_preview(frame, face, fps)
            cv2.imshow("Facelet - tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except RuntimeError as e:  # camera unplugged or taken by another app mid-session
        print(e)
        sys.exit(1)
    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
