"""Webcam -> MediaPipe Face Landmarker -> FaceFrame (52 expression scores + head angles)."""
from dataclasses import dataclass

import numpy as np

from facelet.filters import matrix_to_angles
from facelet.protocol import BLENDSHAPE_NAMES


@dataclass
class FaceFrame:
    blendshapes: np.ndarray  # shape (52,), BLENDSHAPE_NAMES order, 0-1
    yaw: float
    pitch: float
    roll: float
    landmarks: np.ndarray  # shape (478, 2), normalised x, y


def extract_face_frame(result):
    """MediaPipe FaceLandmarkerResult -> FaceFrame, or None when no face was found."""
    if not result.face_landmarks:
        return None
    scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
    blendshapes = np.array([scores.get(n, 0.0) for n in BLENDSHAPE_NAMES])
    yaw, pitch, roll = matrix_to_angles(result.facial_transformation_matrixes[0])
    landmarks = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
    return FaceFrame(blendshapes, yaw, pitch, roll, landmarks)
