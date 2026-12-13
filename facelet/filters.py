"""Small numeric helpers: head angles from MediaPipe's matrix, jitter smoothing, expression gains."""
import math

import numpy as np

from facelet.protocol import BLENDSHAPE_NAMES

# MediaPipe's smile and brow scores rarely reach 1, so boost them. Tuned by eye.
GAINS = {
    "mouthSmileLeft": 1.5, "mouthSmileRight": 1.5,
    "browInnerUp": 1.5, "browOuterUpLeft": 1.5, "browOuterUpRight": 1.5,
    "browDownLeft": 1.3, "browDownRight": 1.3,
}


def matrix_to_angles(m):
    """Rotation matrix (3x3 or 4x4) -> (yaw, pitch, roll) in degrees, YXZ order."""
    r = np.asarray(m)[:3, :3]
    yaw = math.atan2(r[0, 2], r[2, 2])
    pitch = math.asin(max(-1.0, min(1.0, -r[1, 2])))
    roll = math.atan2(r[1, 0], r[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


class Smoother:
    """Exponential moving average: stops the avatar twitching from frame-to-frame noise."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.value = None

    def update(self, values):
        values = np.asarray(values, dtype=float)
        self.value = values if self.value is None else self.alpha * values + (1 - self.alpha) * self.value
        return self.value


def apply_gains(values, gains=GAINS):
    out = np.array(values, dtype=float)
    for name, g in gains.items():
        out[BLENDSHAPE_NAMES.index(name)] *= g
    return np.clip(out, 0.0, 1.0)
