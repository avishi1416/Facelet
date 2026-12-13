"""Wire format: one face frame = 61 bytes. No image data ever goes in here (privacy guarantee).

Layout ("<B52B3bBI"): version, 52 blendshapes as 0-255, yaw/pitch/roll as whole degrees,
emotion id, sender time in ms (mod 2**32, used to measure latency).
"""
import struct

BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft",
    "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
    "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]  # FER-2013 label order
NO_EMOTION = 255
VERSION = 1
_FORMAT = "<B52B3bBI"
FRAME_SIZE = struct.calcsize(_FORMAT)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pack(blendshapes, yaw, pitch, roll, emotion, t_ms):
    scores = [round(_clamp(float(v), 0.0, 1.0) * 255) for v in blendshapes]
    angles = [_clamp(round(a), -127, 127) for a in (yaw, pitch, roll)]
    return struct.pack(_FORMAT, VERSION, *scores, *angles, emotion, t_ms % 2**32)


def unpack(data):
    v = struct.unpack(_FORMAT, data)
    return {
        "blendshapes": [s / 255 for s in v[1:53]],
        "yaw": v[53], "pitch": v[54], "roll": v[55],
        "emotion": v[56], "t_ms": v[57],
    }
