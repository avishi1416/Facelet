from types import SimpleNamespace

import numpy as np

from facelet.protocol import BLENDSHAPE_NAMES
from facelet.tracker import extract_face_frame


def test_extract_no_face_returns_none():
    empty = SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])
    assert extract_face_frame(empty) is None


def test_extract_orders_by_name():
    cats = [SimpleNamespace(category_name=n, score=0.9 if n == "jawOpen" else 0.1) for n in reversed(BLENDSHAPE_NAMES)]
    lm = [SimpleNamespace(x=0.5, y=0.5, z=0)] * 478
    result = SimpleNamespace(face_landmarks=[lm], face_blendshapes=[cats], facial_transformation_matrixes=[np.eye(4)])
    f = extract_face_frame(result)
    assert np.isclose(f.blendshapes[25], 0.9) and f.landmarks.shape == (478, 2) and f.yaw == 0


def test_open_camera_failure_message(monkeypatch):
    import cv2
    import pytest

    from facelet.tracker import open_camera

    monkeypatch.setattr(cv2, "VideoCapture", lambda i, *a: SimpleNamespace(isOpened=lambda: False, set=lambda *a: None, release=lambda: None))
    with pytest.raises(RuntimeError, match=r"Could not open webcam \(index 3\)"):
        open_camera(3)
