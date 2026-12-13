import numpy as np

from facelet.emotion import face_box, preprocess


def test_preprocess_shape_and_range():
    img = np.full((480, 640, 3), 255, np.uint8)
    x = preprocess(img, (100, 100, 300, 300))
    assert x.shape == (1, 48, 48, 1) and x.dtype == np.float32 and x.max() <= 1.0


def test_face_box_clamped_at_edges():
    lm = np.array([[-0.1, -0.1], [0.2, 0.3]])  # face partly off the top-left
    x0, y0, x1, y1 = face_box(lm, 640, 480)
    assert x0 == 0 and y0 == 0 and x1 > x0 and y1 > y0 and x1 <= 640 and y1 <= 480


def test_face_box_fully_outside_still_valid():
    x0, y0, x1, y1 = face_box(np.array([[1.2, 1.2], [1.3, 1.3]]), 640, 480)
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480


def test_missing_model_gives_none(tmp_path):
    from facelet.emotion import load_emotion_model

    assert load_emotion_model(tmp_path / "nope.onnx") is None
