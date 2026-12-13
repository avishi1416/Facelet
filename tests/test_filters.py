import numpy as np

from facelet.filters import Smoother, apply_gains, matrix_to_angles
from facelet.protocol import BLENDSHAPE_NAMES


def test_identity_matrix_angles():
    assert np.allclose(matrix_to_angles(np.eye(4)), (0, 0, 0))


def test_yaw_30_degrees():
    a = np.radians(30)
    m = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    yaw, pitch, roll = matrix_to_angles(m)
    assert abs(yaw - 30) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6


def test_smoother_first_then_average():
    s = Smoother(alpha=0.5)
    assert np.allclose(s.update(np.array([1.0])), [1.0])
    assert np.allclose(s.update(np.array([0.0])), [0.5])


def test_apply_gains_clamps():
    v = np.full(52, 0.8)
    out = apply_gains(v, {"jawOpen": 2.0})
    assert out[BLENDSHAPE_NAMES.index("jawOpen")] == 1.0 and out[0] == 0.8
