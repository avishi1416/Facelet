from facelet.protocol import BLENDSHAPE_NAMES, FRAME_SIZE, NO_EMOTION, pack, unpack


def test_names_count():
    assert len(BLENDSHAPE_NAMES) == 52 and BLENDSHAPE_NAMES[25] == "jawOpen"


def test_round_trip():
    bs = [i / 51 for i in range(52)]
    data = pack(bs, yaw=30.4, pitch=-12.6, roll=5, emotion=3, t_ms=123456)
    assert len(data) == FRAME_SIZE == 61
    out = unpack(data)
    assert all(abs(a - b) <= 1 / 255 for a, b in zip(out["blendshapes"], bs))
    assert (out["yaw"], out["pitch"], out["roll"]) == (30, -13, 5)
    assert out["emotion"] == 3 and out["t_ms"] == 123456


def test_pack_clamps_out_of_range():
    data = pack([1.4] + [-0.2] * 51, yaw=200, pitch=-200, roll=0, emotion=NO_EMOTION, t_ms=2**32 + 5)
    out = unpack(data)
    assert out["blendshapes"][0] == 1.0 and out["blendshapes"][1] == 0.0
    assert (out["yaw"], out["pitch"]) == (127, -127)
    assert out["t_ms"] == 5
