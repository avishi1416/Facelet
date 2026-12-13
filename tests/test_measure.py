from measure.video_baseline import avatar_kbps


def test_avatar_kbps_ignores_seconds_without_a_face(tmp_path):
    log = tmp_path / "session.csv"
    log.write_text("time_s,fps,bytes_sent\n1.0,30,1830\n2.0,30,0\n3.0,30,1830\n")
    assert abs(avatar_kbps(log) - 1830 / 1024) < 1e-9  # the no-face second would make the avatar look even cheaper


def test_avatar_kbps_can_use_estimated_wire_bytes(tmp_path):
    log = tmp_path / "session.csv"
    log.write_text("time_s,fps,bytes_sent,wire_bytes\n1.0,30,1830,3090\n")
    assert abs(avatar_kbps(log, column="wire_bytes") - 3090 / 1024) < 1e-9


def test_wire_overhead_per_message():
    from facelet.server import WIRE_OVERHEAD

    assert WIRE_OVERHEAD == 42  # 2 B WebSocket frame header + 20 B IPv4 + 20 B TCP
