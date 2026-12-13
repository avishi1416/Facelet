from measure.video_baseline import avatar_kbps


def test_avatar_kbps_ignores_seconds_without_a_face(tmp_path):
    log = tmp_path / "session.csv"
    log.write_text("time_s,fps,bytes_sent\n1.0,30,1830\n2.0,30,0\n3.0,30,1830\n")
    assert abs(avatar_kbps(log) - 1830 / 1024) < 1e-9  # the no-face second would make the avatar look even cheaper
