import asyncio
import socket

import websockets

from facelet.server import serve_frames


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _start(q, port):
    task = asyncio.create_task(serve_frames(q, "127.0.0.1", port))
    await asyncio.sleep(0.3)
    return task


def test_client_receives_frame():
    async def run():
        q, port = asyncio.Queue(), free_port()
        task = await _start(q, port)
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await asyncio.sleep(0.1)
            await q.put(b"x" * 61)
            assert await asyncio.wait_for(ws.recv(), 2) == b"x" * 61
        task.cancel()

    asyncio.run(run())


def test_client_disconnect_does_not_stop_broadcast():
    async def run():
        q, port = asyncio.Queue(), free_port()
        task = await _start(q, port)
        async with websockets.connect(f"ws://127.0.0.1:{port}"):
            await asyncio.sleep(0.1)
        await q.put(b"a" * 61)  # sent while A is gone
        async with websockets.connect(f"ws://127.0.0.1:{port}") as b:
            await asyncio.sleep(0.1)
            await q.put(b"b" * 61)
            assert await asyncio.wait_for(b.recv(), 2) == b"b" * 61
        task.cancel()

    asyncio.run(run())


def test_static_server_works_from_any_folder(tmp_path, monkeypatch):
    import urllib.request

    from facelet.server import serve_static

    monkeypatch.chdir(tmp_path)  # user started Python from some other folder
    port = free_port()
    httpd = serve_static(port=port)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/models/face.glb") as r:
            assert r.status == 200
    finally:
        httpd.shutdown()


def test_camera_only_for_this_laptop():
    from facelet.server import is_loopback

    assert is_loopback("127.0.0.1") and is_loopback("::1")
    assert not is_loopback("192.168.1.5")  # another laptop on the Wi-Fi must never get the camera


def test_camera_stream_sends_jpeg_to_local_client():
    import urllib.request

    import numpy as np

    from facelet.server import CameraFeed, serve_static

    feed = CameraFeed()
    feed.set(np.full((480, 640, 3), 128, np.uint8))
    port = free_port()
    httpd = serve_static(port=port, camera=feed)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/camera.mjpg", timeout=3) as r:
            assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            chunk = r.read(400)
        assert b"image/jpeg" in chunk and b"\xff\xd8" in chunk  # JPEG start marker
    finally:
        httpd.shutdown()
