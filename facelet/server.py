"""Facelet sender: webcam -> tracker -> 61-byte frames -> every connected avatar page.

Run `python -m facelet.server`. Serves the avatar page on http://<this-laptop>:8000/
and the frames on ws://<this-laptop>:8765. Press q in the preview window to quit.
"""
import argparse
import asyncio
import csv
import functools
import http.server
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import cv2
from websockets.asyncio.server import broadcast, serve

from facelet.emotion import load_emotion_model
from facelet.protocol import EMOTIONS, NO_EMOTION, pack
from facelet.tracker import Tracker, draw_preview

ROOT = Path(__file__).resolve().parent.parent  # project folder, so it works from any terminal folder
HTTP_PORT = 8000
WS_PORT = 8765
# Bytes each frame really costs on the network besides its 61-byte content:
# 2 B WebSocket frame header + 20 B IPv4 + 20 B TCP (Wi-Fi/Ethernet framing not counted).
WIRE_OVERHEAD = 42


async def serve_frames(frames, host="0.0.0.0", port=WS_PORT):
    """Send every frame put on the queue to all connected viewers. Runs forever."""

    async def handler(ws):
        await ws.wait_closed()  # viewers only listen

    async with serve(handler, host, port) as server:
        while True:
            data = await frames.get()
            broadcast(server.connections, data)  # skips viewers that have disconnected


def serve_static(directory=ROOT / "web", port=HTTP_PORT):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    handler.func.extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".glb": "model/gltf-binary", ".js": "text/javascript", ".wasm": "application/wasm",
    }
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def lan_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))  # UDP connect sends no packets; it just picks the outgoing interface
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def start_ws_thread():
    """Asyncio loop in a background thread; the main thread keeps OpenCV (needed on Windows)."""
    loop = asyncio.new_event_loop()
    queue = asyncio.Queue()

    def run():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(serve_frames(queue))

    threading.Thread(target=run, daemon=True).start()
    return loop, queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    try:
        tracker = Tracker(camera_index=args.camera)
    except RuntimeError as e:
        print(e)
        sys.exit(1)
    emotion_model = load_emotion_model()

    serve_static()
    loop, queue = start_ws_thread()
    print(f"Avatar page:  http://localhost:{HTTP_PORT}/")
    print(f"Viewer (call): http://{lan_ip()}:{HTTP_PORT}/?role=viewer")
    webbrowser.open(f"http://localhost:{HTTP_PORT}/")

    os.makedirs(ROOT / "logs", exist_ok=True)
    log_path = ROOT / time.strftime("logs/session-%Y%m%d-%H%M%S.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["time_s", "fps", "bytes_sent", "wire_bytes"])

    start = sec_start = time.perf_counter()
    frames_this_sec = bytes_this_sec = wire_this_sec = 0
    fps = 0.0
    face_count, emotion = 0, NO_EMOTION
    try:
        while True:
            frame, face = tracker.read()
            frames_this_sec += 1
            if face is None:
                emotion = NO_EMOTION
            else:
                if emotion_model and face_count % 5 == 0:  # emotions change slowly; every 5th frame keeps FPS up
                    emotion, _ = emotion_model.predict(frame, face.landmarks)
                face_count += 1
                data = pack(face.blendshapes, face.yaw, face.pitch, face.roll, emotion, face.captured_ms)
                loop.call_soon_threadsafe(queue.put_nowait, data)
                bytes_this_sec += len(data)
                wire_this_sec += len(data) + WIRE_OVERHEAD
            now = time.perf_counter()
            if now - sec_start >= 1.0:
                fps = frames_this_sec / (now - sec_start)
                log.writerow([round(now - start, 1), round(fps, 1), bytes_this_sec, wire_this_sec])
                log_file.flush()
                sec_start, frames_this_sec, bytes_this_sec, wire_this_sec = now, 0, 0, 0
            draw_preview(frame, face, fps, "" if emotion == NO_EMOTION else EMOTIONS[emotion])
            cv2.imshow("Facelet - camera (stays on this laptop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except RuntimeError as e:  # camera unplugged or taken by another app mid-session
        print(e)
        sys.exit(1)
    finally:
        tracker.close()
        cv2.destroyAllWindows()
        log_file.close()
        print(f"Log saved: {log_path}")


if __name__ == "__main__":
    main()
