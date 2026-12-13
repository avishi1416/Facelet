"""Fair data comparison: the same webcam as normal compressed video (H.264, what video calls use) vs Facelet.

Usage (from the Facelet folder):
    .venv\\Scripts\\python -m measure.video_baseline --seconds 60 --avatar-log logs\\session-XXXX.csv
Move your face naturally during the recording, like you did during the avatar session.
"""
import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 640, 480, 30


def avatar_kbps(log_path, column="bytes_sent"):
    """Mean KB/s Facelet sent, over seconds where a face was present (conservative: no-face seconds send 0).

    column="bytes_sent" is the frame content; "wire_bytes" adds WebSocket + TCP/IP headers per frame.
    """
    with open(log_path, newline="") as f:
        sent = [int(r[column]) for r in csv.DictReader(f) if int(r["bytes_sent"]) > 0]
    if not sent:
        raise ValueError(f"No seconds with a face in {log_path}")
    return sum(sent) / len(sent) / 1024


def record_h264(seconds, camera, out_path):
    """Webcam -> ffmpeg libx264 (640x480, 30 fps, CRF 23). Returns KB/s of the resulting file."""
    import cv2
    import imageio_ffmpeg

    from facelet.tracker import open_camera

    cap = open_camera(camera)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out_path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    frames, start = 0, time.perf_counter()
    try:
        # Send exactly seconds*FPS frames, paced at 30 fps, so the file's duration really is `seconds`.
        while frames < seconds * FPS:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Webcam stopped sending frames.")
            ff.stdin.write(cv2.resize(frame, (W, H)).tobytes())
            frames += 1
            time.sleep(max(0.0, start + frames / FPS - time.perf_counter()))
    finally:
        cap.release()
        ff.stdin.close()
        ff.wait()
    return os.path.getsize(out_path) / 1024 / seconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--avatar-log", help="logs/session-*.csv from a Facelet run")
    args = p.parse_args()

    os.makedirs(ROOT / "logs", exist_ok=True)
    out = ROOT / "logs" / "baseline.mp4"
    print(f"Recording {args.seconds} s of webcam video... move naturally.")
    video = record_h264(args.seconds, args.camera, out)
    print(f"H.264 video ({W}x{H}, {FPS} fps, CRF 23): {video:.1f} KB/s   (file: {out})")
    if args.avatar_log:
        content = avatar_kbps(args.avatar_log)
        print(f"Facelet avatar, frame content:        {content:.2f} KB/s  ({video / content:.0f}x less than video)")
        try:
            wire = avatar_kbps(args.avatar_log, column="wire_bytes")
            print(f"Facelet avatar, with network headers: {wire:.2f} KB/s  ({video / wire:.0f}x less than video)")
        except KeyError:
            print("(This log is from an older run without the wire_bytes column.)")
        print("Report the 'with network headers' figure: it is the fair one.")


if __name__ == "__main__":
    main()
