#!/usr/bin/env python3
"""Make a playable preview video (camera/preview.mp4) of one converted session.

    python3 tools/dataset/make_preview.py ~/project/data_processed/<session>

camera.mjpeg is a bare run of JPEG pictures without a video container, which many players (VLC included)
refuse to open. The preview is re-encoded, so it is for watching only: analysis should keep using
camera.mjpeg + frames.csv. Each frame is shown once at 30 fps; where the camera dropped frames the preview
is slightly shorter than real time (frames.csv has the true times).
"""
import csv
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np


def main():
    session = os.path.abspath(sys.argv[1])
    source = os.path.join(session, 'camera', 'camera.mjpeg')
    target = os.path.join(session, 'camera', 'preview.mp4')
    if shutil.which('ffmpeg'):
        # H.264 in mp4: plays in VLC, Windows, browsers
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-f', 'mjpeg', '-i', source,
                        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', target], check=True)
        how = 'ffmpeg H.264'
    else:
        rows = list(csv.DictReader(open(os.path.join(session, 'camera', 'frames.csv'))))
        writer = None
        with open(source, 'rb') as handle:
            for row in rows:
                handle.seek(int(row['offset']))
                image = cv2.imdecode(np.frombuffer(handle.read(int(row['size'])), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                if writer is None:
                    writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (image.shape[1], image.shape[0]))
                writer.write(image)
        writer.release()
        how = 'OpenCV mp4v'
    capture = cv2.VideoCapture(target)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = capture.read()
    capture.release()
    print(f'{target}: {os.path.getsize(target) / 1e6:.0f} MB, {frames} frames, {how}, readable={ok}')


if __name__ == '__main__':
    main()
