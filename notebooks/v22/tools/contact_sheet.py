#!/usr/bin/env python3
"""Make a contact sheet of video frames: python tools/contact_sheet.py run.mp4 out.png [--last 3.0] [--n 6]
Frames are spread evenly over the last --last seconds (default: whole video)."""
import argparse

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--last", type=float, default=None, help="seconds before the end")
    ap.add_argument("--start", type=float, default=None, help="start time (s)")
    ap.add_argument("--end", type=float, default=None, help="end time (s)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit("no frames")
    fps = 20.0
    lo, hi = 0, len(frames) - 1
    if a.last is not None:
        lo = max(0, int(len(frames) - a.last * fps))
    if a.start is not None:
        lo = max(0, int(a.start * fps))
    if a.end is not None:
        hi = min(hi, int(a.end * fps))
    idx = np.linspace(lo, hi, a.n).astype(int)
    pics = [cv2.resize(frames[i], None, fx=a.scale, fy=a.scale) for i in idx]
    cols = 2
    while len(pics) % cols:
        pics.append(np.zeros_like(pics[0]))
    rows = [np.hstack(pics[i:i + cols]) for i in range(0, len(pics), cols)]
    cv2.imwrite(a.out, np.vstack(rows))


if __name__ == "__main__":
    main()
