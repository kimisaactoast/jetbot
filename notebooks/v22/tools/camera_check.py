#!/usr/bin/env python3
"""Check the simulated camera against a real frame from YOUR robot.

1. On the real course, put the robot on a straight tile, centred on the line and pointing along it,
   with a cross junction (or any tile with a clear crossbar) on the next tile ahead.
2. Measure the distance from the WHEEL AXLE to the seam between the two tiles (mm).
3. Save one camera frame in the notebook, e.g.  cv2.imwrite("real.png", latest["sample"][0])
4. python tools/camera_check.py real.png --seam-mm 150

It renders the same situation in the simulator and writes camera_check.png: real | simulated | overlay.
If the tape, crossbar and seams don't line up, adjust CameraModel in sim/camera.py
(pitch_deg moves everything up/down, fx/fy change the scale, height_mm changes how fast things shrink
with distance) and run it again.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.camera import CameraModel, CameraRenderer, Look   # noqa: E402
from sim.course import CourseSpec, build_course, cell_center  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame")
    ap.add_argument("--seam-mm", type=float, required=True, help="wheel axle to the next tile seam, mm")
    ap.add_argument("--offset-mm", type=float, default=0.0, help="robot left of the line centre (+), mm")
    ap.add_argument("--out", default="camera_check.png")
    a = ap.parse_args()

    spec = CourseSpec(route=[(5, 2), (4, 2), (3, 2), (2, 2), (1, 2)], styles={(3, 2): "junction"},
                      extra_arms={(3, 2): "EW"}, seed=1)
    course = build_course(spec, jitter=False)
    cam = CameraRenderer(course, CameraModel(), Look(lights=[], speckle=0, noise=0.0))
    c = cell_center((4, 2))
    seam_y = c[1] - 150.0          # seam between start tile (5,2) and tile (4,2)
    img = cam.render(c[0] - a.offset_mm, seam_y - a.seam_mm, math.pi / 2)

    real = cv2.imread(a.frame)
    if real is None:
        raise SystemExit("cannot read " + a.frame)
    real = cv2.resize(real, (224, 224))
    blend = cv2.addWeighted(real, 0.5, img, 0.5, 0)
    big = [cv2.resize(x, (448, 448), interpolation=cv2.INTER_NEAREST) for x in (real, img, blend)]
    for im, label in zip(big, ("real", "simulated", "overlay")):
        cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(a.out, np.hstack(big))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
