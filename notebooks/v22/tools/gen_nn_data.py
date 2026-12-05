"""Generate labelled camera frames for the learned steering network (v22).

For random courses (seeds far away from the benchmark's 0-29 and never the hand-built scenarios or the lab
replica), sample robot poses along the reference route, perturbed sideways and in heading the way a real run
wanders, render what the camera sees, and label each frame with where the route goes next:
the route points LOOKAHEADS mm further along the route, in robot coordinates (forward, left) from the axle.

    python tools/gen_nn_data.py --courses 1000-1399 --per-course 100 --out /tmp/nn/train.npz
    python tools/gen_nn_data.py --courses 5000-5039 --per-course 100 --out /tmp/nn/val.npz
"""
import argparse, math, os, sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_one                                    # noqa: E402
from sim.course import build_course              # noqa: E402
from sim.camera import CameraRenderer, Look      # noqa: E402

IMG = 112                       # network input: 112x112 BGR (the robot resizes its 224x224 frame the same way)
LOOKAHEADS = (40.0, 80.0, 120.0, 160.0, 200.0)   # mm along the route from the robot's route position


def preprocess(img224):
    return cv2.resize(img224, (IMG, IMG), interpolation=cv2.INTER_AREA)


def route_at(course, s):
    """Point and unit tangent of the reference route at arc length s."""
    rs = course.route_s
    i = int(np.clip(np.searchsorted(rs, s), 1, len(rs) - 1))
    a, b = course.route[i - 1], course.route[i]
    t = (s - rs[i - 1]) / max(rs[i] - rs[i - 1], 1e-6)
    p = a + (b - a) * np.clip(t, 0, 1)
    # tangent from a slightly longer chord (5 mm resampling is noisy at corners)
    j0, j1 = max(i - 3, 0), min(i + 3, len(rs) - 1)
    d = course.route[j1] - course.route[j0]
    return p, d / (np.linalg.norm(d) + 1e-9)


def marked_junctions(course):
    """[(s_junction, 'LEFT'/'RIGHT')] for every pass of the route that a green marker applies to:
    the marker lies beside the route on one side, and the route turns to that side just after it."""
    out = []
    R, S = course.route, course.route_s
    for m in course.markers:
        d = np.hypot(R[:, 0] - m[0], R[:, 1] - m[1])
        idx = np.flatnonzero(d < 45.0)
        if idx.size == 0:
            continue
        # one candidate per separate pass (route can pass the same marker twice)
        passes = np.split(idx, np.flatnonzero(np.diff(idx) > 5) + 1)
        for ps in passes:
            i = ps[np.argmin(d[ps])]
            sm = S[i]
            p, t = route_at(course, sm)
            side = np.sign(-t[1] * (m[0] - p[0]) + t[0] * (m[1] - p[1]))      # + = marker on the left
            _, t0 = route_at(course, max(sm - 40.0, 0.0))
            _, t1 = route_at(course, min(sm + 160.0, S[-1]))
            turn = math.degrees(math.atan2(t0[0] * t1[1] - t0[1] * t1[0], t0 @ t1))
            if abs(turn) < 45 or abs(turn) > 135 or np.sign(turn) != side:
                continue
            out.append((float(sm + 30.0), "LEFT" if turn > 0 else "RIGHT"))
    return out


CMDS = ("NONE", "LEFT", "RIGHT")


def one_course(args):
    seed, per_course = args
    rng = np.random.default_rng(seed * 7919 + 13)
    course = build_course(run_one.random_spec(seed), rng=np.random.default_rng(seed))
    s_max = course.finish_s - 30.0
    junctions = marked_junctions(course)
    imgs, labels, meta, cmds = [], [], [], []
    cam = None
    for k in range(per_course):
        if k % 25 == 0:
            cam = CameraRenderer(course, look=Look.random(rng), rng=rng)
        if junctions and rng.random() < 0.4:       # oversample marked junction approaches (rare otherwise)
            sj, _ = junctions[rng.integers(len(junctions))]
            s = float(np.clip(sj + rng.uniform(-380, 200), 0.0, s_max))
        else:
            s = rng.uniform(0.0, s_max)
        cmd = 0
        for sj, dj in junctions:
            if sj - rng.uniform(220, 380) <= s <= sj + rng.uniform(60, 180):
                cmd = CMDS.index(dj)
        if cmd and rng.random() < 0.1:
            cmd = 0                                  # command missed: the network must still read the marker
        p, t = route_at(course, s)
        n = np.array([-t[1], t[0]])                        # left normal
        lat = float(np.clip(rng.normal(0, 18.0), -60, 60))
        heading = math.atan2(t[1], t[0])
        if rng.random() < 0.25:
            heading += math.radians(rng.uniform(-45, 45))  # strongly misaligned (after a turn, in a corner)
        else:
            heading += math.radians(rng.normal(0, 10))
        x, y = p + n * lat
        yaw = rng.normal(0, 0.8) if rng.random() < 0.3 else 0.0
        img = cam.render(x, y, heading, yaw_rate=yaw, speed_mm_s=rng.uniform(0, 130))
        c, si = math.cos(heading), math.sin(heading)
        lab = []
        for L in LOOKAHEADS:
            q, _ = route_at(course, min(s + L, course.route_s[-1]))
            dx, dy = q[0] - x, q[1] - y
            lab += [c * dx + si * dy, -si * dx + c * dy]       # forward, left (mm)
        imgs.append(preprocess(img))
        labels.append(lab)
        meta.append((seed, s, lat, heading))
        cmds.append(cmd)
    return (np.array(imgs, np.uint8), np.array(labels, np.float32), np.array(meta, np.float32),
            np.array(cmds, np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--courses", default="1000-1399")
    ap.add_argument("--per-course", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.courses.split("-"))
    with Pool(a.workers) as pool:
        parts = pool.map(one_course, [(s, a.per_course) for s in range(lo, hi + 1)], chunksize=4)
    X = np.concatenate([p[0] for p in parts])
    Y = np.concatenate([p[1] for p in parts])
    M = np.concatenate([p[2] for p in parts])
    C = np.concatenate([p[3] for p in parts])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, X=X, Y=Y, M=M, C=C, lookaheads=np.array(LOOKAHEADS))
    print("wrote", a.out, X.shape, Y.shape, "commands", np.bincount(C, minlength=3))


if __name__ == "__main__":
    main()
