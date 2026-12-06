#!/usr/bin/env python3
"""Obstacle experiment: does the robot stop for a box on the route, and does it carry on correctly after
the box is taken away?

For every course:
  1. a baseline run with no obstacle (up to --cap mm) shows how far the robot gets on its own;
  2. a box is put on a part of the route the baseline drove through, in two kinds of place:
       straight  : an ordinary stretch of line
       junction  : just after a green marker has been read (turn command latched, junction ahead)
  3. the same course and robot/lighting seed is run with the box, once per mode (none / naive / guard).
     A "person" removes the box after the robot has stood in front of it for 3 s.
A run succeeds (PASSED) if the robot gets 600 mm past the box without touching it.

    python run_obstacle_batch.py --core jetbot_core_v24 --courses 30           # ~20 min on 2 cores
    python run_obstacle_batch.py --core jetbot_core_v24 --courses 4 --modes guard   # quick check
    python run_obstacle_batch.py --core jetbot_core_v24 --courses 30 --detour       # go round, never removed
"""
import argparse
import csv
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.course import build_course, random_spec          # noqa: E402
from sim.simulate import simulate                          # noqa: E402
from sim.obstacle import ObstacleSpec                      # noqa: E402
import scenarios                                           # noqa: E402

PAST_MM = 600.0


def route_heading(course, s):
    i = int(np.clip(np.searchsorted(course.route_s, s), 1, len(course.route) - 1))
    d = course.route[i] - course.route[i - 1]
    return math.atan2(d[1], d[0])


def straight_between(course, s0, s1, max_deg=20.0):
    h0 = route_heading(course, s0)
    for s in np.arange(s0, s1 + 1, 10.0):
        if abs((math.degrees(route_heading(course, s) - h0) + 180) % 360 - 180) > max_deg:
            return False
    return True


def detour_placements(course, log, reach, rng):
    """A 12 cm block in the middle of each long straight of obstacle_run (straight 300 mm before, 400 after)."""
    ok = [s for s in np.arange(500.0, reach - PAST_MM, 25.0) if straight_between(course, s - 300, s + 400, 10.0)]
    runs, cur = [], []
    for s in ok:
        if cur and s - cur[-1] > 30:
            runs.append(cur); cur = []
        cur.append(s)
    if cur:
        runs.append(cur)
    return [("detour", float(r[len(r) // 2] + rng.uniform(-50, 50))) for r in runs]


def placements(course, log, reach, rng):
    """(kind, s_mm) boxes on parts of the route the baseline drove through, PAST_MM before where it ended."""
    rows = [r for r in log if isinstance(r[0], float)]
    out = []
    # junction: a box appears 150 mm ahead the moment a green marker is read (turn command latched) -
    # the first and the last such moment in the baseline run, so loops and later junctions are covered too
    starts, prev = [], None
    for r in rows:
        owner, s = r[5], float(r[4])
        latched = owner in ("NN_LEFT", "NN_RIGHT", "GREEN_TURN")
        if latched and prev not in ("NN_LEFT", "NN_RIGHT", "GREEN_TURN") and 400 <= s <= reach - PAST_MM:
            starts.append(s)
        prev = owner
    for s in sorted(set([starts[0], starts[-1]])) if starts else []:
        out.append(("junction", s + 10.0))
    # straight: a random stretch where the route is straight for 400 mm before the box
    cands = [s for s in np.arange(600.0, reach - PAST_MM, 25.0) if straight_between(course, s - 400, s, 8.0)]
    if cands:
        out.append(("straight", float(rng.choice(cands))))
    return out


def get_course(course_id):
    """Random course number, or the obstacle_run scenario for --detour (ids >= 10000: 10000 + run seed)."""
    if course_id >= 10000:
        return build_course(scenarios.get("obstacle_run"))
    return build_course(random_spec(course_id))


def baseline_job(args):
    core, course_id, cap = args
    course = get_course(course_id)
    r = simulate(course, seed=course_id % 10000, core=core, stop_at_s=cap)
    return course_id, r.progress_mm, r.outcome, r.log


def obstacle_job(args):
    core, course_id, kind, s_obs, mode = args
    course = get_course(course_id)
    t0 = time.time()
    if kind == "detour":
        spec = ObstacleSpec(s_obs, kind=kind, radius_mm=60.0)
    elif kind == "straight":
        spec = ObstacleSpec(s_obs, kind=kind)
    else:
        spec = ObstacleSpec(s_obs, kind=kind, trigger_s=s_obs)
    r = simulate(course, seed=course_id % 10000, core=core, obstacle=spec,
                 obstacle_mode=mode, stop_at_s=s_obs + PAST_MM)
    info = r.log[-1] if r.log and r.log[-1][0] == "obstacle" else ("obstacle", None, None, 0, 0, 0)
    ok = r.outcome == "REACHED"
    return dict(course=course_id, kind=kind, s_obs=round(s_obs), mode=mode, outcome="PASSED" if ok else r.outcome,
                reason=r.reason, progress=r.progress_mm, removed_at=info[1], min_clear_mm=info[2],
                stops=info[3], hard_stops=info[4], detours=info[5], wall=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--core", default="jetbot_core_v24")
    ap.add_argument("--courses", type=int, default=30)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--cap", type=float, default=4500.0, help="baseline stops here (mm along the route)")
    ap.add_argument("--modes", default="none,naive,guard")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--out", default="out/obstacle_results.csv")
    ap.add_argument("--detour", action="store_true", help="12 cm block, never removed; modes = detour")
    a = ap.parse_args()
    modes = ["detour"] if a.detour else a.modes.split(",")
    pick = detour_placements if a.detour else placements
    ids = list(range(a.first, a.first + a.courses))
    if a.detour:
        ids = [10000 + i for i in ids]          # obstacle_run, one robot/lighting draw per id

    with Pool(a.workers) as pool:
        print("baselines (no obstacle) ...", flush=True)
        base = pool.map(baseline_job, [(a.core, i, a.cap) for i in ids])
        jobs = []
        for cid, reach, outcome, log in base:
            course = get_course(cid)
            for kind, s in pick(course, log, reach, np.random.default_rng(1000 + cid)):
                for m in modes:
                    jobs.append((a.core, cid, kind, s, m))
        print("%d obstacle runs on %d courses ..." % (len(jobs), len(ids)), flush=True)
        rows = pool.map(obstacle_job, jobs)

    if not rows:
        print("no course had a suitable place for the box")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n%-9s %-6s %5s %8s %10s %8s  %s" % ("place", "mode", "runs", "PASSED", "COLLISION", "other", "closest approach (mm)"))
    for kind in ("straight", "junction", "detour", "all"):
        for m in modes:
            sel = [r for r in rows if r["mode"] == m and (kind == "all" or r["kind"] == kind)]
            if not sel:
                continue
            n = len(sel)
            p = sum(r["outcome"] == "PASSED" for r in sel)
            c = sum(r["outcome"] == "COLLISION" for r in sel)
            clear = [r["min_clear_mm"] for r in sel if r["min_clear_mm"] not in (None, float("inf")) and r["outcome"] != "COLLISION"]
            print("%-9s %-6s %5d %7.0f%% %9.0f%% %7.0f%%  %s" % (kind, m, n, 100.0 * p / n, 100.0 * c / n, 100.0 * (n - p - c) / n,
                  ("min %.0f / median %.0f" % (min(clear), np.median(clear))) if clear else "-"))
    print("\nfailures:")
    for r in rows:
        if r["outcome"] != "PASSED" and r["mode"] != "none":
            print("  course %2d %-8s box at %5d mm  %-6s %-10s %s" % (r["course"], r["kind"], r["s_obs"], r["mode"], r["outcome"], r["reason"]))
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
