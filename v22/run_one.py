#!/usr/bin/env python3
"""Run ONE course and save everything needed to see what happened.

Examples
  python run_one.py --course 12                 # random course #12 (same number = same course)
  python run_one.py --scenario loop_chain       # a hand-built test (see scenarios.py)
  python run_one.py --course 12 --run-seed 5    # same course, different robot/lighting draw
  python run_one.py --course 12 --nominal       # no randomisation: nominal robot, default lighting
  python run_one.py --course 12 --set GREEN_COOLDOWN=0.3 --set KP=0.16   # try parameter changes
  python run_one.py --core jetbot_core_v24 --course 0 --obstacle-at 1500            # box on the route at 1.5 m
  python run_one.py --core jetbot_core_v24 --course 0 --obstacle-pop 445 --obstacle-mode naive
                                         # box appears 15 cm ahead at 445 mm (a green marker), naive stop

Writes to out/<name>/: overview.png (course, route in blue, robot path in red, failure circled),
run.mp4 (top-down + camera view with the notebook's overlay), log.csv (every control frame).
"""
import argparse
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.course import build_course, random_spec          # noqa: E402
from sim.simulate import simulate, course_overview, LOG_FIELDS, TimingModel  # noqa: E402
import scenarios                                           # noqa: E402


def parse_sets(items):
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        out[k.strip()] = json.loads(v) if v.strip()[0] in "[{" else float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--course", type=int, help="random course number")
    g.add_argument("--scenario", help="named scenario: " + ", ".join(scenarios.SCENARIOS))
    ap.add_argument("--run-seed", type=int, default=None, help="robot/lighting randomisation seed (default: course number)")
    ap.add_argument("--nominal", action="store_true", help="no randomisation")
    ap.add_argument("--set", action="append", help="override a jetbot_core parameter, e.g. --set KP=0.16")
    ap.add_argument("--core", default="jetbot_core", help="algorithm module, e.g. variants.v19")
    ap.add_argument("--proc-ms", type=float, default=None, help="simulated processing time per frame (default 22)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--obstacle-at", type=float, default=None, help="box on the route at this distance (mm)")
    ap.add_argument("--obstacle-pop", type=float, default=None,
                    help="box appears 150 mm ahead when the robot reaches this route distance (mm)")
    ap.add_argument("--obstacle-mode", default="guard", choices=("none", "naive", "guard"))
    a = ap.parse_args()

    spec = random_spec(a.course) if a.course is not None else scenarios.get(a.scenario)
    course = build_course(spec)
    seed = a.run_seed if a.run_seed is not None else (a.course or 0)
    name = (spec.name + "_run%d" % seed) if not a.nominal else spec.name + "_nominal"
    folder = os.path.join(a.out, name)
    os.makedirs(folder, exist_ok=True)
    overrides = parse_sets(a.set)
    obstacle = None
    if a.obstacle_at is not None or a.obstacle_pop is not None:
        from sim.obstacle import ObstacleSpec
        obstacle = (ObstacleSpec(a.obstacle_at) if a.obstacle_at is not None
                    else ObstacleSpec(a.obstacle_pop, trigger_s=a.obstacle_pop))
        name += "_obst_%s" % a.obstacle_mode
        folder = os.path.join(a.out, name)
        os.makedirs(folder, exist_ok=True)

    r = simulate(course, seed=seed, overrides=overrides, randomize=0.0 if a.nominal else 1.0, core=a.core,
                 timing=TimingModel(proc_ms=a.proc_ms) if a.proc_ms else None,
                 video_path=None if a.no_video else os.path.join(folder, "run.mp4"),
                 obstacle=obstacle, obstacle_mode=a.obstacle_mode)
    cv2.imwrite(os.path.join(folder, "overview.png"), course_overview(course, r))
    with open(os.path.join(folder, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LOG_FIELDS)
        w.writerows(row for row in r.log if row and row[0] != "obstacle")
    s = r.summary()
    print("%s: %s  (%s)" % (name, r.outcome, r.reason))
    print("  sim %.1f s, route %d/%d mm, %d frames, wall %.1f s" % (r.sim_time, r.progress_mm, r.route_mm, r.frames, r.wall_time))
    if not r.success:
        print("  failed in cell %s (%s) at x=%s y=%s mm" % (s["fail_cell"], s["fail_style"], *s["fail_xy"]))
    print("  output:", folder)


if __name__ == "__main__":
    main()
