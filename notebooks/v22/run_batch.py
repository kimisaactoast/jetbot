#!/usr/bin/env python3
"""Run many courses in parallel and report where the algorithm fails.

Examples
  python run_batch.py --courses 100                    # random courses 0..99
  python run_batch.py --courses 100 --start 100        # courses 100..199
  python run_batch.py --scenarios --runs 10            # every scenario, 10 robot/lighting draws each
  python run_batch.py --courses 200 --set GREEN_CHAIN_START=0.4 --compare
        # same courses with and without the change; lists courses that got better / worse
  python run_batch.py --courses 100 --videos 5         # also save videos of the first 5 failures

Output: out/<tag>/summary.csv (one row per run) and out/<tag>/failures/<run>/overview.png.
Reproduce any row with: python run_one.py --course <course> --run-seed <run_seed>
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

FIELDS = ("label", "course", "run_seed", "outcome", "reason", "fail_cell", "fail_style", "fail_xy",
          "progress_mm", "route_mm", "sim_time", "wall_time")


def _job(args):
    label, course_id, scenario, run_seed, overrides, randomize, folder, video, core, proc_ms = args
    sys.path.insert(0, ROOT)
    from sim.course import build_course, random_spec
    from sim.simulate import simulate, course_overview, TimingModel
    timing = TimingModel(proc_ms=proc_ms) if proc_ms else None
    import scenarios
    spec = scenarios.get(scenario) if scenario else random_spec(course_id)
    course = build_course(spec)
    r = simulate(course, seed=run_seed, overrides=overrides, randomize=randomize, core=core, timing=timing)
    row = dict(label=label, course=scenario or course_id, run_seed=run_seed, **{k: v for k, v in r.summary().items()
                                                                                  if k in FIELDS})
    row["_tiles"] = r.tiles
    if not r.success and folder:
        d = os.path.join(folder, "failures", "%s_%s_run%d" % (label, scenario or course_id, run_seed))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, "overview.png"), course_overview(course, r))
        if video:
            simulate(course, seed=run_seed, overrides=overrides, randomize=randomize,
                     video_path=os.path.join(d, "run.mp4"), core=core, timing=timing)
    return row


def run_set(jobs, workers):
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                ok = sum(r["outcome"] == "FINISHED" for r in rows)
                print("  %d/%d done, %d finished, %.0f s" % (i, len(jobs), ok, time.time() - t0), flush=True)
    rows.sort(key=lambda r: (str(r["course"]), r["run_seed"]))
    return rows


def tile_table(rows):
    """Pass rate per tile type over every tile the robot reached."""
    seen, failed = Counter(), Counter()
    for r in rows:
        for style, ok in r.get("_tiles", []):
            seen[style] += 1
            failed[style] += not ok
    print("  per tile type (reached -> failed, pass rate):")
    for style, n in sorted(seen.items(), key=lambda kv: -(kv[1] - failed[kv[0]]) / kv[1]):
        print("    %-12s %4d -> %3d   %5.1f%%" % (style, n, failed[style], 100.0 * (n - failed[style]) / n))


def report(rows, title):
    n = len(rows)
    ok = sum(r["outcome"] == "FINISHED" for r in rows)
    print("\n%s: %d/%d finished (%.0f%%)" % (title, ok, n, 100.0 * ok / max(n, 1)))
    tile_table(rows)
    fails = [r for r in rows if r["outcome"] != "FINISHED"]
    if not fails:
        return
    print("  by outcome:", ", ".join("%s %d" % kv for kv in Counter(r["outcome"] for r in fails).most_common()))
    print("  by tile where it failed:", ", ".join("%s %d" % kv for kv in Counter(r["fail_style"] for r in fails).most_common()))
    reasons = Counter(r["reason"].split(" (")[0] if r["outcome"] != "OFF_ROUTE" else "left the route" for r in fails)
    print("  reasons:", ", ".join("%s %d" % kv for kv in reasons.most_common(6)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--courses", type=int, default=0, help="number of random courses")
    ap.add_argument("--start", type=int, default=0, help="first random course number")
    ap.add_argument("--scenarios", action="store_true", help="include every hand-built scenario (not the replica)")
    ap.add_argument("--replica", action="store_true", help="include the replica of the lab course")
    ap.add_argument("--runs", type=int, default=1, help="robot/lighting draws per course")
    ap.add_argument("--nominal", action="store_true", help="no randomisation of robot, timing and lighting")
    ap.add_argument("--set", action="append", help="override a jetbot_core parameter, e.g. --set KP=0.16")
    ap.add_argument("--core", default="jetbot_core", help="algorithm module, e.g. variants.v19")
    ap.add_argument("--baseline-core", default=None, help="with --compare: compare --core against this module")
    ap.add_argument("--proc-ms", type=float, default=None, help="simulated processing time per frame (default 22)")
    ap.add_argument("--compare", action="store_true", help="also run without --set and compare")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--videos", type=int, default=0, help="save videos for this many failures")
    ap.add_argument("--tag", default=None, help="output folder name (default: timestamp)")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    from run_one import parse_sets
    import scenarios
    overrides = parse_sets(a.set)
    tag = a.tag or time.strftime("batch_%Y%m%d_%H%M%S")
    folder = os.path.join(a.out, tag)
    os.makedirs(folder, exist_ok=True)
    randomize = 0.0 if a.nominal else 1.0

    targets = [(c, None) for c in range(a.start, a.start + a.courses)]
    if a.scenarios:
        targets += [(None, s) for s in scenarios.SCENARIOS if s != "lab_replica"]
    if a.replica:
        targets.append((None, "lab_replica"))
    if not targets:
        ap.error("nothing to run: give --courses N, --scenarios and/or --replica")

    def jobs(label, ov, video_budget, core):
        out = []
        for c, s in targets:
            for k in range(a.runs):
                seed = (c if c is not None else 1000) * 7919 + k if a.runs > 1 else (c if c is not None else 1000)
                out.append((label, c, s, seed, ov, randomize, folder, video_budget > 0, core, a.proc_ms))
        return out

    print("%d runs on %d workers -> %s" % (len(targets) * a.runs * (2 if a.compare else 1), a.workers, folder))
    name = a.core.split(".")[-1]
    sets = [("changed" if overrides else name, overrides, a.core)]
    if a.compare and overrides:
        sets.insert(0, (name + "_base", {}, a.core))
    if a.compare and a.baseline_core:
        sets.insert(0, (a.baseline_core.split(".")[-1], {}, a.baseline_core))
    results = {}
    for label, ov, core in sets:
        print("\n[%s] %s %s" % (label, core, ov or ""))
        js = jobs(label, ov, a.videos, core)
        if a.videos:   # only the first N failures get videos: run once without, then re-run failures with video
            js = [j[:-1] + (False,) for j in js]
        rows = run_set(js, a.workers)
        if a.videos:
            fails = [r for r in rows if r["outcome"] != "FINISHED"][: a.videos]
            redo = [(label, r["course"] if isinstance(r["course"], int) else None,
                     None if isinstance(r["course"], int) else r["course"], r["run_seed"], ov, randomize, folder, True,
                     core, a.proc_ms)
                    for r in fails]
            if redo:
                print("  recording %d failure videos" % len(redo))
                run_set(redo, a.workers)
        results[label] = rows
        with open(os.path.join(folder, "summary_%s.csv" % label), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        report(rows, label)

    if len(results) == 2:
        first, second = list(results)
        base = {(r["course"], r["run_seed"]): r["outcome"] for r in results[first]}
        new = {(r["course"], r["run_seed"]): r["outcome"] for r in results[second]}
        better = [k for k in base if base[k] != "FINISHED" and new.get(k) == "FINISHED"]
        worse = [k for k in base if base[k] == "FINISHED" and new.get(k) != "FINISHED"]
        print("\nCOMPARE: %d runs fixed, %d runs broken by the change" % (len(better), len(worse)))
        for k in worse[:15]:
            print("  broken: course %s run-seed %s -> %s" % (k[0], k[1], new[k]))
        for k in better[:15]:
            print("  fixed:  course %s run-seed %s" % k)
    print("\nOutput in", folder)


if __name__ == "__main__":
    main()
