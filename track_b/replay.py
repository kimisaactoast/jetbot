"""Replay recorded runs through the CURRENT jetbot_core_v18.py: see what a change would decide, before driving.

Each recorded frame is fed to perception and the controllers with the recorded timestamps. Where the new
decision differs from what the robot did, it is listed. Read the result with one caveat: after the first
real difference the robot would have driven differently, so later recorded frames are no longer what it
would have seen. Use it to check (1) that a fix changes the decision at the failure point, and (2) that
runs which went fine are unchanged up to there.

Laptop (needs python3, opencv-python, numpy):   python replay.py runs/run_20261206_082543
                                                python replay.py runs/run_20261206_082543 --frames 720 760
                                                python replay.py --all
Notebook:   import replay; replay.compare("runs/run_..."); replay.check_all()
"""
import argparse
import csv
import importlib
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RUNS_DIR = os.path.join(HERE, "runs")


def _core():
    import jetbot_core_v18
    return importlib.reload(jetbot_core_v18)


def _short(state):
    return str(state).split(":")[0].strip()


def _open_run(run_dir):
    """v18.14: runs are kept as zips. Accept runs/run_X, runs/run_X.zip or a folder; unzip to a temp folder."""
    if os.path.isdir(run_dir) and os.path.exists(os.path.join(run_dir, "log.csv")):
        return run_dir
    path = run_dir if run_dir.endswith(".zip") else os.path.normpath(run_dir) + ".zip"
    import tempfile, zipfile
    out = os.path.join(tempfile.gettempdir(), "jetbot_replay", os.path.basename(path)[:-4])
    if not os.path.exists(os.path.join(out, "log.csv")):
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
    if not os.path.exists(os.path.join(out, "log.csv")):     # zip made from a parent folder
        for root, _, files in os.walk(out):
            if "log.csv" in files:
                return root
    return out


def replay(run_dir, core=None):
    """[(i, recorded_state, new_state, positions, marker)] for every recorded frame."""
    core = core or _core()
    run_dir = _open_run(run_dir)
    rows = list(csv.DictReader(open(os.path.join(run_dir, "log.csv"))))
    nav = core.NavigationCoordinator()
    out = []
    for r in rows:
        img = cv2.imread(os.path.join(run_dir, "%05d.jpg" % int(r["i"])))
        if img is None:
            continue
        obs = core.perceive(img)[0]
        state = nav.step(obs, float(r["t"]))[2]
        out.append((int(r["i"]), r["state"], state, obs.positions, obs.direction))
    return out


def compare(run_dir, frames=None, core=None, quiet=False):
    """Summary of where the current code decides differently from the recording.
    frames=(a, b): also print every frame in that range (state then / now and the band positions)."""
    res = replay(run_dir, core)
    diffs = [x for x in res if _short(x[1]) != _short(x[2])]
    first = diffs[0][0] if diffs else None
    if not quiet:
        print("%s: %d frames, %d decided differently%s" % (
            os.path.basename(os.path.normpath(run_dir)), len(res), len(diffs),
            "" if first is None else ", first at #%d" % first))
        # group consecutive differing frames into segments
        seg = []
        for x in diffs:
            if (seg and x[0] == seg[-1][-1][0] + 1 and _short(x[1]) == _short(seg[-1][-1][1])
                    and _short(x[2]) == _short(seg[-1][-1][2])):
                seg[-1].append(x)
            else:
                seg.append([x])
        for s in seg[:12]:
            print("  #%d-#%d  recorded: %-22s now: %s" % (s[0][0], s[-1][0], _short(s[0][1]), _short(s[0][2])))
        if len(seg) > 12:
            print("  ... %d more segments" % (len(seg) - 12))
    if frames:
        a, b = frames
        for i, then, now, pos, marker in res:
            if a <= i <= b:
                p = " ".join("%s=%s" % (k[0], "-" if v is None else "%+.2f" % v) for k, v in pos.items())
                print("  #%-5d %-24s %-24s %s marker=%s" % (i, then[:24], now[:24], p, marker))
    return first


def check_all(core=None):
    """Replay every run in runs/: a quick regression check after an edit."""
    core = core or _core()
    names = sorted(set(d[:-4] if d.endswith(".zip") else d for d in os.listdir(RUNS_DIR) if d.startswith("run_")))
    if not names:
        print("no recorded runs in", RUNS_DIR)
    for d in names:
        compare(os.path.join(RUNS_DIR, d), core=core)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run folder (e.g. runs/run_20261206_082543)")
    ap.add_argument("--frames", nargs=2, type=int, metavar=("FROM", "TO"), help="print these frames in detail")
    ap.add_argument("--all", action="store_true", help="replay every run in runs/")
    a = ap.parse_args()
    if a.all or not a.run:
        check_all()
    else:
        compare(a.run, frames=a.frames)
