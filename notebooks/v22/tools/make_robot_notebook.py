#!/usr/bin/env python3
"""Build the robot notebook (v19 or v20) from the v18 notebook.

    python tools/make_robot_notebook.py v18_jetbot.ipynb robot/v20_jetbot.ipynb v20

The algorithm (parameters, perception, controllers) now lives in jetbot_core_v19.py, the same file the
simulator tests. The notebook keeps your hardware setup, self-test, preview/drive loop and cleanup cells,
and imports the algorithm instead of defining it. Copy jetbot_core_v19.py next to the notebook on the JetBot.
"""
import copy
import json
import sys


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


IMPORT_CELL = '''# The algorithm (all parameters, perception and controllers) lives in jetbot_core_v19.py - the SAME file the
# simulator tests. To change a parameter: edit jetbot_core_v19.py, then re-run this cell.
import importlib
import jetbot_core_v19
importlib.reload(jetbot_core_v19)
from jetbot_core_v19 import *
print("jetbot_core_v19 loaded: FOLLOW_SPEED=%.2f  ROTATION_TIME_360=%.2f  MOTOR_DEADBAND=%.2f"
      % (FOLLOW_SPEED, ROTATION_TIME_360, MOTOR_DEADBAND))
'''

SPIN_CELL = '''def spin_test(seconds=3.02):
    """Spin in place for a fixed time THROUGH the deadband compensation; measure the angle turned and set
    ROTATION_TIME_360 = seconds * 360 / angle in jetbot_core_v19.py."""
    try:
        robot.set_motors(motor_command(-GREEN_TURN_SPEED), motor_command(GREEN_TURN_SPEED))
        time.sleep(seconds)
    finally:
        robot.stop()

def drive_test(seconds=3.0, speed=0.12):
    """Drive straight through the compensation: distance / seconds should be ~ speed * SPEED_MM_PER_UNIT mm/s."""
    try:
        robot.set_motors(motor_command(speed), motor_command(speed))
        time.sleep(seconds)
    finally:
        robot.stop()

# spin_test(3.02)    # uncomment to calibrate ROTATION_TIME_360 (the robot will spin)
# drive_test(3.0)    # expect ~375 mm at 0.12 (the calibration you measured: 37.5 cm in 3 s)
'''

INTRO_V20 = '''# JetBot line follower — v20

v20 = v19 + **floor memory** (the tape seen in recent frames is kept in robot coordinates using wheel odometry,
so when the camera loses the line - near tape under the chassis, sharp corners, glare - the robot steers to
where the tape was) + a **false-finish fix** (red is removed from the black-tape mask and the finish only counts
when the traced line runs INTO red). Loop mode and grid-aligned turns are in the code but switched off
(`LOOP_MODE`, `GRID_TURNS`): they did not improve the randomized benchmark. Algorithm: `jetbot_core_v20.py`.
'''

INTRO_V21 = '''# JetBot line follower — v21

v21 = v20 + **counter-rotating sharp turns**: while following the line, if the aim point is more than
`SHARP_TURN_DEG` (45°) off the heading, the outer wheel drives forward at 0.12 and the inner wheel runs
backwards at 60 % of that, so the robot turns about a point near its axle instead of swinging wide on a
stopped inner wheel. Algorithm: `jetbot_core_v21.py`.
'''

INTRO_V22 = '''# JetBot line follower — v22 (learned steering)

v22 = v21 + a small neural network that steers. Every frame, `steer_net.py` predicts where the route goes
next (5 points, 40-200 mm ahead); the robot steers toward the 120 mm point (pure pursuit, with v21's
counter-rotating turn above 45°). It replaces the hand-written line following, corner, jog and gap code.

**Still rule-based:** green marker detection, which *latches* LEFT/RIGHT and passes it to the network as a
command until the turn is done (the marker vanishes under the camera before the junction); double-marker
U-turns; and the finish check.

**Files that must sit next to this notebook:** `jetbot_core_v22.py`, `steer_net.py`, `steer_net_weights.npz`.
**First run section 4** (network check) with the robot on the course, motors off.
'''

INTRO = '''# JetBot line follower — v19

v19 = v18's green-marker logic + **motor deadband compensation** + a **path-tracing line follower**
(corner manoeuvres, jog plans for square waves, gap crossing, angle-aware turns). Developed and tested in the
simulator (`jetbot_sim/`, see `RESULTS.md`). The algorithm is in `jetbot_core_v19.py`; this notebook keeps
the hardware, preview and drive cells from v18 unchanged.
'''


NN_MD = """## 4. Network check (motors off)
Loads the network (on the GPU, half precision), times it on live camera frames and prints what it predicts.
Put the robot on a straight line, a curve and before a marked junction and check the predictions make sense:
`forward, left` in mm from the wheel axle (left positive). Inference should take well under 20 ms."""

NN_CHECK_CELL = '''nn = NNSteer()
print("network on", nn.device)
frame = camera.value.copy()
t0 = time.time()
for _ in range(50):
    pts = nn.predict(frame)
print("inference: %.1f ms per frame" % ((time.time() - t0) / 50 * 1000))
for cmd in ("NONE", "LEFT", "RIGHT"):
    pts = nn.predict(camera.value.copy(), cmd)
    print("%-5s" % cmd, "  ".join("(%4.0f,%4.0f)" % (f, l) for f, l in pts))
'''

RECORD_MD = """## 5a. Record real frames (optional, for fine-tuning)
If the robot behaves worse on the real course than in the simulator, the network can be fine-tuned on real
frames. Set `RECORD = True`, drive a few *successful* runs with section 5 (or push the robot by hand along the
route with the motors off), then `save_recording()`. Send the .npz: frames + wheel commands + time are enough to
label each frame with where the robot actually went next (from the wheel odometry)."""

RECORD_CELL = '''RECORD = False
REC = deque(maxlen=12000)          # ~10 min at 20 Hz; 112x112 frames, ~450 MB max

_decide = NavigationCoordinator.decide
def _recording_decide(self, obs, now):
    command = _decide(self, obs, now)
    if RECORD:
        small = cv2.resize(obs.frame, (112, 112), interpolation=cv2.INTER_AREA)
        REC.append((now, small, command[0], command[1], getattr(self, "turn_cmd", "NONE")))
    return command
NavigationCoordinator.decide = _recording_decide

def save_recording(path=None):
    path = path or time.strftime("rec_%Y%m%d_%H%M%S.npz")
    if not REC:
        print("nothing recorded"); return
    t, X, l, r, c = zip(*REC)
    np.savez_compressed(path, t=np.array(t), X=np.array(X), left=np.array(l), right=np.array(r), cmd=np.array(c))
    print("saved", len(REC), "frames to", path)
    REC.clear()
'''


def main():
    src, dst = sys.argv[1], sys.argv[2]
    version = sys.argv[3] if len(sys.argv) > 3 else "v19"
    global IMPORT_CELL, SPIN_CELL, INTRO
    IMPORT_CELL = IMPORT_CELL.replace("jetbot_core_v19", "jetbot_core_" + version)
    SPIN_CELL = SPIN_CELL.replace("jetbot_core_v19", "jetbot_core_" + version)
    if version == "v20":
        INTRO = INTRO_V20
    if version == "v21":
        INTRO = INTRO_V21
    if version == "v22":
        INTRO = INTRO_V22
    nb = json.load(open(src))
    cells = nb["cells"]

    def find(test):
        for i, c in enumerate(cells):
            if test("".join(c["source"])):
                return i
        raise SystemExit("cell not found")

    setup = find(lambda s: "from jetbot import" in s)
    selftest = find(lambda s: "def synth(" in s)
    drive_md = find(lambda s: s.startswith("## 5."))
    out = [md(INTRO), md("## 1. Setup"), copy.deepcopy(cells[setup]),
           md("## 2. Algorithm (jetbot_core_%s.py) and calibration" % version), code(IMPORT_CELL), code(SPIN_CELL),
           md("## 3. Perception self-test"), copy.deepcopy(cells[selftest])]
    if version == "v22":
        out += [md(NN_MD), code(NN_CHECK_CELL), md(RECORD_MD), code(RECORD_CELL)]
    out += [copy.deepcopy(c) for c in cells[drive_md:]]
    nb["cells"] = out
    json.dump(nb, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
