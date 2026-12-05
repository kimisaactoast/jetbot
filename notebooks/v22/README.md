# JetBot line-follower simulator

Runs the line-following algorithm on simulated courses, so you can test new tile layouts, edge cases and
parameter changes in seconds instead of re-taping the course.
Pure Python + OpenCV: runs on an M1 MacBook Air, no GPU, no Gazebo / Isaac Sim.

**Results (v18 -> v22) are in RESULTS.md; designs in DESIGN_v19/v20/v22.md.**

```
jetbot_sim/
  jetbot_core_v22.py  the v22 algorithm (recommended): learned steering - goes on the robot with steer_net.py
                      and steer_net_weights.npz (robot/v22_jetbot.ipynb). Needs PyTorch (pip install torch).
  steer_net.py        the steering network; tools/gen_nn_data.py + tools/train_nn.py rebuild it (DESIGN_v22.md)
  jetbot_core_v21.py  the v21 algorithm (best rule-based version)
  jetbot_core_v20.py  the v20 algorithm
  jetbot_core_v19.py  the v19 algorithm, kept for comparison
  jetbot_core.py      v18, copied verbatim from the v18 notebook (sync_notebook.py)
  variants/           v19a-d, v20, v20_nomem: the variants compared in RESULTS.md
  run_one.py          one course -> overview.png, run.mp4, log.csv     (--core picks the algorithm)
  run_batch.py        many courses in parallel -> pass rate per tile type and where it fails
  scenarios.py        hand-built courses: tight_turns, back_to_back, loop_chain, dead_end, gaps, lab_like,
                      and lab_replica = the lab course from the photo (held out as the final test)
  robot/              v20_jetbot.ipynb + jetbot_core_v20.py to copy to the JetBot (v19 files kept too)
  tools/              camera_check (sim vs real frame), compare (tables), contact_sheet (video stills),
                      make_robot_notebook
  sim/                camera, course, robot (calibrated motors) and timing models
```

Pick the algorithm with `--core`: `jetbot_core` (v18), `jetbot_core_v19`, `jetbot_core_v20`, or `variants.v19b` etc.

## Setup (Mac, once)

```bash
cd jetbot_sim
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import platform; print(platform.machine())"    # should print arm64 (native, not Rosetta)
```

## Retraining the network (v22)

```
python tools/gen_nn_data.py --courses 5000-5039 --per-course 100 --out /tmp/nn/val.npz     # ~1 min
python tools/gen_nn_data.py --courses 1000-1399 --per-course 100 --out /tmp/nn/train.npz   # ~8 min, 1.5 GB
python tools/train_nn.py --train /tmp/nn/train.npz --val /tmp/nn/val.npz --out steer_net.pth   # ~22 min, CPU
python -c "import torch,numpy as np; np.savez('steer_net_weights.npz', **{k:v.numpy() for k,v in torch.load('steer_net.pth').items()})"
```

## Daily loop

```bash
# 1. edit jetbot_core_v22.py (the algorithm lives in this file, not in notebook cells; v19 is kept for comparison)

# 2. the known trouble spots
python run_batch.py --core jetbot_core_v22 --scenarios --runs 10

# 3. unseen courses (what the final test is)
python run_batch.py --core jetbot_core_v22 --courses 200

# 4. look at one failure (the batch prints course + run-seed for every failure)
python run_one.py --core jetbot_core_v22 --course 17 --run-seed 17
open out/random_17_run17/run.mp4

# 5. try a parameter change on the same courses first
python run_batch.py --core jetbot_core_v22 --courses 200 --set CORNER_SPEED=0.09 --compare

# 6. compare two algorithm files run for run
python run_batch.py --core jetbot_core_v22 --baseline-core jetbot_core_v19 --courses 100 --compare

# 7. the lab course
python run_batch.py --core jetbot_core_v22 --replica --runs 10
```

`--compare` runs the same courses with and without the change and lists every run it **fixed** and every run
it **broke**. That second list is what manual testing could never show you.

Speed: on this cloud box a 30 s course takes about 6 s with one core (≈5× real time, including rendering).
An M1 should be similar or faster per core. Leave one core free: by default it uses all cores minus one.

## What the video shows
Left: top-down view, blue = route the robot should take, red = where it went, green box = robot.
Right: the 224×224 camera image with the **same overlay as your notebook** (bands, line points, red crossbars,
green marker boxes, yellow junction dot), plus `state`, `owner`, `marker` and `gate` from the log.
v19 adds the traced line (cyan), its end (circle) and, at a corner, an orange arrow showing the side the tape
leaves to; a white dot is tape seen beyond a gap.

## How a run is graded
| outcome | meaning |
|---|---|
| FINISHED | finish detector fired on the finish tile |
| WRONG_FINISH | finish detector fired somewhere else (e.g. saw the finish tile from a neighbouring tile) |
| STOPPED | a controller gave up (`line not reacquired`, `green turn timed out`, ...) |
| OFF_ROUTE | robot ended up > 80 mm from the route for 0.4 s (wrong turn, overshoot, lost line) |
| NO_PROGRESS | still on the route but not advancing for 12 s |

## Courses
Random courses: a random path through the 6×6 grid, random tile per cell (straight, gaps, zig-zag, square
wave, saw-tooth, wiggle, curve, 90° corner, acute corner, chamfer, T/cross junction with decoy arms, loop
square), and sometimes a dead-end detour. **Green markers are placed automatically** wherever the route turns
at a junction (just before it, on the turn side; two for a dead end), so every course is legal.
`--course N` always gives the same course.

Your own course: describe the route cell by cell in `scenarios.py` (see `lab_like`, a simplified version of
the photo). Transcribing the real course there lets you compare simulation with reality directly.

## What is modelled (and how sure it is)
| part | model | confidence |
|---|---|---|
| camera geometry | wide-angle lens, height 75 mm, tilted 47.5°, fitted to your real frame | good: residuals mostly under 3 px |
| image | pink/green colour cast, dim exposure, soft glare from ceiling lights, sparkles, vignette, sensor noise, motion blur, the chassis at the bottom, tile seams, slightly misaligned tiles | approximate; every run randomises these |
| timing | 21 fps camera, 60 ms camera delay, 22 ms processing, newest-frame-only loop with 5 ms sleep, like `run()` | **set `proc_ms` to your log's "processing mean"** |
| motors | stick-slip: a wheel needs 0.08 to start and stops below 0.08, then 125 mm/s at 0.12 (linear); 60 ms lag; ±8 % left/right mismatch | **calibrated on your robot** (37.5 cm in 3 s at 0.12; 0.08 / 0.08) |
| robot | in-place turn at 0.15 takes ROTATION_TIME_360 from the notebook; camera 60 mm ahead of the axle | from your notebook and photo |

The motor model matters most for tight turns and pivots. It is now calibrated with your numbers; the remaining
gaps to reality are lighting/glare and the exact camera mounting - trust **comparisons** (this change fixes 12
runs and breaks 1) more than absolute pass rates.

## Calibrating the robot model (15 minutes on the real robot)
Run these in the notebook after cell 1 (robot on the floor, plenty of room):

```python
# A. straight speed at 0.12: mark the start, measure distance after 3 s
robot.set_motors(0.12, 0.12); time.sleep(3.0); robot.stop()      # distance_mm / 3 = forward_mm_s_at_012

# B. start threshold: smallest command that starts a STOPPED wheel
for c in (0.06, 0.07, 0.08, 0.09, 0.10, 0.11):
    print(c); robot.set_motors(c, c); time.sleep(1.0); robot.stop(); time.sleep(0.5)

# C. deadband: get moving at 0.15, then drop; smallest command that KEEPS it moving
for c in (0.04, 0.05, 0.06, 0.07, 0.08):
    print(c); robot.set_motors(0.15, 0.15); time.sleep(0.4); robot.set_motors(c, c); time.sleep(1.0); robot.stop(); time.sleep(0.5)
```
Put the numbers in `RobotModel` in `sim/robot.py` (`forward_mm_s_at_012`, `start_threshold`, `deadband`), and
the "processing mean" from `summarize_log()` in `TimingModel.proc_ms` in `sim/simulate.py`.

Camera: `python tools/camera_check.py real.png --seam-mm <axle to next seam>` renders the same view and
overlays it on a real frame (instructions in the file).

## Limits
* Flat floor, tape and markers only: no obstacles, ramps or speed bumps.
* Glare is an approximation. For your exact lighting, record real frames and replay them through
  `perceive()`; the simulator and real frames complement each other.
* The route grader assumes the route in the course description is the correct one; check one or two
  failure videos before trusting a new failure category.
