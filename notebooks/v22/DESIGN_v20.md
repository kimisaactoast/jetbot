# JetBot line follower v20: design notes

v20 = v19 + **floor tape memory** + **false-finish fix**. Two more experiments are still in the code (loop mode and
grid-aligned green turns) but are switched off, because they did not improve the randomized benchmark (see
"What was tried and dropped"). Algorithm file: `jetbot_core_v20.py`, the same file the robot runs and the
simulator tests (`--core jetbot_core_v20`). Robot notebook: `robot/v20_jetbot.ipynb`.

## 1. Floor tape memory (`FloorMemory`, `PathFollower.from_memory`)

**Problem.** The camera cannot be tilted any lower: the chassis would block the view. As a result, the first
~60–100 mm of floor in front of the wheels is never visible. When the line leaves the view (a sharp corner
passing under the chassis, a curve that leaves the image sideways, a glare frame), v19 had no information and
fell back on heuristics (blind dead-reckoning, pivot toward the last side seen).

**Idea.** Remember where the tape was on the floor, and move the remembered points as the robot moves.

* **Storing points.** Each frame with a usable traced path, every 3rd path point is converted to floor
  coordinates through the camera lookup tables (`GROUND_FX`, `GROUND_FY`, the same fitted fisheye model the
  corner-angle code uses). The point is then stored in a world frame anchored at the robot's odometry pose.
* **Odometry.** The pose is integrated from the *commanded* wheel speeds (`move(left, right, dt)`, midpoint
  rule, `SPEED_MM_PER_UNIT` and `TRACK_MM`). No encoders are needed. This is accurate enough because deadband
  compensation makes the motors respond linearly to the command, and the memory only has to stay right for a
  couple of seconds.
* **Forgetting.** Points older than `MEMORY_SECONDS` (2.5 s) or farther than `MEMORY_RADIUS_MM` (350 mm) are
  ignored. Memory is cleared at the start of a pivot and after a green turn. Otherwise the old line would look
  like a side branch from the new heading.
* **Using it.** When the camera loses the line, `line_lost` asks the memory before falling back on v19's
  logic:
  1. If remembered tape lies **ahead** (25–170 mm ahead of the axle, inside a forward cone), the robot drives
     blind on a pure-pursuit arc to the farthest such point, at `MEMORY_SPEED` (0.08). This is the
     `MEMORY_FOLLOW` state in the logs.
  2. Otherwise, if remembered tape lies clearly to **one side** (≥35 mm sideways, not behind, at least 3:1
     one-sided), the robot pivots toward it. The target angle is measured from the points and clamped to
     45–150°.
  3. Otherwise it falls back on v19's line-lost logic.

## 2. False-finish fix (`perceive`, `NavigationCoordinator.line_runs_into_red`)

**Problem.** In v19, 8 of 144 benchmark runs stopped on a "finish" that wasn't one (WRONG_FINISH). There were
two causes:

* red tape passed the black-tape threshold, so the red band became part of the "line";
* the finish check fired on any red band in view, including the one beside the track.

**Fix.**

* An HSV red mask (hue 0–12 and 168–180, S ≥ 75, V ≥ 45) is computed every frame, dilated 5×5 and *removed*
  from the black-tape mask.
* The finish now counts only when the traced line **ends** (does not continue) and at least 30%
  (`FINISH_RED_AT_LINE_END`) of a small window just beyond its end is red. In other words, the line must run
  into the red band. The existing "red band followed by silver foil" confirmation is unchanged.

## 3. What was tried and dropped (switched off with `LOOP_MODE = False`, `GRID_TURNS = False`)

### Loop mode

Loops were the most common failure tile (v19b: 54 of 119 failures). The idea:

* **Recognise a loop entry** during the green advance: both ends of the crossbar bend away (rounded square)
  and the floor straight ahead is empty (the loop's interior). A crossroads has the line continuing ahead.
* **On the loop:** drive slower, take corners only toward the interior, and accept only markers in the entry
  direction (the exit turn is the same direction as the entry turn).

Recognition worked well in the hand-built scenarios: clean yes/no votes, and crossroads rejected. Two problems
remained:

* **The geometry varies too much.** Exits can be on the opposite side or on an adjacent side only ~60 mm
  round the loop, so any rule about where the exit is broke some layout.
* **No net gain.** On the randomized set the feature alone gave 11/80 finished and a 42.6% mean route, against
  10/80 and 45.3% with it off.

### Grid-aligned green turns

The robot often reaches a junction slightly yawed (just out of a curve or a loop corner), so "turn 90°" leaves it
diagonal. The idea:

* keep a running estimate of the tile-grid orientation (odometry heading + measured line angle, modulo 90°,
  from long straight stretches only);
* end every green turn on a grid axis.

It fixed specific nominal cases, but alone gave 8/80 and 44.8% against the 10/80 and 45.3% baseline. Odometry
drift through several in-place turns, with ±8% wheel mismatch, probably makes the target wrong about as often
as right.

## 4. Processing speed

Doubling the per-frame processing time in the simulator (22 → 45 ms, i.e. about 21 fps → 15 fps of
decisions) left v19b essentially unchanged: 25 → 23 of 144 finished, with the same failure mix. Processing
is not the bottleneck, so it was not optimised.

## 5. How the decision was made

Single nominal runs were misleading. Several fixes that clearly solved one run made the randomized benchmark
worse. Runs are chaotic (a small change flips an outcome), so each feature was measured on the same 80 runs
against a baseline with every new feature off, using the mean route completed (more stable than the finish
count) as the main metric. Only floor memory improved both metrics (13/80, 50.0%).
