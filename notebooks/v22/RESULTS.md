# v22 results (latest): learned steering

**v22 = v21 + a small CNN that steers** (DESIGN_v22.md). Green-marker detection, U-turns and the finish
check stay rule-based. The detector passes its marker direction to the network as a turn command. Same 144
benchmark runs and the same 10-run lab replica as every version below. No benchmark course, scenario or
replica frame was used in training.

| | v21 | v22a: network only, no command | **v22: network + latched turn command** |
|---|---|---|---|
| finished (of 144) | 30 (21%) | 41 (28%) | **61 (42%)** |
| average route completed | 52.2% | 56.7% | **71.9%** |
| paired gain vs v21 (± standard error) | | +4.5 ± 3.6 | **+19.8 ± 3.2** |
| junctions | 90.6% | 81.8% | **97.7%** |
| loops | 77.0% | 85.9% | 82.7% |
| acute corners | 80.8% | 94.5% | **90.4%** |
| 90° corners / zig-zag / square wave | 97 / 98 / 91% | 100 / 97 / 100% | **99.7 / 100 / 100%** |
| **lab replica: finished** | 0/10 | 0/10 | **4/10** |
| lab replica: average route | 20% | 50% | **71%** |

**Reading the numbers**

* **The first-ever completions of the lab replica.** The video `replica_v22_full_run.mp4` shows one.
* **Remaining failures:** 52 of 83 are in loops. On the replica, 4 of the 6 failures are in the upper-left
  loop (2,3).
* **This is simulation only.** The network has never seen a real camera frame, so test it on the real robot
  before trusting these numbers (DESIGN_v22.md §5).

---

# v21 results (latest): counter-rotating sharp turns

**v21 = v20 + one rule.** While following the line, if the aim point is more than `SHARP_TURN_DEG` off the
heading, the outer wheel drives at 0.12 and the inner wheel runs backwards at 60% of that. Before, the inner
wheel slowed into the motor deadband and stopped, so the robot swung wide. Same 144 runs as v19b and v20.

| | v20 | v21 at 35° | **v21 at 45°** | v21 at 60° |
|---|---|---|---|---|
| finished (of 144) | 26 | 25 | **30** | 28 |
| average route completed | 45.2% | 48.1% | **52.2%** | 47.8% |
| paired gain vs v20 (± standard error) | | +2.8 ± 2.4 | **+6.9 ± 2.3** | +2.6 ± 1.8 |
| loop tiles passed | 72% | 66% | **77%** | 70% |
| 90° corners | 94.7% | 98.3% | 96.9% | 97.4% |
| lab replica finished | 0/10 | | 0/10 (avg 20%, furthest 3552 mm) | |

**Reading the numbers**

* 45° is the default.
* All three thresholds beat v20, so the gain is real. The neighbours' smaller gains suggest some of 45°'s
  +6.9 is luck, so expect about +3 to +7 points.
* The lab replica is unchanged: every run that reaches the first loop at (4,4) still leaves the route there.

---

# v20 results (latest) - simulator, calibrated robot

**v20 = v19b + floor tape memory + false-finish fix** (`jetbot_core_v20.py`, design in `DESIGN_v20.md`).
Same 144-run development set and same 10-run lab replica as below, same robot randomisation.

| | v18 | v19b | **v20** |
|---|---|---|---|
| finished the whole course (144 runs) | 15 (10%) | 25 (17%) | **26 (18%)** |
| average share of the route completed | 36% | 44.4% | **45.2%** |
| false finishes (stopped on the wrong red) | 4 | 8 | **2** |
| loop tiles passed | 56% | 67% | **72%** (170 reached) |
| acute corners | 42% | 80% | **83%** |
| junctions | 88% | 92% | 90% |
| lab replica: finished | 0/10 | 0/10 | 0/10 |
| lab replica: average route / furthest | 18% / 3966 mm | 18% / 3569 mm | 20% / 3552 mm |

**How to read this.**

* **The false-finish fix is a clear win** (8 → 2).
* **The overall improvement is small and within the noise.** Per run, v20 completes 0.8 percentage points
  more of the route than v19b, with a standard error of 2.3 points. Each run is chaotic: a tiny change flips
  the outcome of a single course.
* **Floor memory** helped in a controlled ablation (80 runs, all other new features off): 10 → 13 finished and
  45.3% → 50.0% of the route. It does no harm on the full set.
* **The lab replica is still not completed.** Every run that reaches the first loop (lower right, (4,4))
  leaves the route inside it, typically by overshooting the loop's bottom-right corner, where a stub joins the
  bottom side. The video `replica_v20_furthest_run.mp4` shows this.
* **Processing speed is not a bottleneck.** v19b with 45 ms instead of 22 ms per frame: 23 vs 25 finished,
  same failure mix.

**Tried and switched off** (in the code, `LOOP_MODE` / `GRID_TURNS`; details in DESIGN_v20.md §3). Ablation,
80 runs, against 10/80 and 45.3% with all new features off:

* loop mode (recognise a loop at the entry; slow down; take corners only toward the interior; accept only the
  exit marker): 11/80, 42.6%;
* grid-aligned green turns: 8/80, 44.8%.

Both fixed specific hand-built cases but did not generalise. Loop exits can be on the opposite or an adjacent
side, and odometry drift makes the grid estimate unreliable.

**What this means for the next step.** Loops remain the limiting tile, and rule-based fixes have hit
diminishing returns: each rule that fixes one loop layout breaks another. This is the natural point to try
learning-based steering, trained on the simulator, which can produce unlimited labelled loop images.

---

# v18 vs v19: simulator results with the calibrated robot

**Robot model (your measurements):** 37.5 cm in 3 s at 0.12 (125 mm/s), wheels need 0.08 to start and stop
below 0.08. Every run randomises motor gains (±8 % per wheel), deadband (±0.01), latency, frame rate, lighting,
glare and the start pose, so each number is "how often it works", not one lucky run.

**Variants**
| name | what it is |
|---|---|
| v18 | your notebook, unchanged |
| v19a | v18 + motor deadband compensation only |
| **v19b** | v19a + path-tracing line follower, corner/jog/gap manoeuvres, distance-based and angle-aware green turns (DESIGN_v19.md). **Recommended: `jetbot_core_v19.py`** |
| v19c | v19b driven slower (follow 0.10, corners 0.09, pivots 0.13) |
| v19d | v19b + "own line must run into the red band" finish check (no measurable effect: identical results to v19b) |

## 1. Development set: 6 scenarios × 4 + 30 random courses × 4 (144 runs each)
Per-tile pass rate = of all tiles of that type the robot reached, the share it got past (tiles reached in
brackets). Random courses average ~20 tiles each, so finishing a whole one needs every tile to succeed.

| | v18 | v19a | **v19b** | v19c |
|---|---|---|---|---|
| finished the whole course | 15/144 (10%) | 16/144 (11%) | **25/144 (17%)** | 23/144 (16%) |
| average share of the route completed | 36% | 40% | **44%** | 42% |
| zig-zag | 76% (38) | 93% (43) | **96% (51)** | 90% (50) |
| acute corner (> 90°) | 42% (52) | 22% (54) | **80% (64)** | 84% (61) |
| square wave | 88% (26) | 97% (34) | **94% (32)** | 87% (31) |
| saw-tooth | 96% (24) | 100% (32) | **100% (32)** | 96% (26) |
| loop | 56% (109) | 62% (132) | **67% (166)** | 63% (148) |
| junction (T/cross, markers) | 88% (200) | 93% (238) | **92% (253)** | 90% (242) |
| 90° corner | 96% (181) | 96% (196) | 95% (221) | 97% (214) |
| chamfer | 97% (35) | 97% (37) | 94% (53) | 96% (51) |
| curve | 99% (135) | 99% (146) | 97% (157) | 97% (151) |
| straight / gap / dead end | 97-100% | 98-100% | 97-100% | 96-100% |
| long gap (90-150 mm) | 86% (21) | 86% (22) | 85% (26) | 85% (26) |

Remaining v19b failures (119): 107 "left the route" (mostly inside loops), 8 false finish (finish tile seen
from a neighbouring tile), 4 stopped.

## 2. Final test: replica of the lab course (held out, 10 runs each)
`python run_batch.py --core jetbot_core_v19 --replica --runs 10`. 12.3 m: notch, U-bend, dotted and dashed
column, a 245 mm gap, then four loops each driven most of the way round, zig-zag, double step, a dead end with
U-turn, saw-tooth, the long left column and the bottom row with a broken jog to the finish.

| | v18 | v19a | v19b | v19c |
|---|---|---|---|---|
| finished | 0/10 | 0/10 | 0/10 | 0/10 |
| average share of the route | 18% | 19% | 18% | 21% |
| furthest run | 3966 mm (32%) | 4302 mm (35%) | 3569 mm (29%) | **5313 mm (43%)** |
| 245 mm gap | 50% (6) | 43% (7) | **100% (6)** | **100% (6)** |
| notch (first tile) | 70% | 80% | 70% | 80% |
| loops | 50% (2) | 25% (4) | 0% (5) | 38% (8) |

**No variant completes the lab course in simulation.** v19 fixes the long gap that stops v18 there, but every
v19b run that gets to the first loop (lower right, entered from its right stub and driven the long way round)
fails in it; v19c's slower driving gets through it in some runs, and its best run reaches the double step after
three loops (`replica_v19c_furthest_run.mp4`).

## What this means for the real robot
* The tiles you reported as problems - tight turns, zig-zags, square waves - improve a lot with v19b
  (acute 42 -> 80 %, zig-zag 76 -> 96 %, saw-tooth 96 -> 100 %), and most of the gain comes from two pieces that
  are worth taking regardless: **deadband compensation** and **path tracing with measured corner angles**.
* **Loops are the limiting tile** (v18 56 %, v19b 67 %). A course with four loops driven the long way round,
  like the lab course, needs each to succeed in sequence; at ~2/3 per loop that rarely happens. The remaining
  loop failures are mostly acting on an entry/exit marker while still on the loop's curved side, and cutting a
  rounded corner after the entry turn (DESIGN_v19.md, "What is still weak").
* Treat absolute numbers with care: the simulator reproduces your reported problems, but lighting, the exact
  camera mounting and loop geometry are approximations. Use it for comparisons (`--compare`), then confirm the
  winner on the real course.

## Suggested next steps (in order)
1. Run v19 on the real robot with `run_preview` first (motors off) to check the cyan traced path looks right,
   then `spin_test(3.02)` / `drive_test()` to confirm the compensation (expect ~375 mm in 3 s at 0.12).
2. Work on loops in the simulator: `python run_batch.py --core jetbot_core_v19 --scenarios --runs 10` and
   `python run_one.py --core jetbot_core_v19 --scenario loop_chain`. A dedicated loop mode (once a marker turns
   the robot onto a loop, follow the square at reduced speed and take only the marker that matches the planned
   exit side) is the most promising direction.
3. Measure the real loop tiles (side length, corner radius, stub length) and put them in `loop_perimeter()` in
   sim/course.py, so the simulated loops match yours exactly.
