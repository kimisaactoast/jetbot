# JetBot line follower — v18 folder

Everything for v18 in one place: the algorithm, the notebook that runs it, the recording and replay tools,
and every recorded run.

| File | What it is |
|---|---|
| `v18_jetbot.ipynb` | the notebook: setup → load + self-test → preview → drive and record → replay check → cleanup |
| `jetbot_core_v18.py` | **the algorithm**: every parameter, perception, controllers. This is the file you tune. |
| `runner.py` | camera, live preview, control loop, recording, annotated video, calibration tests |
| `selftest.py` | synthetic perception tests (18 cases) |
| `replay.py` | replays recorded runs through the current algorithm |
| `runs/` | recorded runs: `run_<date>_<time>/` with frames, `log.csv`, `note.txt`, `annotated.mp4`, plus a `.zip` |

## Install

Copy the whole `v18` folder next to your other notebooks (e.g. `/workspace/jetbot-project/notebooks/v18/`)
and open `v18_jetbot.ipynb` from inside it. Python looks for `runner.py` / `jetbot_core_v18.py` in the
notebook's folder, so keep them together. Nothing outside this folder is needed.

## The test loop

1. **Cell 1** once per kernel (robot, camera, preview).
2. Edit `jetbot_core_v18.py` (in Jupyter: open it from the file browser) and save.
3. **Cell 2**: reloads the algorithm and runs the self-test. It must say `18/18 passed`.
4. Optional, **cell 5**: replay your recorded runs. What would the change decide where a run failed, and do the
   good runs stay the same?
5. **Cell 4**: drive and record, with a note saying what you are testing.
6. Watch `runs/run_<...>/annotated.mp4`; send `runs/run_<...>.zip` (plus a phone video if you have one).

Stopping a cell with ■ is safe: the motors stop and the recording is still saved.

## Recorded runs

`log.csv` has one row per decision: `i` (frame number = `<i>.jpg`), `t` (s), `proc_ms`, `owner`, `state`,
`marker`, `gate`, `green_state`, `green_dir`, the band positions `near`/`middle`/`far` (−1 left … +1 right),
`junction_y`, and the wheel commands `left`/`right`.

`annotated.mp4` shows the camera with the three bands (blue), the detected line points (magenta), the state,
the wheel commands and the marker.

Older recordings (`run_HHMMSS` folders from the pasted recorder cell) work with `replay.py` too: move them into
`runs/`.

## Replay on a laptop

You need Python 3 with `opencv-python` and `numpy`. Copy the folder (or just the `.py` files plus the run
folders), then:

```
python replay.py --all                                     # every run in runs/
python replay.py runs/run_20261206_082543 --frames 720 760 # one run, frames 720-760 in detail
python selftest.py
```

Replay feeds the recorded frames to the algorithm with the recorded timestamps. Up to the first real
difference it reproduces the robot exactly. After that the robot would have driven differently, so the
later frames no longer match what it would have seen.

## Copying runs to a Mac

Easiest: right-click the zip in the Jupyter file browser and choose Download. Or with scp (on the Mac; quote
the path):

```
ssh jetbot@<ip> 'find / -name "run_*.zip" 2>/dev/null'     # where the folder is outside the container
scp "jetbot@<ip>:<that folder>/run_*.zip" ~/Downloads/
```

## Version history

**18.14** (from recorded runs, December 2026). Details are at the top of `jetbot_core_v18.py`.

| Problem | Cause | Change | Knob |
|---|---|---|---|
| Attempt 1: at a junction approached at an angle, the robot drove ~10 cm past it, then spun ~180° | crossbar tracking lost during the advance; it only ended when another stroke came along | advance ends after 0.8 s at most (normal: 0.44–0.66 s) | `GREEN_ADVANCE_MAX_TIME` |
| Attempts 2 and 4: "line" at +0.66 with no line in view; pushed into the course edge for 13 s | the wheel guard in the bottom-right corner of the image is dark | chassis areas are ignored by the steering bands (not by junction / marker logic) | `CHASSIS_BOXES` |
| Run 07:58: turned left on the red paper, then "turn timed out" | the line ends at the red; the robot searched for it, and turning wiped the red memory | on the red: drive straight until the foil is confirmed, or 0.6 s after the red leaves the view | `FINISH_PAST_RED_TIME`, `FINISH_APPROACH_TIMEOUT` (v18.14) |
| Attempts 19–20: green markers missed (18.10 runs) | 19: v18.9's earlier chain window counted the marker being turned at; its LEFT vote tied with the next RIGHT. 20: a one-off 0.46 s loop stall mid-pivot over-rotated the robot | chain window back to 60 %, plus opposite-direction markers remembered for the whole turn; contradicted carried votes dropped; motor watchdog in runner.py | `GREEN_CHAIN_START`, `MOTOR_WATCHDOG` |
| Attempt 16: stopped at the crossroads before the finish | red paper visible ahead/to the side, then a glare patch read as foil | red only counts once its lower edge reaches the bottom of the view (robot driving onto it) | `FINISH_RED_NEAR_Y` |
| Attempt 18: after the chained turns into the 3rd loop, turned right off the loop | the left corner passed under the camera and the near band jumped from the far left (-0.95) to the loop's other side (+0.80) | a near-band jump of more than half the image while following = line lost; search toward the side it was last on | `NEAR_JUMP_MAX` |
| Attempt 15: missed the RIGHT marker of the left-right pair before the 3rd loop | 18.8 ends turns earlier, so fewer frames of the next marker were seen during the turn, and the cooldown after the turn ignored it | chain votes are kept after the turn (no cooldown) and collected from 45 % of the turn | `GREEN_CHAIN_START` |
| Attempts 13–14: slightly late right turn at the T before the dashed lines | the crossbar jumped 0.73 → 0.88 in one frame near the image bottom, tracking was lost and the advance ran to the 0.55 s cap | once the crossbar is low, the nearest stroke below is accepted | `JUNCTION_TRACK_STEP_MAX`, `JUNCTION_FAST_Y` |
| Attempt 12: every green turn over-rotated a little; before the 4th loop it spun ~200° | the turn-end checks react ~0.15 s late (camera lag, robot still rotating); and a new line already on the turning side when the turn began was never registered, so its crossing was ignored | end checks use near/middle predicted 0.15 s ahead; the line's side is also tracked during the ramp | `GREEN_EXIT_LEAD` |
| Attempt 12: drifts left while crossing gaps | the gap was driven with the steering saved just before it, which was slightly left | fixed trim during the gap | `GAP_TRIM` |
| Attempt 10: after the loop, U-turn at the crossroads | the marker there is past the junction, but a fisheye-tilted stroke and the approach line itself were taken for "its crossbar", so it read as RIGHT; the right turn then chained into a left | crossbar must be above the marker at the approach line too; the look-ahead ignores the ray on the line side | `crossbar_above()`, `crossbar_ahead_of_marker()` |
| Attempt 8: right after the gap, stopped as "finished" while turning right at the first marker | mid-turn, the red finish tape ahead swept through the view and a glare patch looked like foil | the finish check is skipped while the robot is pivoting | `rotating()` |
| Attempt 9: overshoot at every corner of the square-wave section | the pivot started only once the corner was already under the camera | pivot starts when the middle band is on the new stroke (≥ 0.65) and the near band leans the same way (≥ 0.15) for 2 frames; ~4 frames (~2 cm) earlier | `LINE_TURN_EARLY_NEAR_MIN`, `LINE_TURN_EARLY_MIDDLE_MIN`, `LINE_TURN_EARLY_FRAMES` |
| Attempt 7: after the zig-zag, turned right at a LEFT marker | approached at a steep angle: the crossbar looked ~45° tilted and wasn't found above the marker, so the marker was ignored, then misread against another line | a marker also counts when tape is directly ahead of it along the approach line (any tilt) | `GREEN_AHEAD_SEARCH` |
| Attempt 6: overshoot before turning out of a loop into the zig-zag, and at the chained markers | the loop's curved sides give extra crossbar strokes; the advance tracked the wrong one and drove to the 0.8 s cap | cap lowered to 0.55 s (good advances: 0.36–0.70 s, most ~0.45 s) | `GREEN_ADVANCE_MAX_TIME` |
| Attempts 3 and 5: after the square wave, a right green turn became a U-turn | approached at an angle, the new line crossed the centre after ~50°, before the minimum turn time, so the crossing was ignored | a crossing may end the turn after ~0.13 s (the "centred" check keeps the longer minimum) | `GREEN_CROSS_MIN_TIME` |
| Attempt 4: after the chained turns, drove straight off the loop | middle/far bands jumped to the other side of the loop, and averaging cancelled the left turn | middle/far take the blob closest to the line below; near stays on its line while plainly following | — |

Earlier versions (from the v18 notebook):

| Problem | Cause | Change | Knob |
|---|---|---|---|
| v18: a green turn sometimes keeps rotating (into a U-turn) | The turn ended only when the line was centred in near **and** middle for 3 frames. If the axle isn't exactly over the junction, the line sweeps through the view diagonally and never meets both limits, so the robot spins past it. | The turn also ends when the new line, first seen ahead on the turning side, crosses the centre (2 frames). A line seen well past the centre resets this, so stray strokes can't end a U-turn early. | `GREEN_AHEAD_MIN`, `GREEN_CROSS_TOL`, `GREEN_CROSS_FRAMES` |
| v17: second junction right after a green turn is not taken | Its marker is only visible while the first turn is still running, and votes were ignored during turns. By the time the turn and cooldown ended, the marker was under the robot. | Valid markers seen in the second half of a turn are remembered. If 2 agree when the turn ends, the next maneuver starts immediately, with no cooldown. | `GREEN_CHAIN_START`, `JUNCTION_REACQUIRE` |
| v16: marker approached at an angle (e.g. off a zig-zag) reads `CENTER` or the wrong side | The crossbar looks diagonal in the image, so the row test found no crossbar. Left/right was judged against the near→far band points, which jump onto the branch. | Crossbars are also searched on the mask rotated by ±15°/±30°. Left/right is judged against the approach line traced up from the bottom to the marker's height. A dead-end pair is judged together even if one marker reaches the zone first. | `JUNCTION_ANGLES`, `GREEN_TRACE_*` |
| v15: green marker right after a turn (green or sharp black) is seen but not acted on | A marker only counted if the **lowest** horizontal stroke in view was above it. Right after a turn, the line just left lies across the bottom of the image, so it was the lowest stroke and every marker was rejected (`marker=CENTER`). | Each marker is matched to the **nearest crossbar above it**. The advance then follows that crossbar, so the old line can't trigger an early turn. | `GREEN_JUNCTION_MAX_GAP` |
| v15: finish stops too early | Red then silver anywhere in the lower half of the image stopped the robot. | The robot stops only when the foil's lowest edge reaches the near band. An optional roll time is available after that. | `FINISH_STOP_Y`, `FINISH_ROLL_TIME` |
| v14: back-to-back markers missed | 0.4 s blind cooldown plus a 3-of-5 frame vote | 2 votes within 0.30 s; cooldown 0.15 s | `GREEN_VOTES_NEEDED`, `GREEN_COOLDOWN` |
| v14: advance overshoots | 0.12 s extra straight driving, then forward roll in the turn ramp | Extra driving 0.04 s | `GREEN_POST_JUNCTION_TIME` |

## Camera obstacle stop (obstacle_net.py)

    runner.setup()
    core = runner.load_core()
    runner.load_obstacles()          # once per kernel, after setup(); prints Hz and ms per frame
    runner.drive(60, record=True, note="obstacle test 1")
    runner.drive(60, obstacle_stop=False)   # line following only, detector ignored

The detector (ResNet-18, weights in obstacle_net.npz) runs in its own thread on the newest frame, about
6-7 times a second (PERIOD in obstacle_net.py). After 3 results in a row above the threshold (0.35) the robot
stands still (state OBSTACLE_STOP); after 4 results in a row below it, it drives on where it stopped. log.csv gets two columns: obst_p (probability) and obst (1 while
stopped for an obstacle). If the detector stops producing results for 1 s, the robot also stops.
