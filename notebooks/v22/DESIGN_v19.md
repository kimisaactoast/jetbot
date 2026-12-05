# v19 design: what changed from v18 and why

v19 keeps v18's perception for green markers, junction strokes and the finish bands, and its green-marker
state machine (vote -> advance -> turn, chaining). It changes four things.
Every change came from a failure seen in the simulator; the numbers are in RESULTS.md.

## 1. Motor deadband compensation (`motor_command`)
**Problem.** Calibration showed the wheels stop below a command of 0.08 and need 0.08 to start, while 0.12
drives at 125 mm/s. Speed is therefore `3125 * (c - 0.08)` mm/s, not proportional to `c`. Consequences in v18:
* a steering correction of ±0.02 around 0.12 gives wheel speeds of 62 vs 187 mm/s: a 3:1 ratio, a hard turn;
* the black-line pivot's inner wheel at -0.09 barely moves, so pivots and searches turn ~30 % less than the
  timeouts derived from `ROTATION_TIME_360` assume (pivots stop at ~128 deg instead of ~180, searches at ~86 deg);
* during a 245 mm gap, v18's held correction of 0.015 curves the robot by ~70 deg.

**Fix.** All controllers keep producing linear "speed units"; one function maps them to motor commands:
`c -> sign(c) * (0.08 + |c| / 3)` (zero stays zero). Wheel speed is then proportional to the controller's
value (0.12 -> 125 mm/s, 0.06 -> 62 mm/s, 0.02 -> 21 mm/s), so small corrections are small, in-place turns
are in place, and turn angles can be predicted from time. This is the classic embedded-systems remedy for
actuator deadband (inverse nonlinearity in front of the plant).
`ROTATION_TIME_360` becomes 3.02 s at 0.15 in compensated units (measure it with the v19 `spin_test`).

## 2. Path tracing instead of band centroids (`trace_path`)
**Problem.** v18 summarises the image as three centroids (near/middle/far bands, 73-170 mm ahead). A side
branch, a neighbouring tile's tape, or a corner leg pulls a centroid; and nothing says *where the line goes*.

**Fix.** Follow the tape the robot stands on, row by row, from just above the chassis (row 0.90, ~69 mm)
up to row 0.12 (~330 mm ahead: twice v18's look-ahead):
* each row's tape run must **touch** the previous row's run (connected tape only, so other tiles' tape and
  gaps are excluded);
* at a junction the run closest to **straight on** wins; where a branch flares into the line, the line's
  undisturbed edge is kept (so T-junction branches never pull the robot);
* the start is chosen among the 3 nearest pieces of tape by "longest traced line" (so the line the robot
  has just turned off is not picked up again);
* tiny holes (glare sparkles) are filled and 1-2 px dark lines (tile seams) removed first (morphology).

The result (`Path`) says: the traced centre line; whether it continues to the top of the view; and if it
ends, **what is at the end**, using the connected tape beside the end:
* tape leaving to one side, reaching > 2.5 tape widths -> a **corner**, with its side and its **angle**
  measured on the floor (`GROUND_X/GROUND_Y`: image -> floor table from the camera model fitted to your
  real frame);
* tape on both sides -> a T (handled by green markers);
* nothing beside the end, maybe tape further on the same line -> a **gap**.

## 3. Line following = pure pursuit + manoeuvres (`PathFollower`)
* **Following:** pure pursuit on the traced line in floor coordinates (mm): curvature = 2·lateral/distance²,
  blended between a near point (~95 mm) and a far point (~155 mm); speed reduced with curvature. Converted to
  wheel speeds with the calibrated track (150 mm).
* **Corner:** when the line is a straight run into a vertex with a leg to one side: drive to the vertex
  (distance from the floor table, the last ~100 mm dead-reckoned because the chassis hides the image bottom),
  turn in place by the **measured angle** (fast, then slow; accepted only within ±20 deg of it, so the line we
  came from is never taken), then follow. Works for 90 deg, chamfered and acute (> 90 deg) corners.
* **Jog (square wave / zig-zag):** if the corner's leg is shorter than ~110 mm and turns again, the second
  corner will be under the robot (blind) after the first turn. The whole jog is measured beforehand: turn 1
  by its angle, drive the leg length, turn 2 by its angle - open loop, made possible by the linear motors.
* **Gap:** line ended straight with nothing beside it -> drive straight (no held correction), accept the line
  again only near the centre (not tape at the image edge). A broad one-sided stroke appearing early in a
  "gap" means the line actually turned: turn that way.
* **Line lost after a corner was seen:** turn towards it by its measured angle (never 180 deg back).

## 4. Green-marker changes (v18 state machine, v19 measurements)
* **Advance by distance:** the crossbar's distance comes from the floor table; v18 turned ~60 mm before the
  junction once the pivot was really in place (the old timing hid this). Distances closer than 85 mm are
  biased by the chassis hiding half the crossbar, so the last part is dead-reckoned.
* **Advance steering:** pure pursuit on the traced line (it runs straight through the junction) instead of a
  ±0.02 clamp, so the robot reaches the junction square to it.
* **Angle-aware turns:** a green turn ends between 65 and 115 deg (U-turn 155-205 deg), as soon as the traced
  line starts under the robot; it can no longer swing onto the next loop's side (v18 turned 128 deg on short
  links).
* **When markers count:** not during a corner manoeuvre (a corner is never a marked junction), and only when
  the line into the marker is a straight run (on a curve the marker belongs to a junction round the bend).
  A marker seen late in a turn chains the next junction after one sighting (was two).

## Simulator fixes made along the way (affect all results)
* The physical robot is calibrated from your measurements, independent of the algorithm's parameters.
* The finish-next-to-route false stop is reported as WRONG_FINISH. v19d's attempted fix (own line must run
  into the red band) had no effect, because red tape is dark enough to count as line in the black mask.

## What is still weak
Loop tiles (~2/3 pass): the rounded square with stubs only ~37 mm long, bulging sides and markers 75-150 mm
apart is at the limit of what this camera (blind below ~65 mm, sees ~180 mm at row 0.3) and a 21 fps loop can
resolve. The remaining failures are mostly taking an exit/entry marker in the wrong context. See RESULTS.md.
