# track_a — v18.14-d + camera obstacle stop (saved 2026-12-09)

- `jetbot_core_v18.py` — VERSION "18.14-d": the teammates' v18.13 + the v18.14 finish fix (drives straight
  onto the red/silver finish and stops there; verified run 08:24) + English comments, plus:
  - dashed section with side dashes: "dash mode" follows the general path of the dashes with gentle
    steering (error capped at 0.12) and no pivots; where the tape under the robot ends it drives straight
    on (gap logic). From v18.20, softened.
  - gap approach judged on near/middle only, GAP_ALIGNMENT 0.35 (from v18.19).
  - loop corner: a green marker can no longer interrupt a corner pivot half-way (from v18.21).
  - finish needs red AND silver (from v18.18); red alone is forgotten and the robot follows on.
  - square-wave corner pivot (from v18.22).
  - (18.14-d) zig-zag / rectangle-block pivot exit: a pivot also ends once the near band is roughly
    centred (|near| < 0.30) while the middle band already sees the next bend on the side opposite the
    turn. Before, the pivot waited for the middle band to centre, which never happens when the next bend
    is already in view, so it over-rotated and timed out (runs 14:57 and 14:59 zig-zag, 15:03 rectangle).
  Not included: v18.19 green-turn exit fix (layout B U-turn spin).
- `runner.py`, `obstacle_net.py` (10 results/s, stop after 2), `obstacle_net.npz` (model with white objects),
  `v18_jetbot.ipynb` — same as track_b.
  (If the robot's runner has your teammates' ultrasonic code, merge that in; it is not in this runner.)
