# track_a — v18.14 + camera obstacle stop (saved 2026-12-07)

- `jetbot_core_v18.py` — v18.14: the teammates' v18.13 plus the finish fix (on the red paper it drives
  straight onto the finish area and stops there instead of turning; verified on the robot, run 08:24) and
  English comments. It does NOT have the later changes (v18.18 red AND silver required, layout B fixes
  v18.19-18.22).
- `runner.py`, `obstacle_net.py`, `obstacle_net.npz`, `v18_jetbot.ipynb` — same as track_b: the current runner
  with the camera obstacle stop and the latest trained obstacle model.
  (If the robot's runner has your teammates' ultrasonic code, merge that in; it is not in this runner.)
