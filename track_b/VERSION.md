# track_b — v18.22 + camera obstacle stop (saved 2026-12-07)

Version that ran layout B well on 2026-12-07 (run 17:06 and later).

- `jetbot_core_v18.py` — v18.22 (line following, green markers, gaps, finish = red AND silver, decoy dashes,
  loop-corner / green fix, square-wave corner pivot). Change list at the top of the file.
- `runner.py` — control loop, single preview image, background frame saving, zip-only recording,
  camera obstacle stop (`load_obstacles()`, `obstacle_stop=`).
- `obstacle_net.py` + `obstacle_net.npz` — obstacle classifier (ResNet-18, fine-tuned on 16 real obstacle
  runs + synthetic obstacles; threshold 0.35, ~6-7 results/s).
- `v18_jetbot.ipynb` — notebook: setup, load core, camera check, obstacle detector, drive.
