# Obstacle guard for v24 (Loubna)

v22–v24 (learned steering) have no obstacle handling. `robot/obstacle_guard.py` wraps the
NavigationCoordinator, so `jetbot_core_v24.py` is untouched.

* Ultrasonic stop at 10 cm on the first frame, confirmed on the second; release beyond 15 cm after 1 s clear.
* Hard stop at 5 cm from the sensor thread, also while turning.
* No reading for 0.25 s = SENSOR_FAULT (stop).
* While stopped the coordinator is not stepped and its clock is frozen, so its odometry and turn latch
  don't count the wait as driving.
* Optional: camera check (`og.CAMERA_ENABLED`) and detour round the block (`og.DETOUR_ENABLED`, experimental).

## Files
| file | what |
|---|---|
| robot/obstacle_guard.py | the guard (Python 3.6, runs on the JetBot) |
| robot/v24_obstacle_jetbot.ipynb | v24 notebook + sensor thread + guard + obstacle tests T1–T8 |
| tests/test_obstacle_guard.py | 21 unit tests, no robot needed |
| sim/obstacle.py, sim/simulate.py (small patch), run_obstacle_batch.py, run_one.py, scenarios.py | obstacle simulation |

## Test on the laptop
```
cd notebooks/v22
python -m pytest tests/test_obstacle_guard.py -v                                  # 21 passed
python run_obstacle_batch.py --core jetbot_core_v24 --courses 4 --modes none,guard  # needs torch
```
(copy robot/jetbot_core_v24.py into notebooks/v22/ first for the simulator)

## Test on the robot
Copy into the JetBot's notebook folder: obstacle_guard.py, v24_obstacle_jetbot.ipynb, jetbot_core_v24.py,
steer_net.py, steer_net_weights.npz, safety.py. Open the notebook, run 1 → 2 → 2b (`watch_sensor()`), 5 (preview),
then the tests in 5c.

## Simulation results (v24, calibrated robot model)
| box | none | naive stop | guard |
|---|---|---|---|
| on a straight (21 runs) | 100% collision | 100% passed | 100% passed, stops ~80 mm short |
| pops up 15 cm ahead as a green marker is read (48 runs) | 35% collision | 15% collision | 17% collision |
The pop-up collisions are the front corner sweeping a box beside the robot during a pivot: outside the
HC-SR04's ±15° beam, so no logic on one forward sensor can see it.
Detour (box never removed): about 1 in 3 succeed; timed turns and the ±8% motor mismatch leave it off the line.
