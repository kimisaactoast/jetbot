# JetBot line follower v22: learned steering — design notes

v22 = v21 + a small convolutional network that does the steering. The hand-written line tracing, corner
approach, jog, gap and line-lost code is no longer used (it is still in the file, and runs again with
`NN_STEERING = False`). Green-marker *detection*, double-marker U-turns and the finish check stay rule-based.

Files: `jetbot_core_v22.py` (controller), `steer_net.py` (network definition), `steer_net_weights.npz`
(trained weights, plain numpy so any PyTorch version can load them), `tools/gen_nn_data.py`,
`tools/train_nn.py`, robot notebook `robot/v22_jetbot.ipynb`.

## 1. What the network does

* **Input:**
  * the camera frame (224×224 BGR) resized to 112×112;
  * a **turn command**: NONE, LEFT or RIGHT.
* **Output:** where the route goes next, as 5 points 40, 80, 120, 160 and 200 mm further along the route.
  Each point is (forward, left) in mm from the wheel axle.
* **Steering:**
  * pure pursuit toward the 120 mm point, curvature k = 2·left / (forward² + left²);
  * speed reduced on tight curvature, as in v19–v21;
  * if that point is more than 45° off the heading, v21's counter-rotating turn is used (outer wheel 0.12,
    inner wheel −60%). This also covers dead ends: the point lands behind the robot and it spins round.

Predicting route *points* rather than a steering value is deliberate. The label is pure geometry (no
choice of controller gains baked in), the 5 points show the robot what is coming, and the same output works
whatever the robot's speed or motor calibration.

### Architecture

| Stage | Layers | Output size |
|---|---|---|
| Convolutions | 5 conv layers (5×5 s2, then 3×3 s2, s2, s2, s1) with BatchNorm and ReLU | 24 → 32 → 48 → 64 → 64 channels |
| Image features | FC layer | 128 values |
| Command | learned embedding | 32 values |
| Head | concat(128 + 32) → FC 128 → 10 outputs | 5 points × (forward, left) |

The network has 0.49 M parameters. It takes ~10–20 ms on a laptop CPU and should take a few ms on the
Nano's GPU in half precision.

## 2. Why the turn command is needed

The first version saw only the image:

* 41/144 finished, against v21's 30;
* junctions dropped to 82% (v21: 91%).

The reason: a green marker sits just before its junction. With the camera as low as it can go, the
nearest ~60–100 mm of floor is hidden under the chassis, so **the marker is out of view by the time the robot
reaches the crossbar**. A network that sees one frame at a time cannot remember it.

The fix is the standard one, command-conditional imitation learning. The rule-based marker detector
(unchanged since v18) **latches** the direction it sees and passes it to the network:

* the command is held until the robot has turned 60° (`NN_CMD_DONE_DEG`) or driven 300 mm
  (`NN_CMD_HOLD_MM`) past the last sighting;
* double markers (U-turn) are rare in the training data, so the old rule-based green controller still
  handles those, and only those (`green_turn.allowed = {"BOTH"}`).

## 3. Training data (`tools/gen_nn_data.py`)

Frames come from the simulator's renderer: the same fitted fisheye camera, chassis occlusion, lighting,
glare and noise randomisation as the benchmark.

**Held out:** the benchmark courses (0–29), the hand-built scenarios and the lab replica are never used for
training.

* **Courses:** 400 random courses (seeds 1000–1399), 100 frames each = 40,000 training frames.
  Validation: 4,000 frames from 40 other courses.
* **Poses:**
  * a random point along the reference route;
  * shifted sideways by N(0, 18 mm), clipped to ±60 mm;
  * heading off by N(0, 10°), or uniform ±45° for a quarter of the frames (just after a turn, mid-corner).
  * Motion blur is added on 30% of frames.
* **Labels:** the reference route 40–200 mm further along, transformed into the robot frame. These labels
  sit exactly on the tape through curves, loop corners and dead ends (checked visually).
* **Turn command labels:**
  * every green marker is matched to the route pass it applies to: the marker is beside the route and the
    route turns to the marker's side within 160 mm (passes where it sits behind the junction are ignored);
  * the command is on from ~220–380 mm before the junction to ~60–180 mm after it, randomised to match the
    robot's latch timing;
  * it is dropped in 10% of frames, so the network still reads markers itself;
  * junction approaches are oversampled (40% of frames), because they are rare otherwise.

## 4. Training (`tools/train_nn.py`)

* **Loss and optimiser:** smooth-L1 loss on the points (in 100 mm units), AdamW with a one-cycle learning
  rate, 12 epochs.
* **Augmentation:** colour and brightness gain, offset and noise.
* **Time:** ~22 min on 2 CPU cores.

| Aim point (mm along the route) | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|
| Validation error, all frames (mm) | 7 | 8 | 11 | 14 | 18 |
| Validation error, frames with a turn command (mm) | 6 | 7 | 9 | 11 | 15 |

## 5. Things to check on the real robot

* **Sim-to-real gap.** The network has only seen simulated frames. The simulator's camera was fitted to your
  real frame and its look is randomised widely, but this is the biggest unknown. Section 4 of the notebook
  prints the predictions with the motors off: on a straight line, `left` should be near 0, and on a curve
  it should grow in the curve's direction.
* **If it is worse than v21 on the real course**, record real frames (notebook section 5a) during good
  runs. Each frame can be labelled with where the robot actually went (wheel odometry), and the network
  fine-tuned on a mix of real and simulated frames.
* **Inference time on the Nano.** It should be under ~10 ms on the GPU. The simulator showed that 45 ms of
  processing per frame costs almost nothing, so even CPU inference would probably be acceptable.

## 6. What is still weak

* **Loops: 83% of loop tiles passed.** These are 52 of the 83 remaining benchmark failures, and the cause
  of most replica failures, in the upper-left loop (2,3).
* **Acute corners (90%) and the finish tile.** Some runs leave the route on the finish tile, before the red
  band is confirmed.
* **Next step: DAgger.** Run v22 in the simulator, record the poses it actually visits (including its
  mistakes), label them with the reference route and retrain. This targets exactly the situations the
  current data misses.
