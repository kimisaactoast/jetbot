"""Unit tests for robot/obstacle_guard.py. No robot, camera or GPU needed:

    cd notebooks/v22
    python -m pytest tests/test_obstacle_guard.py -v
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "robot"))
import obstacle_guard as og          # noqa: E402

DT = 0.05                            # 20 Hz control loop


class FakeNav(object):
    """Stands in for NavigationCoordinator: records every `now` it is given, drives straight (or spins)."""
    def __init__(self, command=(0.12, 0.12)):
        self.command = command
        self.seen_now = []
        self.stopped = False
        self.active_controller = "NN"
        self.green_turn = type("G", (), {"gate": "votes 1/2"})()
        self.finish_red_seen_at = None

    def step(self, obs, now):
        self.seen_now.append(now)
        return self.command[0], self.command[1], "NN_FOLLOW"


def make(command=(0.12, 0.12), hard=None):
    nav = FakeNav(command)
    filt = og.UltrasonicFilter(median=1)          # median of 1: each reading counts at once (simpler tests)
    return og.ObstacleGuard(nav, ultra=filt, hard_stop=hard), nav, filt


def drive(guard, filt, distances, t0=0.0):
    """One control frame per distance; the sensor reports that distance just before the frame."""
    out, t = [], t0
    for d in distances:
        filt.feed(d, t)
        out.append(guard.step(None, t))
        t += DT
    return out, t


def test_drives_normally_when_clear():
    guard, nav, filt = make()
    out, _ = drive(guard, filt, [1.0] * 5)
    assert all(o[:2] == (0.12, 0.12) for o in out)
    assert guard.state == "CLEAR"


def test_stops_on_first_frame_and_confirms_on_second():
    guard, nav, filt = make()
    out, _ = drive(guard, filt, [1.0, 0.08, 0.08])
    assert out[1][:2] == (0.0, 0.0) and out[1][2].startswith("OBSTACLE_CHECK")
    assert out[2][2].startswith("OBSTACLE_WAIT")
    assert guard.state == "BLOCKED"


def test_single_noisy_reading_costs_one_frame_only():
    guard, nav, filt = make()
    out, _ = drive(guard, filt, [1.0, 0.08, 1.0, 1.0])
    assert out[1][:2] == (0.0, 0.0)
    assert out[2][:2] == (0.12, 0.12) and guard.state == "CLEAR"


def test_median_of_three_ignores_a_spike():
    nav = FakeNav()
    filt = og.UltrasonicFilter(median=3)
    guard = og.ObstacleGuard(nav, ultra=filt)
    out, _ = drive(guard, filt, [1.0, 1.0, 0.03, 1.0, 1.0])       # one 3 cm spike
    assert all(o[:2] == (0.12, 0.12) for o in out)


def test_hysteresis_12cm_keeps_it_stopped():
    guard, nav, filt = make()
    out, _ = drive(guard, filt, [0.08, 0.08] + [0.12] * 40)       # 12 cm: above stop, below release
    assert guard.state == "BLOCKED" and out[-1][:2] == (0.0, 0.0)


def test_release_needs_clear_time():
    guard, nav, filt = make()
    n_clear = int(og.CLEAR_TIME / DT)
    out, _ = drive(guard, filt, [0.08, 0.08] + [0.5] * (n_clear + 2))
    assert out[2 + n_clear - 2][:2] == (0.0, 0.0)                  # still waiting just before 1 s
    assert out[-1][:2] == (0.12, 0.12)                              # drives after 1 s of clear path


def test_inner_clock_is_frozen_while_stopped():
    guard, nav, filt = make()
    drive(guard, filt, [1.0] * 4 + [0.08] * 60 + [0.5] * 30)        # 3 s blocked, then clear
    gaps = np.diff(nav.seen_now)
    assert gaps.max() < 2 * DT + 1e-9, "inner coordinator saw the pause: max gap %.2f s" % gaps.max()


def test_inner_not_stepped_while_stopped():
    guard, nav, filt = make()
    drive(guard, filt, [1.0] * 2)
    n = len(nav.seen_now)
    drive(guard, filt, [0.08] * 20, t0=1.0)
    assert len(nav.seen_now) == n


def test_dead_sensor_is_a_fault_not_a_clear_road():
    guard, nav, filt = make()
    out = [guard.step(None, t) for t in np.arange(0, 1.0, DT)]     # sensor never reports
    assert all(o[:2] == (0.0, 0.0) for o in out)
    assert out[-1][2].startswith("SENSOR_FAULT")


def test_sensor_that_dies_mid_run_stops_the_robot():
    guard, nav, filt = make()
    _, t = drive(guard, filt, [1.0] * 5)
    out = [guard.step(None, t + k * DT) for k in range(10)]          # no new readings
    assert out[-1][2].startswith("SENSOR_FAULT")


def test_planned_stop_disarmed_while_rotating():
    guard, nav, filt = make(command=(-0.15, 0.15))                  # in-place left turn
    out, _ = drive(guard, filt, [1.0, 1.0, 0.08, 0.08, 0.08])       # 8 cm: something beside the track
    assert all(o[:2] == (-0.15, 0.15) for o in out)


def test_hard_stop_works_while_rotating_and_pauses_the_clock():
    guard, nav, filt = make(command=(-0.15, 0.15))
    drive(guard, filt, [1.0] * 3 + [0.03] * 40 + [0.5] * 30)        # 3 cm while spinning
    assert guard.stops == 1
    assert np.diff(nav.seen_now).max() < 2 * DT + 1e-9


def test_hard_stop_latch_from_thread_is_respected():
    hard = og.HardStop()
    hard.armed = True
    guard, nav, filt = make(hard=hard)
    assert hard.update(0.04) is True and hard.latched
    filt.feed(0.5, 0.0)
    assert guard.step(None, 0.0)[:2] == (0.0, 0.0)
    assert hard.update(0.20) is False and not hard.latched          # released beyond 15 cm


def test_hard_stop_not_armed_outside_drive():
    hard = og.HardStop()
    assert hard.update(0.02) is False and not hard.latched


def test_passes_coordinator_attributes_through():
    guard, nav, filt = make()
    assert guard.green_turn.gate == "votes 1/2"
    drive(guard, filt, [1.0])
    assert guard.active_controller == "NN"
    drive(guard, filt, [0.08], t0=1.0)
    assert guard.active_controller == "OBSTACLE"


def test_finished_coordinator_passes_through():
    guard, nav, filt = make()
    nav.stopped = True
    assert guard.step(None, 0.0)[2] == "NN_FOLLOW"


def test_safe_motors_refuse_while_latched():
    calls = []

    class Robot(object):
        def set_motors(self, l, r): calls.append(("set", l, r))
        def stop(self): calls.append(("stop",))

    hard = og.HardStop()
    motors = og.SafeMotors(Robot(), hard)
    assert motors.set(0.1, 0.1) is True
    hard.latched = True
    assert motors.set(0.1, 0.1) is False
    assert calls == [("set", 0.1, 0.1), ("stop",)]


def _synth_frame(box=None, colour=(60, 110, 160)):
    import cv2
    img = np.full((224, 224, 3), 235, np.uint8)
    cv2.line(img, (112, 0), (112, 223), (20, 20, 20), 10)
    if box:
        x, y, w, h = box
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, -1)
    return img


def test_camera_check_sees_a_block_and_ignores_plain_tape():
    og.FLOOR_REF = None
    og.calibrate_floor_frames([_synth_frame()])
    try:
        assert og.detect_obstacle(_synth_frame()) is None
        assert og.detect_obstacle(_synth_frame((92, 110, 40, 30))) is not None
        assert og.detect_obstacle(_synth_frame((0, 120, 30, 30))) is None       # beside the corridor
    finally:
        og.FLOOR_REF = None


# ---------------------------------------------------------------- detour (rule 1.4.6)
class FakeCore(object):
    ROTATION_TIME_360 = 2.4
    SPEED_MM_PER_UNIT = 1000.0
    GREEN_TURN_SPEED = 0.15

    @staticmethod
    def motor_command(c):
        return c


class Obs(object):
    def __init__(self, line):
        self.positions = {"near": 0.0 if line else None, "middle": None, "far": None}


def test_detour_goes_round_and_hands_back():
    og.DETOUR_ENABLED = True
    try:
        nav = FakeNav()
        filt = og.UltrasonicFilter(median=1)
        guard = og.ObstacleGuard(nav, ultra=filt, core=FakeCore)
        t, labels = 0.0, []
        for _ in range(5):                                  # drive normally first
            filt.feed(1.0, t); guard.step(Obs(True), t); t += DT
        n_before = len(nav.seen_now)
        blocked_until = t + og.DETOUR_AFTER + 0.3
        while t < 30.0 and len(nav.seen_now) < n_before + 5:
            filt.feed(0.08 if t < blocked_until else float("inf"), t)
            seek = guard.state == "DETOUR" and guard.leg_kind() == "SEEK"
            out = guard.step(Obs(line=seek or guard.state == "CLEAR"), t)
            labels.append(out[2].split(" ")[0])
            t += DT
        legs = [l for i, l in enumerate(labels) if l.startswith("DETOUR") and (i == 0 or labels[i - 1] != l)]
        assert "DETOUR_TURN_RIGHT" in legs and "DETOUR_STRAIGHT" in legs and "DETOUR_TURN_LEFT" in legs
        assert "DETOUR_SEEK" in legs
        assert guard.detours == 1 and guard.state == "CLEAR"
        assert len(nav.seen_now) >= n_before + 5             # coordinator drives again afterwards
        assert np.diff(nav.seen_now).max() < 2 * DT + 1e-9    # and never saw the time the detour took
    finally:
        og.DETOUR_ENABLED = False


def test_detour_stops_if_something_blocks_it():
    og.DETOUR_ENABLED = True
    try:
        nav = FakeNav()
        filt = og.UltrasonicFilter(median=1)
        guard = og.ObstacleGuard(nav, ultra=filt, core=FakeCore)
        t = 0.0
        while not (guard.state == "DETOUR" and guard.leg_kind() == "STRAIGHT") and t < 10:
            filt.feed(0.08 if t < og.DETOUR_AFTER + 0.2 else float("inf"), t)
            guard.step(Obs(False), t)
            t += DT
        for _ in range(12):                                  # past the settle time, then a wall at 6 cm
            filt.feed(0.06, t)
            out = guard.step(Obs(False), t)
            t += DT
        assert guard.state == "BLOCKED" and out[:2] == (0.0, 0.0)
    finally:
        og.DETOUR_ENABLED = False


def test_no_detour_when_disabled():
    guard, nav, filt = make()
    drive(guard, filt, [0.08] * 200)
    assert guard.state == "BLOCKED" and guard.detours == 0
