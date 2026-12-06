"""obstacle_guard.py - obstacle safety layer that wraps ANY JetBot NavigationCoordinator (v20, v22, v23, v24).

    nav = ObstacleGuard(NavigationCoordinator(), ultra=ULTRA_FILTER, hard_stop=HARD_STOP)
    left, right, state = nav.step(obs, now)       # same call as before; everything else is passed through

Why a wrapper instead of editing the coordinator:
  * v22-v24 (learned steering) have NO obstacle handling at all; v20 had it built into its coordinator.
    Wrapping keeps jetbot_core_vNN.py untouched, so the simulator and the robot still run the same file.
  * One class, used unchanged on the robot (real HC-SR04 thread) and in the simulator (simulated sensor).

What it does, highest priority first:
  1. Sensor fault: no valid ultrasonic reading for US_MAX_AGE s  -> stop ("a dead sensor is not a clear road").
  2. Hard stop latched by the sensor thread (< US_HARD_M)        -> stop, ALWAYS, also while rotating.
  3. Planned stop: ultrasonic < US_STOP_M, or (optional) camera  -> stop on the FIRST frame, confirm on the
     second, then wait until the path has been clear for CLEAR_TIME s (ultrasonic beyond US_RELEASE_M).
     Only armed while driving forward: an in-place rotation sweeps the sensor past things beside the track.
  While stopped, the inner coordinator is NOT stepped and its clock is FROZEN (it gets now - paused_total).
  This matters for v22-v24: their odometry integrates last_command * dt (turn-command latch, floor memory,
  green advance distance). A naive stop that keeps calling nav.step() and zeroes the motors afterwards makes
  the robot believe it kept moving the whole time it was stopped.

Fixes over v20's obstacle layer (see DESIGN_obstacle_guard.md):
  * a hard stop during a rotation now pauses the clock too (v20: wheels froze, timers ran -> "turn timed out");
  * the ultrasonic stays armed near the finish (only the camera check is disarmed there);
  * a missing sensor is reported as SENSOR_FAULT in the state, not as a silent OBSTACLE_WAIT;
  * "rotating" is read from the wheel commands (opposite signs), so it works with any coordinator.

Python 3.6 compatible (JetBot image): no dataclasses, no newer syntax.
"""
from __future__ import print_function

import threading
import time
from collections import deque

import numpy as np

# ---------------------------------------------------------------- parameters
US_STOP_M = 0.10        # planned stop below this (metres)
US_RELEASE_M = 0.15     # counts as clear only beyond this (hysteresis: 10 cm stop, 15 cm release)
US_HARD_M = 0.05        # sensor-thread hard stop below this
US_MAX_AGE = 0.25       # s without a valid reading -> SENSOR_FAULT (stop)
US_MEDIAN = 3           # median of the last N valid readings (removes single spikes)
US_PERIOD = 1.0 / 15.0  # one ping per ~66 ms (faster pings read late echoes as near objects)
US_TRIG_PIN = 31        # Jetson header, BOARD numbering
US_ECHO_PIN = 33
CONFIRM_FRAMES = 2      # frames in a row before BLOCKED (the motors already stop on the first one)
CLEAR_TIME = 1.0        # path must stay clear this long before driving on
ROTATE_MIN_CMD = 0.01   # wheels with opposite signs, both above this = in-place rotation (sensor disarmed)
CAMERA_ENABLED = False  # camera obstacle check (detect_obstacle below): test in preview before enabling

# detour (rule 1.4.6: "a robot is expected to navigate around obstacles"). Off by default: turn it on after
# test T8 in the notebook. No wheel encoders, so turns and straights are timed from the calibrated
# ROTATION_TIME_360 and SPEED_MM_PER_UNIT of the loaded jetbot_core.
DETOUR_ENABLED = False
DETOUR_AFTER = 2.0      # s blocked before going round (a person may still lift the box)
DETOUR_SIDE = "RIGHT"   # side to pass on; "LEFT" mirrors everything
DETOUR_OUT_MM = 260.0   # sideways offset from the line: robot half width 65 + block half width + ~70 mm for turn error
DETOUR_PAST_MM = 480.0  # forward leg: past the block far enough that the final pivot cannot clip it
DETOUR_SEEK_MM = 400.0  # give up looking for the line after this far back toward it
DETOUR_LINE_AHEAD_MM = 110.0   # line first seen in the near band ~this far ahead of the axle: drive on, then turn
DETOUR_SPEED = 0.10     # compensated speed units
DETOUR_SETTLE = 0.25    # s standstill between legs (less wheel slip at the start of each leg)
DETOUR_ALIGN_MIN = 0.6  # last turn: check the camera only after this fraction of a timed 90 deg turn ...
DETOUR_ALIGN_MAX = 1.6  # ... and give up (hand over anyway) after this fraction
DETOUR_ALIGN_TOL = 0.25 # line counts as lined up: near and middle within this of centre ...
DETOUR_ALIGN_SKEW = 0.12  # ... and within this of each other (line roughly vertical in the image)


# ---------------------------------------------------------------- ultrasonic filter (thread-safe)
class UltrasonicFilter(object):
    """Holds the median of the last US_MEDIAN valid readings and when the newest one arrived.

    feed(d, t): d in metres, float('inf') = nothing in range, None = no echo (ignored, so it ages out).
    reading(now) -> (distance or None, age in s)."""
    def __init__(self, median=US_MEDIAN):
        self.window = deque(maxlen=median)
        self.d = None
        self.t = None
        self.lock = threading.Lock()
        self.bad = 0                       # readings that returned None (for the log / debugging)

    def feed(self, d, t):
        with self.lock:
            if d is None:
                self.bad += 1
                return
            self.window.append(float(d))
            self.d = sorted(self.window)[len(self.window) // 2]
            self.t = t

    def reading(self, now):
        with self.lock:
            if self.t is None:
                return None, float("inf")
            return self.d, max(0.0, now - self.t)


# ---------------------------------------------------------------- hard stop latch (sensor thread side)
class HardStop(object):
    """Latched by the sensor thread below US_HARD_M, released above US_RELEASE_M. While latched, SafeMotors
    refuses to move the wheels, whatever the main loop asks."""
    def __init__(self):
        self.latched = False
        self.armed = False                 # True only while run(drive=True) is running
        self.count = 0                     # how many times it fired (for the report)

    def update(self, d):
        """Returns True when it has just latched (the caller must stop the motors)."""
        if not self.armed or d is None:
            return False
        if not self.latched and d < US_HARD_M:
            self.latched = True
            self.count += 1
            return True
        if self.latched and d > US_RELEASE_M:
            self.latched = False
        return False


class SafeMotors(object):
    """The ONLY way the drive loop should move the wheels: one writer at a time, refuses while latched."""
    def __init__(self, robot, hard_stop):
        self.robot, self.hard = robot, hard_stop
        self.lock = threading.Lock()

    def set(self, left, right):
        with self.lock:
            if self.hard.latched:
                self.robot.stop()
                return False
            self.robot.set_motors(left, right)
            return True

    def stop(self):
        with self.lock:
            self.robot.stop()


class UltrasonicThread(threading.Thread):
    """Robot only: pings the HC-SR04 at US_PERIOD, feeds the filter, runs the hard stop.
    Independent of the camera loop, so it still stops the robot if perception stalls."""
    def __init__(self, sensor, filt, hard_stop, motors):
        threading.Thread.__init__(self)
        self.daemon = True
        self.sensor, self.filt, self.hard, self.motors = sensor, filt, hard_stop, motors
        self.running = True

    def run(self):
        while self.running:
            t0 = time.monotonic()
            try:
                d = self.sensor.read()
            except Exception:              # a GPIO hiccup must not kill the thread (fault shows as stale data)
                d = None
            self.filt.feed(d, time.monotonic())
            dist, _ = self.filt.reading(time.monotonic())
            if self.hard.update(dist):
                self.motors.stop()
            time.sleep(max(0.0, US_PERIOD - (time.monotonic() - t0)))


def start_ultrasonic(robot, trig=US_TRIG_PIN, echo=US_ECHO_PIN):
    """Robot only. Returns (filter, hard_stop, safe_motors, thread). Needs safety.py next to the notebook."""
    from safety import HCSR04Source
    filt, hard = UltrasonicFilter(), HardStop()
    motors = SafeMotors(robot, hard)
    thread = UltrasonicThread(HCSR04Source(trig, echo), filt, hard, motors)
    thread.start()
    return filt, hard, motors, thread


# ---------------------------------------------------------------- the guard
class ObstacleGuard(object):
    """Wraps a NavigationCoordinator. step(obs, now) -> (left, right, state), like the coordinator.

    States: CLEAR (inner coordinator drives), CHECK (stopped, confirming), BLOCKED (stopped, waiting for
    CLEAR_TIME of clear path), SENSOR_FAULT (stopped, no fresh ultrasonic data)."""
    def __init__(self, nav, ultra=None, hard_stop=None, camera=None, core=None):
        self.nav = nav
        if core is None:                   # the jetbot_core module the coordinator came from (for the detour)
            import sys
            core = sys.modules.get(type(nav).__module__)
        self.core = core
        self.detour = None                 # list of remaining legs while going round an obstacle
        self.detours = 0
        self.blocked_since = None
        self.ultra = ultra                 # UltrasonicFilter, or None = no ultrasonic configured
        self.hard = hard_stop              # HardStop, or None
        self.camera = camera               # callable(obs) -> obstacle dict or None, used if CAMERA_ENABLED
        self.state = "CLEAR"
        self.confirm = 0
        self.clear_since = None
        self.paused_total = 0.0
        self.pause_started = None
        self.last_out = (0.0, 0.0)
        self.source = ""
        self.distance = None
        self.stops = 0                     # planned stops (for the report)

    # everything the notebook / simulator reads from the coordinator still works
    def __getattr__(self, name):
        return getattr(self.__dict__["nav"], name)

    @property
    def active_controller(self):
        return "OBSTACLE" if self.state != "CLEAR" else self.nav.active_controller

    @property
    def holding(self):
        return self.state != "CLEAR"

    def rotating(self):
        l, r = self.last_out
        return l * r < 0 and min(abs(l), abs(r)) > ROTATE_MIN_CMD

    def finish_coming(self):
        return getattr(self.nav, "finish_red_seen_at", None) is not None

    def sense(self, obs, now):
        """Returns (seen, hard_or_fault, source) for this frame."""
        d, age = (None, 0.0) if self.ultra is None else self.ultra.reading(now)
        self.distance = d
        fault = self.ultra is not None and age > US_MAX_AGE
        hard = (self.hard is not None and self.hard.latched) or (d is not None and d < US_HARD_M)
        forward = not self.rotating()
        if self.state in ("BLOCKED", "SENSOR_FAULT"):
            ultra_seen = d is not None and d <= US_RELEASE_M
        elif self.state == "DETOUR":
            ultra_seen = forward and d is not None and d < US_STOP_M and self.leg_kind() != "TURN"
        else:
            ultra_seen = forward and d is not None and d < US_STOP_M
        cam_seen = False
        if CAMERA_ENABLED and self.camera is not None and forward and not self.finish_coming():
            cam_seen = self.camera(obs) is not None
        source = " ".join(n for n, on in (("fault", fault), ("hard", hard), ("ultrasonic", ultra_seen),
                                          ("camera", cam_seen)) if on)
        return (fault or hard or ultra_seen or cam_seen), (fault or hard), source

    def step(self, obs, now):
        if self.nav.stopped:                               # finished or failed: just pass it through
            return self.nav.step(obs, now - self.paused_total)
        seen, urgent, self.source = self.sense(obs, now)
        fault = "fault" in self.source

        if self.state == "DETOUR":
            if urgent or seen:                             # something in the way of the detour itself: stop
                self.detour, self.detour_aborted = None, True
                self.state, self.clear_since = ("SENSOR_FAULT" if fault else "BLOCKED"), None
                self.blocked_since = now
            else:
                out = self.detour_step(obs, now)
                if out is not None:
                    self.last_out = out[:2]
                    return out
                self.state, self.confirm = "CLEAR", 0     # round the obstacle and back on the line

        if self.state == "CLEAR":
            if urgent:
                self.state, self.confirm, self.clear_since = ("SENSOR_FAULT" if fault else "BLOCKED"), 0, None
                self.stops += 1
                self.blocked_since = now
            elif seen:
                self.state, self.confirm = "CHECK", 1
                self.stops += 1
        elif self.state == "CHECK":
            if seen:
                self.confirm += 1
                if urgent or self.confirm >= CONFIRM_FRAMES:
                    self.state, self.clear_since = ("SENSOR_FAULT" if fault else "BLOCKED"), None
                    self.blocked_since = now
            else:
                self.state, self.confirm = "CLEAR", 0         # false alarm: cost one frame
        else:                                                 # BLOCKED or SENSOR_FAULT
            if fault:
                self.state, self.clear_since = "SENSOR_FAULT", None
            elif seen:
                if self.state != "BLOCKED":
                    self.blocked_since = now
                self.state, self.clear_since = "BLOCKED", None
                if (DETOUR_ENABLED and not getattr(self, "detour_aborted", False) and self.blocked_since is not None
                        and now - self.blocked_since >= DETOUR_AFTER and "ultrasonic" in self.source):
                    self.start_detour(now)
                    out = self.detour_step(obs, now)
                    self.last_out = out[:2]
                    return out
            elif self.clear_since is None:
                self.clear_since = now
            elif now - self.clear_since >= CLEAR_TIME:
                self.state, self.confirm = "CLEAR", 0
                self.detour_aborted = False

        if self.state == "CLEAR" and self.blocked_since is not None and self.pause_started is not None:
            self.blocked_since = None
        if self.state != "CLEAR":
            if self.pause_started is None:
                self.pause_started = now
            self.last_out = (0.0, 0.0)
            label = {"CHECK": "OBSTACLE_CHECK", "BLOCKED": "OBSTACLE_WAIT", "SENSOR_FAULT": "SENSOR_FAULT",
                     "DETOUR": "DETOUR"}[self.state]
            return 0.0, 0.0, "%s d=%s" % (label, "-" if self.distance is None else "%.0fcm" % (100 * self.distance))
        if self.pause_started is not None:                    # resume: the waiting time never happened
            self.paused_total += now - self.pause_started
            self.pause_started = None
        left, right, state = self.nav.step(obs, now - self.paused_total)
        self.last_out = (left, right)
        return left, right, state


    # ------------------------------------------------------------ detour (rule 1.4.6)
    def _core(self, name, default):
        return getattr(self.core, name, default) if self.core is not None else default

    def _motor(self, c):
        f = self._core("motor_command", None)
        return f(c) if f is not None else c

    def leg_kind(self):
        return self.detour[0][0] if self.detour else ""

    def start_detour(self, now):
        """Rectangle round the block on DETOUR_SIDE:  out sideways, past it, back toward the line until the
        camera sees tape, then turn back to the original heading and hand over to the coordinator."""
        s = 1 if DETOUR_SIDE == "RIGHT" else -1
        extra = 0.0
        if self.distance is not None and self.distance != float("inf"):
            extra = max(0.0, (self.distance - US_STOP_M) * 1000.0)     # block further away than usual
        self.detour = [("TURN", s, 90.0), ("STRAIGHT", DETOUR_OUT_MM), ("TURN", -s, 90.0),
                       ("STRAIGHT", DETOUR_PAST_MM + extra), ("TURN", -s, 90.0), ("SEEK", DETOUR_SEEK_MM),
                       ("ALIGN", s, 90.0)]
        self.leg_start, self.seek_hits = None, 0
        self.state = "DETOUR"
        self.detours += 1

    def distance_to_line(self, positions):
        """How far the axle must drive straight on to stand on the tape. With jetbot_core's fitted camera
        table (row_to_ground, v19+): the near/middle band points are put on the floor and the line through them
        is intersected with the robot's heading, so it also works when the line is met at an angle.
        Without it: the fixed DETOUR_LINE_AHEAD_MM."""
        to_ground = self._core("row_to_ground", None)
        bands = dict((b[0], (b[1] + b[2]) / 2.0) for b in self._core("BANDS", []))
        if to_ground is None or "near" not in bands:
            return DETOUR_LINE_AHEAD_MM
        pts = [to_ground(112.0 * (1.0 + positions[n]), 224.0 * bands[n])
               for n in ("near", "middle") if positions.get(n) is not None and n in bands]
        f, l = pts[0]
        if len(pts) == 2 and abs(pts[1][1] - l) > 5.0:
            f = f + (0.0 - l) * (pts[1][0] - f) / (pts[1][1] - l)
        return float(min(400.0, max(40.0, f)))

    def detour_step(self, obs, now):
        """Command for the current leg, or None when the detour is over."""
        mm_per_s = DETOUR_SPEED * self._core("SPEED_MM_PER_UNIT", 125.0 / 0.12)
        while self.detour:
            leg = self.detour[0]
            if self.leg_start is None:
                self.leg_start, self.seek_hits = now, 0
            t = now - self.leg_start - DETOUR_SETTLE
            if t < 0:
                return 0.0, 0.0, "DETOUR_%s settle" % leg[0]
            if leg[0] in ("TURN", "ALIGN"):
                nominal = self._core("ROTATION_TIME_360", 2.42) * leg[2] / 360.0
                if leg[0] == "ALIGN":
                    # closed loop on the camera: timed turns and the two motors' mismatch leave the robot
                    # 5-20 deg off by now, so turn until the line is centred AND upright in the image
                    p = getattr(obs, "positions", None) or {}
                    near, mid = p.get("near"), p.get("middle")
                    lined_up = (near is not None and mid is not None and abs(near) < DETOUR_ALIGN_TOL
                                and abs(mid) < DETOUR_ALIGN_TOL and abs(near - mid) < DETOUR_ALIGN_SKEW)
                    self.seek_hits = self.seek_hits + 1 if (lined_up and t >= DETOUR_ALIGN_MIN * nominal) else 0
                    keep_turning = self.seek_hits < 2 and t < DETOUR_ALIGN_MAX * nominal
                else:
                    keep_turning = t < nominal
                if keep_turning:
                    v = self._core("GREEN_TURN_SPEED", 0.15)
                    l, r = (v, -v) if leg[1] > 0 else (-v, v)
                    return self._motor(l), self._motor(r), "DETOUR_%s_%s" % (leg[0], "RIGHT" if leg[1] > 0 else "LEFT")
            else:
                done = t * mm_per_s
                if leg[0] == "SEEK":
                    p = getattr(obs, "positions", None) or {}
                    self.seek_hits = self.seek_hits + 1 if p.get("near") is not None else 0
                    if self.seek_hits >= 2:                # tape in the near band: drive the axle onto it, then turn
                        self.detour[0] = ("STRAIGHT", self.distance_to_line(p))
                        self.leg_start = now - DETOUR_SETTLE - 1e-6
                        continue
                    if done >= leg[1]:                     # never found it: let the coordinator search
                        self.detour = None
                        return None
                if done < leg[1]:
                    c = self._motor(DETOUR_SPEED)
                    return c, c, "DETOUR_%s %.0f/%.0fmm" % (leg[0], done, leg[1])
            self.detour.pop(0)
            self.leg_start = None
        self.detour = None
        return None


# ---------------------------------------------------------------- optional camera check (ported from v20)
# Off by default (CAMERA_ENABLED). Works on the raw frame, so it needs nothing from the coordinator.
OBST_ROI_Y = (0.40, 0.92)
OBST_ROI_X = (0.20, 0.80)
OBST_CHROMA_DIFF = 18.0
OBST_DARKER = 0.60
OBST_BRIGHTER = 1.30
OBST_EDGE_DENSITY = 0.22
OBST_CANNY = (60, 150)
OBST_TEXTURE_WINDOW = 11
OBST_DARK_RADIUS = (11, 19)
OBST_DARK_CORE_MIN = 60
OBST_FEATURE_MARGIN = 7
OBST_OPEN = 7
OBST_MIN_AREA = 0.04
OBST_EXPOSURE_RANGE = 1.25
BLACK_THRESHOLD = 70
GREEN_LOWER = (35, 70, 50)
GREEN_UPPER = (90, 255, 255)
FLOOR_REF = None        # Lab image of the empty floor from calibrate_floor_frames(); None = per-frame estimate


def _roi(h, w):
    return int(OBST_ROI_Y[0] * h), int(OBST_ROI_Y[1] * h), int(OBST_ROI_X[0] * w), int(OBST_ROI_X[1] * w)


def _masks(frame):
    import cv2
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, black = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    green = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), np.array(GREEN_LOWER, np.uint8),
                        np.array(GREEN_UPPER, np.uint8))
    black[cv2.dilate(green, np.ones((5, 5), np.uint8)) > 0] = 0
    return gray, black, green


def _known(black, green):
    import cv2
    k = np.ones((OBST_FEATURE_MARGIN, OBST_FEATURE_MARGIN), np.uint8)
    return cv2.dilate(cv2.bitwise_or(black, green), k) > 0


def _thick_dark(black):
    import cv2
    dist = cv2.distanceTransform((black > 0).astype(np.uint8), cv2.DIST_L2, 3)
    radius = np.linspace(OBST_DARK_RADIUS[0], OBST_DARK_RADIUS[1], black.shape[0], dtype=np.float32)[:, None]
    core = (dist > radius).astype(np.uint8)
    if int(core.sum()) < OBST_DARK_CORE_MIN:
        return np.zeros(black.shape, bool)
    size = 2 * int(OBST_DARK_RADIUS[1]) + 1
    grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return (grown > 0) & (black > 0)


def _red_rows(hsv_rows):
    import cv2
    r1 = cv2.inRange(hsv_rows, np.array([0, 75, 45], np.uint8), np.array([12, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv_rows, np.array([168, 75, 45], np.uint8), np.array([180, 255, 255], np.uint8))
    return (cv2.bitwise_or(r1, r2) > 0).mean(axis=1) >= 0.30


def detect_obstacle(frame):
    """Anything in the corridor ahead that is not floor, tape, a green marker or the red band.
    Returns dict(area, bottom_y, box) or None. Same rules as v20's detect_obstacle()."""
    import cv2
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = _roi(h, w)
    gray, black_full, green_full = _masks(frame)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame[y0:y1, x0:x1], (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    black, green = black_full[y0:y1, x0:x1], green_full[y0:y1, x0:x1]
    floorish = ~_known(black, green)
    if FLOOR_REF is not None and FLOOR_REF.shape[:2] == (h, w):
        ref = FLOOR_REF[y0:y1, x0:x1]
    elif floorish.sum() >= 50:
        ref = np.median(lab[floorish], axis=0).astype(np.float32)[None, None, :] * np.ones_like(lab)
    else:
        ref = np.full(lab.shape, (200.0, 128.0, 128.0), np.float32)
    scale = 1.0
    if floorish.sum() >= 50:
        scale = float(np.median(lab[..., 0][floorish]) / max(1.0, np.median(ref[..., 0][floorish])))
        scale = min(OBST_EXPOSURE_RANGE, max(1.0 / OBST_EXPOSURE_RANGE, scale))
    ratio = lab[..., 0] / (ref[..., 0] * scale + 1.0)
    chroma = np.hypot(lab[..., 1] - ref[..., 1], lab[..., 2] - ref[..., 2])
    differs = (chroma > OBST_CHROMA_DIFF) | (ratio < OBST_DARKER) | (ratio > OBST_BRIGHTER)
    edges = cv2.Canny(gray[y0:y1, x0:x1], OBST_CANNY[0], OBST_CANNY[1])
    edges[~floorish] = 0
    density = cv2.boxFilter((edges > 0).astype(np.float32), -1, (OBST_TEXTURE_WINDOW, OBST_TEXTURE_WINDOW))
    candidate = ((differs | (density > OBST_EDGE_DENSITY)) & floorish) | _thick_dark(black)
    candidate[_red_rows(cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2HSV))] = False
    mask = candidate.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OBST_OPEN, OBST_OPEN), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= OBST_MIN_AREA * mask.size]
    if not keep:
        return None
    blob = np.isin(labels, keep)
    rows, cols = np.nonzero(blob)
    box = (x0 + int(cols.min()), y0 + int(rows.min()), int(cols.max() - cols.min() + 1), int(rows.max() - rows.min() + 1))
    return dict(area=float(blob.sum()) / mask.size, bottom_y=(y0 + rows.max()) / float(h), box=box)


def calibrate_floor_frames(frames):
    """Floor reference from a few frames of an EMPTY stretch of course (tape and markers are fine)."""
    import cv2
    global FLOOR_REF
    mean = np.mean([f.astype(np.float32) for f in frames], axis=0).astype(np.uint8)
    lab = cv2.cvtColor(cv2.GaussianBlur(mean, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    _, black, green = _masks(mean)
    valid = (~_known(black, green)).astype(np.float32)
    weight = cv2.GaussianBlur(valid, (0, 0), 12)
    filled = np.empty_like(lab)
    for c in range(3):
        filled[..., c] = cv2.GaussianBlur(lab[..., c] * valid, (0, 0), 12) / np.maximum(weight, 1e-3)
    holes = weight < 0.05
    if holes.any():
        filled[holes] = np.median(lab[valid > 0], axis=0)
    FLOOR_REF = filled.astype(np.float32)
    return FLOOR_REF


def camera_check(obs):
    """Adapter for ObstacleGuard(camera=...): v22-v24 observations carry the frame as obs.frame."""
    frame = getattr(obs, "frame", None)
    return None if frame is None else detect_obstacle(frame)
