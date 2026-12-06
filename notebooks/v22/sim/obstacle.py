"""Obstacles in the simulator: a box on the route, a simulated HC-SR04, and the guard under test.

The camera renderer does NOT draw the obstacle (the tape stays visible under it). So this tests the
ultrasonic stop and what stopping does to the controller; the camera check is tested in tests/ instead.

Modes (what wraps the coordinator):
  none   no obstacle handling at all (v22-v24 as they are)
  naive  the quick fix: nav.step() keeps running, motors forced to 0 while the reading is under 10 cm
         (this is also what v20's sensor-thread hard stop did)
  guard  robot/obstacle_guard.py: stop on the first frame, confirm, hysteresis, frozen clock, fault check
  detour the guard with DETOUR_ENABLED: the box is never removed, the robot has to go round it
"""
import math
import os
import sys

import numpy as np

ROBOT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot")
if ROBOT_DIR not in sys.path:
    sys.path.append(ROBOT_DIR)
import obstacle_guard as og          # noqa: E402

SENSOR_AHEAD_MM = 90.0      # HC-SR04 at the front edge of the chassis
BODY_FRONT_MM, BODY_BACK_MM, BODY_HALF_MM = 90.0, -80.0, 65.0     # same footprint as the video overlay
BEAM_HALF_DEG = 15.0
MAX_RANGE_MM = 2000.0


class ObstacleSpec(object):
    """A round box (radius_mm). Either fixed on the route at route distance s_mm, or (trigger_s given) put down
    ahead_mm in front of the sensor the moment the robot reaches route distance trigger_s - like an examiner
    putting a box or a hand in front of it mid-manoeuvre. A person takes it away once the robot has stood
    still in front of it for remove_after s."""
    def __init__(self, s_mm, radius_mm=35.0, remove_after=3.0, kind="", trigger_s=None, ahead_mm=150.0):
        self.s_mm, self.radius_mm, self.remove_after, self.kind = s_mm, radius_mm, remove_after, kind
        self.trigger_s, self.ahead_mm = trigger_s, ahead_mm


class NaiveGuard(object):
    def __init__(self, nav, filt):
        self.nav, self.filt = nav, filt

    def __getattr__(self, name):
        return getattr(self.__dict__["nav"], name)

    def step(self, obs, now):
        left, right, state = self.nav.step(obs, now)
        d, _ = self.filt.reading(now)
        if d is not None and d < og.US_STOP_M:
            return 0.0, 0.0, "NAIVE_STOP"
        return left, right, state


class ObstacleRuntime(object):
    def __init__(self, spec, course, mode, rng, noise_mm=3.0, dropout=0.03, spike=0.01):
        self.spec, self.mode, self.rng = spec, mode, rng
        if mode == "detour":
            og.DETOUR_ENABLED = True
            spec.remove_after = float("inf")
        i = int(np.searchsorted(course.route_s, spec.s_mm))
        self.xy = course.route[min(i, len(course.route) - 1)].astype(float)
        self.present = spec.trigger_s is None
        self.spawned = self.present
        self.removed_at = None
        self.still_since = None
        self.noise_mm, self.dropout, self.spike = noise_mm, dropout, spike
        self.filt = og.UltrasonicFilter()
        self.hard = og.HardStop()
        self.hard.armed = True
        self.next_ping = 0.0
        self.min_clearance = float("inf")
        self.guard = None

    def wrap(self, nav):
        if self.mode == "none":
            return nav
        if self.mode == "naive":
            return NaiveGuard(nav, self.filt)
        self.guard = og.ObstacleGuard(nav, ultra=self.filt, hard_stop=self.hard)
        return self.guard

    def _local(self, bot):
        dx, dy = self.xy[0] - bot.x, self.xy[1] - bot.y
        c, s = math.cos(bot.heading), math.sin(bot.heading)
        return c * dx + s * dy, -s * dx + c * dy           # forward, left (mm) from the axle

    def true_distance_mm(self, bot):
        if not self.present:
            return float("inf")
        f, l = self._local(bot)
        f -= SENSOR_AHEAD_MM
        r = math.hypot(f, l)
        if r <= self.spec.radius_mm:
            return 0.0
        off = math.degrees(math.atan2(abs(l), f)) if f > 0 else 180.0
        if off > BEAM_HALF_DEG + math.degrees(math.asin(min(1.0, self.spec.radius_mm / r))):
            return float("inf")
        d = r - self.spec.radius_mm
        return d if d <= MAX_RANGE_MM else float("inf")

    def ping(self, bot):
        """One HC-SR04 reading in metres: noise, missed echoes (None) and the odd false near echo."""
        u = self.rng.random()
        if u < self.dropout:
            return None
        if u < self.dropout + self.spike:
            return float(self.rng.uniform(0.02, 0.6))
        d = self.true_distance_mm(bot)
        if math.isinf(d):
            return float("inf")
        return max(0.02, (d + self.rng.normal(0, self.noise_mm)) / 1000.0)

    def tick(self, t, bot, speed_mm_s, route_s=0.0):
        """Every physics step. Returns 'COLLISION' or None."""
        if not self.spawned and route_s >= self.spec.trigger_s:
            k = SENSOR_AHEAD_MM + self.spec.ahead_mm + self.spec.radius_mm
            self.xy = np.array([bot.x + k * math.cos(bot.heading), bot.y + k * math.sin(bot.heading)])
            self.present = self.spawned = True
        if t >= self.next_ping:                            # the sensor thread
            self.next_ping = t + og.US_PERIOD
            self.filt.feed(self.ping(bot), t)
            d, _ = self.filt.reading(t)
            if self.mode in ("guard", "detour") and self.hard.update(d):
                bot.set_motors(0.0, 0.0)
        if not self.present:
            return None
        f, l = self._local(bot)
        r = self.spec.radius_mm
        clearance = f - r - BODY_FRONT_MM
        if abs(l) <= BODY_HALF_MM + r and f > BODY_BACK_MM:
            self.min_clearance = min(self.min_clearance, clearance)
            if clearance <= 0:
                return "COLLISION"
        in_front = 0 < clearance < 250 and abs(l) < BODY_HALF_MM + r
        if in_front and abs(speed_mm_s) < 5.0:
            self.still_since = t if self.still_since is None else self.still_since
            if t - self.still_since >= self.spec.remove_after:
                self.present, self.removed_at = False, t
        else:
            self.still_since = None
        return None

    def holding(self):
        """Guard stopped or going round: the route checks pause (a wait or a detour is not 'lost')."""
        return self.guard is not None and self.guard.holding

    def gate(self, left, right):
        """What reaches the wheels: SafeMotors refuses while the hard stop is latched (guard mode)."""
        if self.mode in ("guard", "detour") and self.hard.latched:
            return 0.0, 0.0
        return left, right
