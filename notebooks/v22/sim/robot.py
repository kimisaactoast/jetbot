"""Differential-drive JetBot: motor response, wheel mismatch and kinematics.

Motor command c (what robot.set_motors() receives, -1..1) -> wheel surface speed, with stick-slip:
    a stopped wheel only starts when |c| > start_threshold (static friction),
    a turning wheel keeps going while |c| > deadband, at speed = gain * (|c| - deadband).
Defaults come from your notebook: 0.12 is the lowest command that reliably drives, 0.10 still rotates,
and a full in-place turn at 0.15 takes ROTATION_TIME_360 = 2.15 s.
These numbers decide how hard small steering corrections and pivots bite, so MEASURE them
(see README: "Calibrating the robot model").
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RobotModel:
    track_mm: float = 120.0          # distance between wheel contact points (effective, incl. scrub)
    deadband: float = 0.08           # CALIBRATED: a turning wheel stops below this command
    start_threshold: float = 0.08    # CALIBRATED: a stopped wheel needs more than this to start
    forward_mm_s_at_012: float = 125.0  # CALIBRATED: 37.5 cm in 3 s at set_motors(0.12, 0.12)
    left_gain: float = 1.0           # per-wheel mismatch (randomised per run)
    right_gain: float = 1.0
    motor_tau: float = 0.06          # s, wheel speed lag (inertia / motor electrical response)
    speed_noise: float = 0.03        # relative wheel speed noise
    max_mm_s: float = 450.0

    @property
    def gain(self):
        return self.forward_mm_s_at_012 / (0.12 - self.deadband)

    def wheel_speed(self, command, moving=True):
        a = abs(command)
        if a <= (self.deadband if moving else max(self.deadband, self.start_threshold)):
            return 0.0
        return math.copysign(min(self.gain * (a - self.deadband), self.max_mm_s), command)

    def spin_time_360(self, command=0.15):
        """Seconds per in-place turn at +-command: compare with ROTATION_TIME_360 measured by spin_test()."""
        v = self.wheel_speed(command)
        return math.pi * self.track_mm / v if v > 0 else float("inf")

    @staticmethod
    def calibrated(rotation_time_360=2.15, forward_mm_s_at_012=125.0, deadband=0.08, **kw):
        """Choose the effective track so an in-place turn at 0.15 takes rotation_time_360 seconds."""
        m = RobotModel(deadband=deadband, forward_mm_s_at_012=forward_mm_s_at_012, **kw)
        m.track_mm = m.wheel_speed(0.15) * rotation_time_360 / math.pi
        return m

    def randomized(self, rng, amount=1.0):
        return RobotModel(
            track_mm=self.track_mm * (1 + amount * rng.uniform(-0.05, 0.05)),
            deadband=max(0.0, self.deadband + amount * rng.uniform(-0.01, 0.01)),
            start_threshold=self.start_threshold + amount * rng.uniform(-0.005, 0.01),
            forward_mm_s_at_012=self.forward_mm_s_at_012 * (1 + amount * rng.uniform(-0.15, 0.15)),
            left_gain=1 + amount * rng.uniform(-0.08, 0.08),
            right_gain=1 + amount * rng.uniform(-0.08, 0.08),
            motor_tau=self.motor_tau * (1 + amount * rng.uniform(-0.4, 0.6)),
            speed_noise=self.speed_noise,
            max_mm_s=self.max_mm_s,
        )


class RobotState:
    def __init__(self, model: RobotModel, x, y, heading, rng):
        self.m = model
        self.x, self.y, self.heading = x, y, heading
        self.vl = self.vr = 0.0          # actual wheel speeds, mm/s
        self.cmd = (0.0, 0.0)
        self.rng = rng
        self.noise_l = self.noise_r = 0.0

    def set_motors(self, left, right):
        self.cmd = (float(left), float(right))

    def step(self, dt):
        m = self.m
        # slowly varying wheel-speed noise (floor bumps, tile seams)
        a = math.exp(-dt / 0.2)
        self.noise_l = a * self.noise_l + (1 - a) * self.rng.normal(0, m.speed_noise * 3)
        self.noise_r = a * self.noise_r + (1 - a) * self.rng.normal(0, m.speed_noise * 3)
        tl = m.wheel_speed(self.cmd[0], abs(self.vl) > 15.0) * m.left_gain * (1 + self.noise_l)
        tr = m.wheel_speed(self.cmd[1], abs(self.vr) > 15.0) * m.right_gain * (1 + self.noise_r)
        k = 1 - math.exp(-dt / max(m.motor_tau, 1e-3))
        self.vl += (tl - self.vl) * k
        self.vr += (tr - self.vr) * k
        v = (self.vl + self.vr) / 2
        w = (self.vr - self.vl) / m.track_mm
        self.heading += w * dt
        self.x += v * math.cos(self.heading) * dt
        self.y += v * math.sin(self.heading) * dt
        return v, w
