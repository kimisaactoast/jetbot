"""Simulated JetBot camera: wide-angle lens looking down at a flat floor.

The floor is flat, so every camera pixel always sees the same floor point relative to the robot.
That mapping is computed once (pixel -> ground point in the robot frame). Each frame then only needs one
cv2.remap of the course image, which is fast enough to run far faster than real time.

Default geometry was fitted to a real 224x224 frame from the robot: tape width per row, the zig-zag
corners (positions measured on the top-down photo) and the tile seams; residuals are mostly under 3 px.
Re-fit it for your robot with tools/fit_camera.py.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CameraModel:
    height_mm: float = 74.6        # lens above the floor
    pitch_deg: float = 47.5        # optical axis below horizontal
    forward_mm: float = 60.0       # lens ahead of the wheel axle (measured from the top-down photo)
    fx: float = 97.7               # px per radian (224 px image), horizontal
    fy: float = 148.6              # vertical (the 4:3 sensor is squeezed into a square image)
    cx: float = 100.3
    cy: float = 109.3
    k: float = 0.498               # lens: angle = atan(k*r)/k + k2*r^3, r = normalised pixel radius
    k2: float = 0.079
    size: int = 224
    supersample: int = 2           # render larger, then shrink: smooth tape edges like a real lens
    max_range_mm: float = 2500.0

    def ground_map(self):
        """(gx, gy, valid) for a size*supersample square image: ground point in the robot frame (mm),
        x forward from the axle, y to the left."""
        n = self.size * self.supersample
        coords = (np.arange(n) + 0.5) / self.supersample - 0.5
        u, v = np.meshgrid(coords, coords)
        du, dv = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        r = np.hypot(du, dv)
        theta = (np.arctan(self.k * r) / self.k if self.k > 1e-6 else r) + self.k2 * r ** 3
        phi = np.arctan2(dv, du)
        xc, yc, zc = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
        p = math.radians(self.pitch_deg)
        # camera axes in the robot frame: forward, right, image-down
        fwd = np.array([math.cos(p), 0.0, -math.sin(p)])
        right = np.array([0.0, -1.0, 0.0])
        down = np.array([-math.sin(p), 0.0, -math.cos(p)])
        d = xc[..., None] * right + yc[..., None] * down + zc[..., None] * fwd
        dz = d[..., 2]
        valid = dz < -1e-3
        t = np.where(valid, self.height_mm / np.maximum(-dz, 1e-3), 0.0)
        gx = self.forward_mm + t * d[..., 0]
        gy = t * d[..., 1]
        valid &= np.hypot(gx, gy) < self.max_range_mm
        return gx.astype(np.float32), gy.astype(np.float32), valid

    def _radius(self, theta):
        lo, hi = 0.0, 3.0
        f = lambda r: (math.atan(self.k * r) / self.k if self.k > 1e-6 else r) + self.k2 * r ** 3
        if f(hi) < theta:
            return None
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < theta else (lo, mid)
        return (lo + hi) / 2

    def project_direction(self, d_robot):
        """Pixel (u, v) of a viewing direction in the robot frame, or None if outside the image."""
        p = math.radians(self.pitch_deg)
        fwd = np.array([math.cos(p), 0.0, -math.sin(p)])
        right = np.array([0.0, -1.0, 0.0])
        down = np.array([-math.sin(p), 0.0, -math.cos(p)])
        d = np.asarray(d_robot, float)
        d = d / np.linalg.norm(d)
        xc, yc, zc = d @ right, d @ down, d @ fwd
        theta = math.acos(max(-1.0, min(1.0, zc)))
        if theta > 1.4:
            return None
        r = self._radius(theta)
        if r is None:
            return None
        phi = math.atan2(yc, xc)
        u, v = self.cx + self.fx * r * math.cos(phi), self.cy + self.fy * r * math.sin(phi)
        if -40 <= u <= self.size + 40 and -40 <= v <= self.size + 40:
            return u, v
        return None


@dataclass
class Look:
    """Per-run appearance randomisation (lighting, glare, white balance, noise)."""
    wb: tuple = (1.03, 0.90, 1.06)        # B, G, R gains: the real camera has a pink/purple cast
    exposure: float = 0.62                # real frames are dim: white tile reads ~135-150
    center_tint: tuple = (0.98, 1.06, 0.92)  # centre of the real image is greener than the edges
    vignette: float = 0.25
    noise: float = 3.0
    lights: list = field(default_factory=lambda: [(30.0, 55.0, 1.0)])  # (azimuth deg, elevation deg, strength)
    glare_size: float = 35.0              # px (224 image), soft reflection of a ceiling light
    glare_strength: float = 45.0
    speckle: int = 25                     # small specular sparkles on the glossy tiles
    motion_blur: float = 1.0              # scale of blur while rotating

    @staticmethod
    def random(rng):
        lights = [(rng.uniform(0, 360), rng.uniform(35, 75), rng.uniform(0.5, 1.2))
                  for _ in range(rng.integers(1, 4))]
        return Look(
            wb=(rng.uniform(0.95, 1.12), rng.uniform(0.84, 0.98), rng.uniform(0.98, 1.15)),
            exposure=rng.uniform(0.5, 0.8),
            center_tint=(rng.uniform(0.95, 1.02), rng.uniform(1.0, 1.1), rng.uniform(0.88, 0.98)),
            vignette=rng.uniform(0.1, 0.35),
            noise=rng.uniform(1.5, 5.0),
            lights=lights,
            glare_size=rng.uniform(20, 45),
            glare_strength=rng.uniform(15, 110),
            speckle=int(rng.integers(5, 45)),
            motion_blur=rng.uniform(0.5, 1.5),
        )

    @staticmethod
    def clean():
        return Look(wb=(1, 1, 1), exposure=0.9, center_tint=(1, 1, 1), vignette=0.0, noise=0.0,
                    lights=[], speckle=0, motion_blur=0.0)


class CameraRenderer:
    def __init__(self, course, model=None, look=None, rng=None):
        self.course = course
        self.model = model or CameraModel()
        self.look = look or Look()
        self.rng = rng or np.random.default_rng(0)
        self.gx, self.gy, self.valid = self.model.ground_map()
        n = self.model.size
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        rr = np.hypot((xx - n / 2) / (n / 2), (yy - n / 2) / (n / 2))
        self.vignette = (1.0 - self.look.vignette * np.clip(rr - 0.3, 0, None) ** 2)[..., None]
        centre = np.exp(-(rr / 0.7) ** 2)[..., None]
        tint = np.array(self.look.center_tint, np.float32)
        self.tint = 1.0 + centre * (tint - 1.0)
        self.gain = (np.array(self.look.wb, np.float32) * self.look.exposure)[None, None, :]
        self.chassis = self._chassis_mask(n)

    def _chassis_mask(self, n):
        """The robot's own front edge is visible along the bottom of the real image."""
        mask = np.zeros((n, n), np.uint8)
        pts_l = np.array([[0, n], [0, int(0.94 * n)], [int(0.48 * n), int(0.925 * n)], [int(0.5 * n), n]], np.int32)
        pts_r = np.array([[int(0.64 * n), n], [int(0.63 * n), int(0.925 * n)], [n, int(0.93 * n)], [n, n]], np.int32)
        cv2.fillPoly(mask, [pts_l, pts_r], 255)
        return mask > 0

    def render(self, x_mm, y_mm, heading, yaw_rate=0.0, speed_mm_s=0.0):
        """224x224 BGR image seen by the robot with its axle centre at (x, y) and heading (radians,
        0 = +x / east, counter-clockwise positive)."""
        c, s = math.cos(heading), math.sin(heading)
        wx = x_mm + c * self.gx - s * self.gy
        wy = y_mm + s * self.gx + c * self.gy
        mapx, mapy = self.course.world_to_pixel(wx, wy)
        img = cv2.remap(self.course.texture, mapx, mapy, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=self.course.background)
        img[~self.valid] = self.course.background
        n = self.model.size
        img = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
        # glossy surfaces: sparkles on the tiles and the crinkled foil (specular map of the course)
        if self.look.speckle:
            spec = cv2.remap(self.course.specular, mapx, mapy, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            spec = cv2.resize(spec, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
            img += (spec * (self.look.speckle / 25.0) * 0.9)[..., None]

        # motion blur: rotation smears horizontally, driving forward smears slightly vertically
        blur_x = int(abs(yaw_rate) * 6.0 * self.look.motion_blur)
        if blur_x >= 2:
            img = cv2.blur(img, (blur_x, 1))
        blur_y = int(speed_mm_s / 120.0 * self.look.motion_blur)
        if blur_y >= 2:
            img = cv2.blur(img, (1, blur_y))

        img = img * self.gain * self.tint * self.vignette
        img = self._add_glare(img, heading, wx, wy)
        if self.look.noise > 0:
            img += self.rng.normal(0, self.look.noise, img.shape).astype(np.float32)
        img[self.chassis] = (150, 165, 150)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _add_glare(self, img, heading, wx, wy):
        n = self.model.size
        if self.look.glare_strength <= 0:
            return img
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        for az, el, strength in self.look.lights:
            # mirror reflection of a distant ceiling light on the glossy floor: it appears where the view ray
            # points down at the light's elevation, at the light's azimuth relative to the robot
            rel = math.radians(az) - heading
            e = math.radians(el)
            uv = self.model.project_direction((math.cos(e) * math.cos(rel), math.cos(e) * math.sin(rel), -math.sin(e)))
            if uv is None:
                continue
            u, v = uv
            g = np.exp(-(((xx - u) ** 2 + (yy - v) ** 2) / (2 * self.look.glare_size ** 2)))
            img += (self.look.glare_strength * strength * g)[..., None]
        return img
