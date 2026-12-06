"""One simulated run: the v18 NavigationCoordinator drives the simulated robot around a course.

Timing copies the real loop in run():
  camera delivers a frame every 1/fps s; it reaches the program cam_delay later;
  the loop takes the NEWEST frame, perceive() takes proc_ms, then nav.step(obs, now) and set_motors();
  then sleeps 5 ms and waits for a frame newer than the last one.
All controllers get the simulated clock as `now`, so a 2-minute run takes a few seconds.

A run is graded against the course's reference route:
  FINISHED     stopped by the finish detector on the finish tile
  WRONG_FINISH finish detector fired somewhere else
  STOPPED      a controller gave up (reason from the controller)
  OFF_ROUTE    the robot left the route by more than off_route_mm (wrong turn, lost line, ...)
  NO_PROGRESS  still on the route but not getting anywhere (spinning, oscillating)
  TIMEOUT      ran out of time
"""
import math
import time
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .camera import CameraModel, CameraRenderer, Look
from .core_loader import load_core
from .course import Course, GRID, TILE
from .robot import RobotModel, RobotState


@dataclass
class TimingModel:
    fps: float = 21.0             # jetbot Camera default
    cam_delay: float = 0.06       # s from exposure to the frame reaching the program
    proc_ms: float = 22.0         # perceive() time on the Jetson Nano (your log prints this: 'processing mean')
    proc_jitter_ms: float = 6.0
    loop_sleep: float = 0.005

    def randomized(self, rng, amount=1.0):
        return TimingModel(fps=self.fps * (1 + amount * rng.uniform(-0.1, 0.05)),
                           cam_delay=max(0.0, self.cam_delay * (1 + amount * rng.uniform(-0.4, 0.6))),
                           proc_ms=self.proc_ms * (1 + amount * rng.uniform(-0.3, 0.5)),
                           proc_jitter_ms=self.proc_jitter_ms, loop_sleep=self.loop_sleep)


@dataclass
class RunConfig:
    max_time: float = 240.0
    off_route_mm: float = 80.0
    off_route_time: float = 0.4
    no_progress_time: float = 12.0
    start_offset_mm: float = 8.0     # random lateral start error
    start_angle_deg: float = 4.0     # random heading start error
    physics_dt: float = 0.002
    record_video: bool = False
    video_every: int = 1             # every n-th control frame
    keep_log: bool = True


@dataclass
class RunResult:
    outcome: str
    reason: str
    sim_time: float
    progress_mm: float
    route_mm: float
    fail_cell: tuple = None
    fail_style: str = None
    fail_xy: tuple = None
    frames: int = 0
    wall_time: float = 0.0
    tiles: list = field(default_factory=list)      # [(style, passed)] for every route tile reached
    log: list = field(default_factory=list)
    trajectory: list = field(default_factory=list)

    @property
    def success(self):
        return self.outcome == "FINISHED"

    def summary(self):
        d = asdict(self)
        d.pop("log"); d.pop("trajectory"); d.pop("tiles")
        return d


LOG_FIELDS = ("t", "x", "y", "heading_deg", "progress", "owner", "state", "marker", "green_gate",
              "near", "middle", "far", "junction_y", "left", "right")


class RoutePoint:
    """Tracks how far along the reference route the robot is (handles routes that revisit a cell)."""
    def __init__(self, course: Course):
        self.c = course
        self.s = 0.0
        self.dist = 0.0

    def update(self, x, y):
        c = self.c
        lo = np.searchsorted(c.route_s, self.s - 100.0)
        hi = np.searchsorted(c.route_s, self.s + 350.0)
        pts = c.route[lo:hi]
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        i = int(np.argmin(d))
        self.dist = float(d[i])
        # several route points equally close (route doubles back): take the one furthest along
        close = np.flatnonzero(d <= d[i] + 6.0)
        j = lo + int(close.max())
        if self.dist <= 80.0:
            self.s = max(self.s, float(c.route_s[j])) if c.route_s[j] - self.s < 350 else self.s
        return self.s, self.dist


def simulate(course: Course, seed=0, overrides=None, robot: RobotModel = None, timing: TimingModel = None,
             camera: CameraModel = None, look: Look = None, cfg: RunConfig = None, randomize=1.0,
             video_path=None, core="jetbot_core", obstacle=None, obstacle_mode="guard", stop_at_s=None):
    """Run the v18 controller on `course`. randomize=0 gives the nominal robot and a clean-ish camera.
    obstacle: sim.obstacle.ObstacleSpec (or None); obstacle_mode: "none" / "naive" / "guard" (sim/obstacle.py).
    stop_at_s: end the run as REACHED once the robot is this far along the route (saves time in batches)."""
    rng = np.random.default_rng(seed)
    core = load_core(overrides, core)
    cfg = cfg or RunConfig()
    base_robot = robot or RobotModel.calibrated()   # the PHYSICAL robot (measured), independent of the algorithm
    rmodel = base_robot.randomized(rng, randomize) if randomize else base_robot
    tmodel = (timing or TimingModel())
    tmodel = tmodel.randomized(rng, randomize) if randomize else tmodel
    look = look or (Look.random(rng) if randomize else Look())
    cam = CameraRenderer(course, camera or CameraModel(), look, rng)

    x0, y0, h0 = course.start_pose
    lat = rng.uniform(-1, 1) * cfg.start_offset_mm * randomize
    h0 += math.radians(rng.uniform(-1, 1) * cfg.start_angle_deg * randomize)
    x0 += -math.sin(course.start_pose[2]) * lat
    y0 += math.cos(course.start_pose[2]) * lat
    bot = RobotState(rmodel, x0, y0, h0, rng)
    nav = core.NavigationCoordinator()
    obst = None
    if obstacle is not None:
        from .obstacle import ObstacleRuntime
        obst = ObstacleRuntime(obstacle, course, obstacle_mode, np.random.default_rng(seed + 7919))
        nav = obst.wrap(nav)
    tracker = RoutePoint(course)

    writer = None
    if video_path:
        writer = open_video(video_path)

    t = 0.0
    frame_period = 1.0 / tmodel.fps
    next_capture = rng.uniform(0, frame_period)
    pending = []                 # (available_at, captured_at, image)
    newest = None                # (captured_at, image) newest frame that has arrived
    last_used = None
    busy_until = 0.0
    job = None                   # frame being processed: (finish_time, captured_at, image)
    off_since = None
    best_progress, best_progress_t = 0.0, 0.0
    v = w = 0.0
    log, traj = [], []
    frames = 0
    outcome, reason = None, ""
    wall0 = time.time()
    route_len = float(course.route_s[-1])

    while outcome is None:
        # ---- camera
        while t >= next_capture:
            img = cam.render(bot.x, bot.y, bot.heading, yaw_rate=w, speed_mm_s=abs(v))
            pending.append((next_capture + tmodel.cam_delay, next_capture, img))
            next_capture += frame_period * (1 + rng.uniform(-0.03, 0.03))
        while pending and pending[0][0] <= t:
            _, cap, img = pending.pop(0)
            newest = (cap, img)

        # ---- control loop
        if job is not None and t >= job[0]:
            done_t, cap, img = job
            job = None
            obs, overlay, green_mask = core.perceive(img)
            left, right, state = nav.step(obs, done_t)
            if obst is not None:
                left, right = obst.gate(left, right)
            bot.set_motors(left, right)
            frames += 1
            p = obs.positions
            gate = nav.green_turn.gate
            row = (round(done_t, 3), round(bot.x, 1), round(bot.y, 1), round(math.degrees(bot.heading) % 360, 1),
                   round(tracker.s), nav.active_controller, state, obs.direction, gate,
                   p.get("near"), p.get("middle"), p.get("far"), obs.junction_y, round(left, 3), round(right, 3))
            if cfg.keep_log:
                log.append(row)
            if writer is not None and frames % cfg.video_every == 0:
                writer.write(compose_frame(course, cam, bot, img, obs, overlay, state, left, right,
                                           nav.active_controller, gate, traj, tracker, done_t, nav))
            if nav.stopped:
                if nav.active_controller == "FINISHED":
                    cell = course.cell_at(bot.x, bot.y)
                    near_finish = tracker.s >= course.finish_s - 250.0
                    outcome = "FINISHED" if near_finish else "WRONG_FINISH"
                    reason = state
                else:
                    outcome, reason = "STOPPED", state
                break
            busy_until = done_t + tmodel.loop_sleep
        if job is None and t >= busy_until and newest is not None and newest[0] != last_used:
            last_used = newest[0]
            proc = max(0.004, (tmodel.proc_ms + rng.normal(0, tmodel.proc_jitter_ms)) / 1000.0)
            job = (t + proc, newest[0], newest[1])

        # ---- physics
        v, w = bot.step(cfg.physics_dt)
        t += cfg.physics_dt
        if obst is not None and outcome is None and obst.tick(t, bot, v, tracker.s) == "COLLISION":
            outcome, reason = "COLLISION", "drove into the obstacle at route %.0f mm" % obstacle.s_mm
        if int(t / 0.05) != int((t - cfg.physics_dt) / 0.05):
            traj.append((bot.x, bot.y))

        # ---- grading
        s, dist = tracker.update(bot.x, bot.y)
        if s > best_progress + 20:
            best_progress, best_progress_t = s, t
        if obst is not None and obst.holding():
            off_since, best_progress_t = None, t
        elif dist > cfg.off_route_mm:
            off_since = t if off_since is None else off_since
            if t - off_since >= cfg.off_route_time:
                outcome, reason = "OFF_ROUTE", "%.0f mm from the route" % dist
        else:
            off_since = None
        if not (-200 < bot.x < GRID * TILE + 200 and -200 < bot.y < GRID * TILE + 200):
            outcome, reason = "OFF_ROUTE", "left the course"
        if t - best_progress_t > cfg.no_progress_time:
            outcome, reason = "NO_PROGRESS", "no progress for %.0f s" % cfg.no_progress_time
        if t > cfg.max_time:
            outcome, reason = "TIMEOUT", "time limit"
        if stop_at_s is not None and outcome is None and tracker.s >= stop_at_s:
            outcome, reason = "REACHED", "route %.0f mm reached" % stop_at_s

    if writer is not None:
        writer.release()
    if obst is not None:
        log.append(("obstacle", obst.removed_at, round(obst.min_clearance, 1),
                    0 if obst.guard is None else obst.guard.stops, obst.hard.count,
                    0 if obst.guard is None else obst.guard.detours))
    k = int(np.searchsorted(course.route_s, tracker.s))
    k = min(k, len(course.route_cell) - 1)
    ri = course.route_cell[k]
    cell = tuple(course.spec.route[ri])
    style = course.spec.styles.get(cell, "start" if ri == 0 else "finish" if ri == len(course.spec.route) - 1 else "plain")
    if isinstance(style, dict):
        style = style.get("name", "custom")
    ok = outcome == "FINISHED"
    # which route tiles were completed: a tile counts as passed when the robot got past its end
    tiles = []
    route_cells = course.spec.route
    ends = {}
    for idx, s_ in zip(course.route_cell, course.route_s):
        ends[idx] = s_
    for idx in range(1, len(route_cells) - 1):
        c = tuple(route_cells[idx])
        st = course.spec.styles.get(c, "plain")
        if isinstance(st, dict):
            st = st.get("name", "custom")
        if ok or ends[idx] <= tracker.s:
            tiles.append((st, True))
        else:
            tiles.append((st, False))
            break
    return RunResult(outcome, reason, round(t, 2), round(tracker.s), round(route_len),
                     None if ok else cell, None if ok else style,
                     None if ok else (round(bot.x), round(bot.y)), frames, round(time.time() - wall0, 2),
                     tiles, log, traj)


# ------------------------------------------------------------------ video frame
def open_video(path):
    """H.264 where available (plays in QuickTime on a Mac), otherwise MPEG-4."""
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 20.0, (896, 448))
        if w.isOpened():
            return w
    raise RuntimeError("could not open a video writer for " + str(path))


def draw_overlay(core, frame, obs, overlay):
    """Same drawing as show_frame() in the notebook."""
    height, width = frame.shape[:2]
    points = core.get_line_points(obs.positions, width, height)
    for a, b in zip(points, points[1:]):
        cv2.line(overlay, tuple(map(int, a)), tuple(map(int, b)), (255, 0, 255), 2)
    for marker in obs.markers:
        x, y, w, h = marker["box"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for y0, slope in obs.junction_lines:
        ya, yb = y0 - slope * width / 2.0, y0 + slope * width / 2.0
        cv2.line(overlay, (0, int(ya)), (width - 1, int(yb)), (0, 0, 255), 1)
    if obs.marker_junction_y is not None:
        line_x = width * (1.0 + (obs.positions.get("near") or 0.0)) / 2.0
        cv2.circle(overlay, (int(line_x), int(obs.marker_junction_y * height)), 5, (0, 255, 255), -1)
    return overlay


def topdown(course, x, y, heading, traj, size_mm=700, out=448, route_s=None):
    tex = course.texture
    cx, cy = course.world_to_pixel(np.array([x]), np.array([y]))
    from .course import PPM
    half = size_mm / 2 * PPM
    src = np.float32([[cx[0] - half, cy[0] - half], [cx[0] + half, cy[0] - half], [cx[0] - half, cy[0] + half]])
    dst = np.float32([[0, 0], [out, 0], [0, out]])
    M = cv2.getAffineTransform(src, dst)
    img = cv2.warpAffine(tex, M, (out, out), borderValue=course.background)

    def to_px(pts):
        pts = np.asarray(pts, float)
        px, py = course.world_to_pixel(pts[:, 0], pts[:, 1])
        q = np.stack([px, py, np.ones_like(px)], 1) @ M.T
        return q.astype(np.int32)

    r = course.route
    cv2.polylines(img, [to_px(r)], False, (255, 160, 60), 1, cv2.LINE_AA)
    if len(traj) > 1:
        cv2.polylines(img, [to_px(traj[-400:])], False, (0, 0, 255), 2, cv2.LINE_AA)
    # robot footprint: 160 x 130 mm body, axle near the front third
    c, s = math.cos(heading), math.sin(heading)
    body = np.array([[90, 65], [90, -65], [-80, -65], [-80, 65]], float)
    world = np.stack([x + c * body[:, 0] - s * body[:, 1], y + s * body[:, 0] + c * body[:, 1]], 1)
    cv2.polylines(img, [to_px(world)], True, (0, 140, 0), 2, cv2.LINE_AA)
    nose = np.array([[x, y], [x + c * 60, y + s * 60]])
    cv2.polylines(img, [to_px(nose)], False, (0, 140, 0), 2, cv2.LINE_AA)
    return img


def compose_frame(course, cam, bot, img, obs, overlay, state, left, right, owner, gate, traj, tracker, t, nav=None):
    core = load_core.__globals__["_current"]
    ov = draw_overlay(core, img, obs, overlay)
    follower = getattr(nav, "follower", None)
    p = getattr(follower, "path", None)
    if p is not None and len(p.points) > 1:        # v19+: traced path (cyan), end marker (corner side / gap)
        pts = np.array(p.points, np.int32)
        cv2.polylines(ov, [pts], False, (255, 255, 0), 2)
        ex, ey = int(p.points[-1][0]), int(p.end_y)
        colour = {-1: (0, 128, 255), 1: (0, 128, 255), 2: (0, 0, 255), 0: (255, 255, 255)}[p.corner]
        if not p.continues:
            cv2.circle(ov, (ex, ey), 5, colour, 2)
            if p.corner in (-1, 1):
                cv2.arrowedLine(ov, (ex, ey), (ex + 22 * p.corner, ey), colour, 2, tipLength=0.4)
        if p.beyond is not None:
            cv2.circle(ov, (int(p.beyond[0]), int(p.beyond[1])), 4, (255, 255, 255), -1)
    right_panel = cv2.resize(ov, (448, 448), interpolation=cv2.INTER_NEAREST)
    left_panel = topdown(course, bot.x, bot.y, bot.heading, traj)
    frame = np.hstack([left_panel, right_panel])
    lines = ["t=%.2f  %s" % (t, state), "owner=%s marker=%s gate=%s" % (owner, obs.direction, gate or "-"),
             "L=%.2f R=%.2f  route %.0f/%.0f mm" % (left, right, tracker.s, course.route_s[-1])]
    cv2.rectangle(frame, (0, 0), (448, 8 + 18 * len(lines)), (40, 40, 40), -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def course_overview(course, result=None, size=900):
    from .course import PPM, MARGIN
    img = cv2.resize(course.texture, (size, size), interpolation=cv2.INTER_AREA)
    k = size / course.texture.shape[0]

    def to_px(pts):
        pts = np.asarray(pts, float)
        px, py = course.world_to_pixel(pts[:, 0], pts[:, 1])
        return (np.stack([px, py], 1) * k).astype(np.int32)

    cv2.polylines(img, [to_px(course.route)], False, (255, 160, 60), 2, cv2.LINE_AA)
    if result is not None and len(result.trajectory) > 1:
        cv2.polylines(img, [to_px(result.trajectory)], False, (0, 0, 255), 2, cv2.LINE_AA)
        if result.fail_xy is not None:
            cv2.circle(img, tuple(to_px([result.fail_xy])[0]), 14, (0, 0, 255), 3)
        text = "%s: %s" % (result.outcome, result.reason)
        cv2.rectangle(img, (0, 0), (size, 36), (40, 40, 40), -1)
        cv2.putText(img, text[:90], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    # grid labels
    for r in range(GRID):
        for c in range(GRID):
            p = to_px([(c * TILE + 8, (GRID - r) * TILE - 22)])[0]
            cv2.putText(img, "%d,%d" % (r, c), tuple(p), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)
    return img
