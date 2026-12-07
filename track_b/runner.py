"""JetBot hardware side for v18: camera, live preview, the control loop, recording and calibration.

The algorithm itself is in jetbot_core_v18.py; this file only feeds it camera frames, sends its wheel
commands to the motors, shows what it sees and (optionally) records every frame + decision.

Notebook usage (see v18_jetbot.ipynb):
    import runner
    runner.setup()                       # once per kernel: robot, camera, preview widgets
    core = runner.load_core()            # after every edit of jetbot_core_v18.py
    runner.preview(30)                   # motors off
    runner.drive(60, record=True, note="layout A, attempt 1")
    runner.cleanup()

Every recorded run goes to runs/run_<YYYYMMDD_HHMMSS>/ (frames, log.csv, note.txt, annotated.mp4) and is
zipped to runs/run_<...>.zip for upload. Stopping the cell (the square stop button) is safe: the motors stop
and the recording is still saved.
"""
import csv
import importlib
import os
import shutil
import threading
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(HERE, "runs")

core = None            # the loaded jetbot_core_v18 module (load_core sets it)
obstacles = None       # camera obstacle detector (load_obstacles sets it); None = no camera obstacle stop
robot = None
camera = None
_latest = {"sample": None}     # newest camera frame only: decisions use fresh data, never a queue
_widgets = {}
_camera_link = None

LOG_FIELDS = ("i", "t", "proc_ms", "owner", "state", "marker", "gate", "green_state", "green_dir",
              "near", "middle", "far", "junction_y", "left", "right", "obst_p", "obst")
LOG = deque(maxlen=12000)      # last run's decisions (~10 min at 20 Hz)


# ------------------------------------------------------------------ setup / algorithm
def setup():
    """Robot, camera and the preview widgets. Run once per kernel."""
    global robot, camera, _camera_link
    import traitlets
    import ipywidgets as widgets
    from IPython.display import display
    from jetbot import Camera, Robot, bgr8_to_jpeg

    robot = Robot()
    robot.stop()
    camera = Camera.instance(width=224, height=224)
    _widgets["jpeg"] = bgr8_to_jpeg
    # v18.22: only one preview image (what the algorithm sees, with its markings). The live camera image and
    # the green mask were JPEG-encoded and sent to the browser all the time, ~30 times a second for the
    # live image, which took CPU time from the line-following loop.
    _widgets["overlay"] = widgets.Image(format="jpeg", width=320, height=320)
    _widgets["status"] = widgets.Label(value="Ready")
    _camera_link = None
    display(widgets.VBox([_widgets["overlay"], _widgets["status"]]))
    camera.observe(_receive_frame, names="value")
    os.makedirs(RUNS_DIR, exist_ok=True)
    time.sleep(0.5)
    print("Camera frame received." if _latest["sample"] is not None else "No camera frame yet.")
    print("Preview: what the algorithm sees (magenta line, green boxes = markers, red = crossbars)")


def _receive_frame(change):
    _latest["sample"] = (change["new"], time.monotonic())


def load_core():
    """(Re)load jetbot_core_v18.py. Run after every edit; the next preview/drive uses the new code."""
    global core
    import jetbot_core_v18
    core = importlib.reload(jetbot_core_v18)
    print("jetbot_core_v18 %s loaded | BASE_SPEED=%.2f KP=%.2f TURN_SPEED=%.2f GREEN_TURN_SPEED=%.2f "
          "ROTATION_TIME_360=%.2f" % (core.VERSION, core.BASE_SPEED, core.KP, core.TURN_SPEED,
                                      core.GREEN_TURN_SPEED, core.ROTATION_TIME_360))
    return core


def load_obstacles(threshold=None):
    """Start the camera obstacle detector (obstacle_net.py + obstacle_net.npz) in a background thread.
    Run once after setup(). While it reports BLOCKED the robot stops; it drives on once the way is clear."""
    global obstacles
    import obstacle_net
    importlib.reload(obstacle_net)
    if obstacles is not None:
        obstacles.stop()
    kwargs = {} if threshold is None else {"threshold": threshold}
    obstacles = obstacle_net.ObstacleDetector(get_sample=lambda: _latest["sample"], **kwargs)
    obstacles.start()
    time.sleep(1.0)
    print("obstacle detector running: %s Hz, %s ms per frame, p=%s" % (
        _fmt(obstacles.rate_hz), _fmt(obstacles.infer_ms), _fmt(obstacles.probability)))
    return obstacles


def _fmt(v):
    return "-" if v is None else "%.2f" % v


# ------------------------------------------------------------------ preview drawing
def _show(frame, obs, overlay, green_mask, state, left, right, owner, gate, drive):
    height, width = frame.shape[:2]
    points = core.get_line_points(obs.positions, width, height)
    for a, b in zip(points, points[1:]):
        cv2.line(overlay, tuple(map(int, a)), tuple(map(int, b)), (255, 0, 255), 2)
    for marker in obs.markers:
        x, y, w, h = marker["box"]
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
    for y0, slope in obs.junction_lines:            # every crossbar, drawn at its real tilt: thin red
        ya, yb = y0 - slope * width / 2.0, y0 + slope * width / 2.0
        cv2.line(overlay, (0, int(ya)), (width - 1, int(yb)), (0, 0, 255), 1)
    if obs.marker_junction_y is not None:           # where the marker's crossbar meets the line: yellow dot
        line_x = width * (1.0 + (obs.positions.get("near") or 0.0)) / 2.0
        cv2.circle(overlay, (int(line_x), int(obs.marker_junction_y * height)), 5, (0, 255, 255), -1)
    for x0, y0, x1, y1 in getattr(core, "CHASSIS_BOXES", []):   # ignored chassis areas: grey boxes
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (128, 128, 128), 1)
    jpeg = _widgets["jpeg"]
    _widgets["overlay"].value = jpeg(overlay)
    _widgets["status"].value = "%s | %s | marker=%s | gate=%s | L=%.2f R=%.2f | owner=%s" % (
        "DRIVE" if drive else "PREVIEW", state, obs.direction, gate or "-", left, right, owner)


# ------------------------------------------------------------------ the control loop
KEEP_RUN_FOLDERS = False  # v18.14: True = also keep runs/run_*/ next to the zip (uses twice the space)
MOTOR_WATCHDOG = 0.20    # s: if the loop sends no new motor command for this long, stop the motors


class _Watchdog(object):
    """Stops the motors if the control loop stalls (attempt 20: one 0.46 s hiccup while pivoting turned the
    robot ~80 deg too far and it missed the next marker). The next command restarts them as usual."""
    def __init__(self):
        self.last = time.monotonic()
        self.tripped = 0
        self.running = True
        self.thread = threading.Thread(target=self.loop)
        self.thread.daemon = True
        self.thread.start()

    def kick(self):
        self.last = time.monotonic()

    def loop(self):
        while self.running:
            time.sleep(0.02)
            if self.running and time.monotonic() - self.last > MOTOR_WATCHDOG:
                robot.stop()
                self.tripped += 1
                self.last = time.monotonic()

    def close(self):
        self.running = False


def run(seconds=30, drive=False, record=False, note="", show=True, obstacle_stop=True):
    """Control loop. drive=False: preview only (motors never move). record=True: save every frame and
    decision to runs/. The motors always stop at the end, also when the cell is interrupted."""
    if core is None:
        raise RuntimeError("run runner.load_core() first")
    if camera is None:
        raise RuntimeError("run runner.setup() first")
    robot.stop()
    nav = core.NavigationCoordinator()
    paused_total, pause_started = 0.0, None     # time spent stopped for obstacles (not seen by nav)
    LOG.clear()
    rec = _Recorder(note) if record else None
    start = time.monotonic()
    deadline = start + seconds
    previous_stamp = None
    next_display = 0.0
    display_period = 0.5 if drive else 0.1     # JPEG encoding is optional work; do less of it while driving
    i = 0
    dog = _Watchdog() if drive else None
    try:
        while time.monotonic() < deadline:
            sample = _latest["sample"]
            if sample is None:
                print("Stopped: no camera frame")
                break
            frame, captured_at = sample
            if time.monotonic() - captured_at > core.FRAME_TIMEOUT:
                print("Stopped: stale camera frame")
                break
            if captured_at == previous_stamp:          # wait for a new frame
                time.sleep(0.005)
                continue
            previous_stamp = captured_at

            t0 = time.monotonic()
            obs, overlay, green_mask = core.perceive(frame)
            now = time.monotonic()
            if now >= deadline or now - captured_at > core.FRAME_TIMEOUT:
                print("Stopped: deadline or slow image processing")
                break

            blocked = obstacle_stop and obstacles is not None and obstacles.is_blocked()
            if blocked:
                # Something lies in front of the robot: stand still until it is removed. The line-following
                # logic is not stepped meanwhile, and its clock is paused too, so a turn or gap crossing that
                # was under way carries on where it stopped instead of timing out (run 15:11).
                if pause_started is None:
                    pause_started = now
                left, right, state = 0.0, 0.0, "OBSTACLE_STOP"
            else:
                if pause_started is not None:
                    paused_total += now - pause_started
                    pause_started = None
                left, right, state = nav.step(obs, now - paused_total)
            if drive:
                robot.set_motors(left, right)
                dog.kick()

            p = obs.positions
            g = nav.green_turn
            row = (i, round(now - start, 3), round(1000.0 * (now - t0), 1), nav.active_controller, state,
                   obs.direction, g.gate, getattr(g, "state", ""), getattr(g, "direction", "") or "",
                   _r(p.get("near")), _r(p.get("middle")), _r(p.get("far")), _r(obs.junction_y),
                   round(float(left), 3), round(float(right), 3),
                   "" if obstacles is None or obstacles.probability is None else round(obstacles.probability, 3),
                   int(bool(blocked)))
            LOG.append(row)
            if rec is not None:
                rec.add(frame, row)
            if show and now >= next_display:
                _show(frame, obs, overlay, green_mask, state, left, right, nav.active_controller, g.gate, drive)
                next_display = now + display_period
            i += 1
            if nav.stopped:
                if not drive:            # recording only (e.g. obstacle data): keep recording, restart the logic
                    nav = core.NavigationCoordinator()
                    continue
                print("FINISH:" if nav.active_controller == "FINISHED" else "FAILURE:", state)
                break
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        if dog is not None:
            dog.close()
            if dog.tripped:
                print("Watchdog stopped the motors %d time(s) because the loop stalled." % dog.tripped)
        robot.stop()
        print("Run ended; motors stopped.")
        summarize()
        if rec is not None:
            rec.finish()


def preview(seconds=30):
    """Motors stay off: check what the robot sees and decides."""
    run(seconds=seconds, drive=False)


def drive(seconds=60, record=True, note=""):
    """The robot moves. record=True saves the run to runs/ (frames, decisions, annotated video, zip)."""
    run(seconds=seconds, drive=True, record=record, note=note)


def _r(v):
    return "" if v is None else round(float(v), 3)


def summarize():
    """Loop timing, then one line per change of controller / state / green gate."""
    rows = list(LOG)
    if len(rows) < 2:
        print("No log data.")
        return
    t = np.array([r[1] for r in rows])
    proc = np.array([r[2] for r in rows])
    period = np.diff(t)
    print("frames %d | loop %.1f Hz (max period %.0f ms) | processing mean %.1f ms, max %.1f ms"
          % (len(rows), 1.0 / period.mean(), 1000 * period.max(), proc.mean(), proc.max()))
    previous = None
    for r in rows:
        key = (r[3], r[4].split(":")[0], (r[6] or "").split(" ")[0])
        if key != previous:
            print("  #%-5d t=%6.2f  %-12s %-24s marker=%-7s gate=%-10s junction=%s"
                  % (r[0], r[1], r[3], r[4], r[5], r[6] or "-", r[12] if r[12] != "" else "-"))
            previous = key


# ------------------------------------------------------------------ recording
class _Recorder:
    """Saves every processed frame (JPEG) and its decision row; on finish writes note.txt, an annotated
    video and a zip for upload."""
    def __init__(self, note):
        self.name = time.strftime("run_%Y%m%d_%H%M%S")
        self.dir = os.path.join(RUNS_DIR, self.name)
        os.makedirs(self.dir)
        self.note = note
        self.file = open(os.path.join(self.dir, "log.csv"), "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(LOG_FIELDS)
        self.n = 0
        self.queue = None
        self.thread = None
        with open(os.path.join(self.dir, "note.txt"), "w") as f:
            f.write("%s\ncore %s\n" % (note, core.VERSION))
        print("Recording to", os.path.relpath(self.dir, HERE))

    def add(self, frame, row):
        # v18.22: frames are written by a background thread, so JPEG encoding no longer delays the loop
        if self.queue is None:
            import queue
            import threading
            self.queue = queue.Queue(maxsize=200)
            self.thread = threading.Thread(target=self._write_frames)
            self.thread.daemon = True
            self.thread.start()
        try:
            self.queue.put_nowait((os.path.join(self.dir, "%05d.jpg" % row[0]), frame))
        except Exception:                  # writer far behind: write this one here rather than lose it
            cv2.imwrite(os.path.join(self.dir, "%05d.jpg" % row[0]), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.writer.writerow(row)
        self.n += 1

    def _write_frames(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            cv2.imwrite(item[0], item[1], [cv2.IMWRITE_JPEG_QUALITY, 92])

    def finish(self):
        if self.queue is not None:
            self.queue.put(None)
            self.thread.join()
        self.file.close()
        if self.n == 0:
            shutil.rmtree(self.dir, ignore_errors=True)
            print("Nothing recorded.")
            return
        try:
            write_annotated_video(self.dir)
        except Exception as e:          # the recording itself is what matters; never lose it over the video
            print("annotated video failed:", e)
        archive = shutil.make_archive(self.dir, "zip", self.dir)
        # v18.14: keep only the zip (the folder doubled the space used). The folder is only deleted once the
        # zip is complete, so a crash during the run still leaves the frames in the folder.
        if KEEP_RUN_FOLDERS:
            print("Saved %d frames -> %s" % (self.n, os.path.relpath(archive, HERE)))
            return
        try:
            import zipfile
            with zipfile.ZipFile(archive) as z:
                complete = z.testzip() is None and len(z.namelist()) >= self.n
        except Exception:
            complete = False
        if complete:
            shutil.rmtree(self.dir, ignore_errors=True)
            print("Saved %d frames -> %s  (folder removed; annotated.mp4 is inside the zip)"
                  % (self.n, os.path.relpath(archive, HERE)))
        else:
            print("Zip could not be verified; kept the folder %s" % os.path.relpath(self.dir, HERE))


def write_annotated_video(run_dir, fps=20):
    """Camera frames with the three bands, the detected line points, state, wheel commands and markers."""
    rows = list(csv.DictReader(open(os.path.join(run_dir, "log.csv"))))
    bands = getattr(core, "BANDS", [("near", 0.72, 0.88), ("middle", 0.54, 0.70), ("far", 0.36, 0.52)])
    S = 448
    vw = cv2.VideoWriter(os.path.join(run_dir, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (S, S))
    for r in rows:
        img = cv2.imread(os.path.join(run_dir, "%05d.jpg" % int(r["i"])))
        if img is None:
            continue
        img = cv2.resize(img, (S, S))
        for name, top, bottom in bands:
            cv2.rectangle(img, (0, int(top * S)), (S - 1, int(bottom * S)), (255, 200, 0), 1)
            v = r.get(name, "")
            if v != "":
                cv2.circle(img, (int(S * (1 + float(v)) / 2), int((top + bottom) / 2 * S)), 6, (255, 0, 255), -1)
        lines = ["#%s t=%s  %s" % (r["i"], r["t"], r["state"]),
                 "L=%s R=%s  marker=%s  gate=%s" % (r["left"], r["right"], r["marker"], r.get("gate", "")),
                 "green: %s %s" % (r["green_state"], r["green_dir"])]
        for k, txt in enumerate(lines):
            cv2.putText(img, txt, (6, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, txt, (6, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        vw.write(img)
    vw.release()


def list_runs():
    """Recorded runs, newest last, with their notes."""
    if not os.path.isdir(RUNS_DIR):
        print("no runs yet")
        return []
    import zipfile
    names = sorted(set(d[:-4] if d.endswith(".zip") else d for d in os.listdir(RUNS_DIR)
                       if d.startswith("run_") and (d.endswith(".zip") or os.path.isdir(os.path.join(RUNS_DIR, d)))))
    for d in names:
        p = os.path.join(RUNS_DIR, d)
        n, note = 0, ""
        try:
            if os.path.isdir(p):
                n = len([f for f in os.listdir(p) if f.endswith(".jpg")])
                if os.path.exists(os.path.join(p, "note.txt")):
                    note = open(os.path.join(p, "note.txt")).readline().strip()
            else:
                with zipfile.ZipFile(p + ".zip") as z:
                    n = len([f for f in z.namelist() if f.endswith(".jpg")])
                    if "note.txt" in z.namelist():
                        note = z.read("note.txt").decode("utf-8", "replace").splitlines()[0]
        except Exception as e:
            note = "(unreadable: %s)" % e
        print("%-24s %5d frames  %s" % (d, n, note))
    return names


# ------------------------------------------------------------------ calibration (the robot moves)
def drive_test(command=0.12, seconds=3.0):
    """Straight run at a raw motor command: measure the distance; speed = distance / seconds.
    Measured so far: 0.12 -> 37.5 cm in 3 s (125 mm/s), 0.20 -> 77 cm in 3 s (257 mm/s)."""
    try:
        robot.set_motors(command, command)
        time.sleep(seconds)
    finally:
        robot.stop()


def spin_test(seconds=2.15):
    """Spin in place at GREEN_TURN_SPEED for a fixed time; measure the angle turned and set
    ROTATION_TIME_360 = seconds * 360 / angle in jetbot_core_v18.py."""
    try:
        robot.set_motors(-core.GREEN_TURN_SPEED, core.GREEN_TURN_SPEED)
        time.sleep(seconds)
    finally:
        robot.stop()


def deadband_test(commands=(0.04, 0.05, 0.06, 0.07, 0.08)):
    """Get moving at 0.15, then drop to each command: the smallest that KEEPS the robot moving."""
    try:
        for c in commands:
            print(c)
            robot.set_motors(0.15, 0.15)
            time.sleep(0.4)
            robot.set_motors(c, c)
            time.sleep(1.0)
            robot.stop()
            time.sleep(0.5)
    finally:
        robot.stop()


def cleanup():
    """Stop the motors and release the camera (run before shutting down the kernel)."""
    robot.stop()
    if obstacles is not None:
        obstacles.stop()
    camera.unobserve(_receive_frame, names="value")
    if _camera_link is not None:
        _camera_link.unlink()
    camera.stop()
    print("Motors stopped, camera released.")
