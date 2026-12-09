"""JetBot line follower v18 - the ALGORITHM only: every parameter, the perception and the controllers.

This is the file you tune. The notebook (v18_jetbot.ipynb) reloads it each time you run its "Load the
algorithm" cell, so: edit -> save -> re-run that cell -> drive. There are no JetBot hardware imports here
(the camera / motors / recording live in runner.py), so replay.py and the simulator can run this file too.

Changes on top of v18 (each found from a recorded run):
  18.14-d (track_a, 2026-12-09): a black-line pivot also ends when the near band is within 0.30 of centre
         and the middle band sees the next bend on the other side (zig-zag tip and square wave: the middle
         band never centred, so the robot spun past the line; runs 14:57, 14:59, 15:03).
  18.14-c (track_a, 2026-12-08) = v18.14 plus:
         - finish needs red AND silver (from v18.18): the straight drive over the red only ends in a stop if
           the foil was seen close ahead (2 frames); red alone (a red object) is forgotten, the robot goes
           back to following the line and ignores red for 1.5 s.
         - square-wave corner (from v18.22): also pivot when the near band is empty and the middle band sees
           the line at >= 0.75 to one side for 3 frames.
         - dashed section with side dashes (from v18.20, softened): a separate tape piece running parallel
           to our line 20-60 mm to the side switches on "dash mode" for 0.8 s. In dash mode the robot follows
           the general path of all the pieces it sees, with the steering error capped at DASH_ERROR_MAX
           (0.12), and never pivots; where the tape under it ends, the gap logic drives straight on.
         - gap approach judged on near/middle only, GAP_ALIGNMENT 0.35 (from v18.19).
         - loop corner (from v18.21): a green marker may interrupt a black-line pivot only while the near
           band is still centred; a corner pivot is finished before the marker turn starts.
  v18.14 Finish approach: once the robot is on the red paper (confirmed, or red under it and the line gone),
         it drives straight on (FINISH_APPROACH) instead of searching for the ended line (run 07:58: it turned
         left on the red and stopped with "turn timed out"). It stops when the foil is confirmed, or
         FINISH_PAST_RED_TIME after the red has left the view (the crumpled foil may not be recognised).
         Verified on the robot in run 08:24 (stopped straight on the foil). Korean comments translated.
         (v18.15 dynamic speed was tried and reverted: slower overall on the robot.)
  v18.13 Test candidate: a LEFT/RIGHT turn starting with a line already near centre may use a short,
         coherent approach-to-turn trace as crossing evidence. Both measured bands must keep sweeping
         together across centre for two frames. Evidence expires on gaps, missing/split bands or jumps.
         The existing minimum turn time, hard timeout, normal exit path and BOTH/U-turn are unchanged.
         This is logged-position validation only, not proof of correct physical branch selection.
  v18.12 Conservative test candidate for layout A, attempt 7 (core 18.11): through-line refinement is
         restricted to the already selected contour, so a disconnected stroke cannot replace it.
         All controllers, motor parameters, marker/finish/gap logic and safety-stop timing are unchanged.
         Original camera frames are not supplied for this run; raw-frame replay and hardware validation
         remain required. This is not a verified course-completion result.
  v18.1  GREEN_ADVANCE_MAX_TIME: if a green-marker advance lasts 0.8 s, assume the axle is over the
         junction and turn. (Attempt 1: crossbar tracking lost on an angled approach -> drove ~10 cm past
         the junction, the turn found nothing and spun ~180 deg.)
  v18.2  CHASSIS_BOXES: the wheel guards at the bottom corners of the image are always dark; they are no
         longer read as tape. (Attempts 2 and 4: "line" at +0.66 with no line in view.)
         Band continuity: the middle/far bands take the blob closest to the line in the band below, and
         the near band stays on last frame's line while plainly following. (Attempt 4: middle/far jumped to
         the other side of the loop and the robot drove straight off it.)
  v18.3  GREEN_CROSS_MIN_TIME: a green turn may end on the "new line crossed the centre" check after
         ~0.13 s (was the full GREEN_TURN_MIN_TIME, ~0.32 s). (Attempts 3 and 5: after the square wave the
         robot reached the right-marker junction at an angle; the new line crossed the centre after ~50 deg,
         too early to count, and the robot spun on into a U-turn.)
  v18.4  GREEN_ADVANCE_MAX_TIME 0.8 -> 0.55 s. (Attempt 6: in the loops, the curved sides give extra
         crossbar strokes, the advance tracked the wrong one and drove to the 0.8 s cap -> overshoot before
         turning into the zig-zag and at the chained markers. Over all 44 recorded advances: the capped ones
         now end after ~0.64 s instead of ~0.87 s; no normal advance changes by more than 0.08 s.)
  v18.5  crossbar_ahead_of_marker(): a marker also counts as "before its junction" when the tape is right in
         front of it along the approach line, whatever the crossbar's tilt. (Attempt 7: coming out of the
         zig-zag at a steep angle, the loop's bottom side looked ~45 deg tilted, the crossbar check found
         nothing, the LEFT marker was ignored until the trace slid onto another line and read it as RIGHT.)
  v18.6  Finish check is skipped while the robot is pivoting (rotating()). (Attempt 8: right after the gap,
         mid green-RIGHT turn, the red finish tape further ahead swept through the view and a glare patch
         passed for foil, so the robot "finished" and stopped.)
         Early corner pivot: middle band >= 0.65 on the new stroke and near band >= 0.15 the same way for 2
         frames starts the pivot (was near >= 0.40 for 3 frames). (Attempt 9: in the square-wave section the
         pivot began only once the corner was under the camera, ~2 cm late, and the robot overshot each
         corner. Over 54 recorded corner pivots the new rule fires ~4 frames earlier and nowhere else.)
  v18.7  Marker past the junction misread as RIGHT at the crossroads after the loop (attempt 10 -> right
         turn + chained left = U-turn). Two holes: crossbar_above() accepted a fisheye-tilted stroke that was
         above the marker at the marker but BELOW it at the approach line (now must be above at both), and
         crossbar_ahead_of_marker()'s line-side ray drifted onto the approach line itself (now only the
         centre ray and the outer ray count, and both must hit).
  v18.8  Green turns ended late and over-rotated: after every recorded green turn the line kept drifting
         to the other side (camera lag + the robot still rotating). The end checks now use near/middle
         extrapolated GREEN_EXIT_LEAD (0.15 s) along their sweep; over 60 recorded turns they end ~3-4
         frames earlier. A new line already on the turning side during the ramp now counts as "seen ahead",
         so its crossing ends the turn (attempt 12, before the 4th loop: the robot had curved toward the
         new line during the advance, the crossing was never registered and it spun ~200 deg).
         Gap crossing drives with a fixed GAP_TRIM instead of the saved steering, which curved it left.
  v18.9  Chained markers: votes for the next junction's marker seen late in a turn are kept when the turn
         ends (no cooldown), and are collected from 45 % of the turn (was 60 %). v18.8's earlier turn end
         left too little time to confirm them (attempt 15: the RIGHT marker of the left-right pair before
         the 3rd loop was missed). Over all recordings no chained turn is lost and none is added wrongly.
         Crossbar tracking during the advance: once the crossbar is low (>= 0.65) and jumps more than 0.15
         in one frame, the nearest stroke below is accepted (JUNCTION_TRACK_STEP_MAX). (Attempts 13-14:
         at the T before the dashed lines tracking was lost at 0.73 and the advance ran to the 0.55 s cap,
         turning right late; now it turns as the crossbar leaves the image, ~7 frames earlier.)
  v18.10 Finish: red only counts once its lower edge reaches FINISH_RED_NEAR_Y (0.85), i.e. the robot is
         driving onto the paper. (Attempt 16: red paper seen ahead/aside at the crossroads + glare read as
         foil -> stopped early.) In the simulator the stop comes ~0.5 s later, on the finish tile.
         Near-band jump: while following, if the only tape left in the near band is more than NEAR_JUMP_MAX
         (half the image width) from where the line was, the line is reported lost and the robot searches
         toward the side it was last seen on. (Attempt 18: at a left corner of the 3rd loop the near band
         jumped -0.95 -> +0.80 onto the loop's other side and the robot turned right off the course.)
  v18.11 Undoes v18.9's GREEN_CHAIN_START 0.45 (back to 0.6): it let the marker being turned at be counted
         as the NEXT marker. Instead, during the whole turn a marker reading the OTHER way than the turn is
         remembered for the chain. (Attempt 19: the RIGHT marker after the LEFT before the 3rd loop was only
         readable for a frame at the start of the turn.) Chain votes carried past the turn are dropped as
         soon as a fresh reading disagrees (a carried LEFT had tied with the next marker's RIGHT).
         runner.py: motor watchdog stops the motors if the loop stalls > 0.2 s (attempt 20: a 0.46 s stall
         mid-pivot over-rotated the robot and the next marker was seen for only one frame).
"""
VERSION = "18.14-d"

import time, csv
from collections import deque, namedtuple
import cv2
import numpy as np

# -------------------- parameters
# === PARAMETERS BEGIN ===
# All tuning values live in this cell. Re-run it after changing anything (no other cell needs re-running,
# except that controller objects are rebuilt at the start of every drive() call anyway).

# ---------------------------------------------------------------- motors
BASE_SPEED = 0.12
CURVE_SPEED = 0.12
MIN_DRIVE_SPEED = 0.12      # lowest command that still reliably moves the robot
MAX_SPEED = 0.25
KP = 0.14
TURN_SPEED = 0.15           # black-line pivot, outer wheel
GREEN_TURN_SPEED = 0.15     # green turn, both wheels (one reversed)
GREEN_TURN_SLOW_SPEED = 0.10  # lowest speed that still reliably rotates in place
PIVOT_INNER_RATIO = -0.6    # inner wheel reverses at 60 % -> rotation near the axle

# ---------------------------------------------------------------- measured geometry / timing
ROTATION_TIME_360 = 2.15    # CALIBRATE with spin_test(): seconds per full in-place turn at GREEN_TURN_SPEED
FRAME_TIMEOUT = 0.5         # stop if the newest camera frame is older than this

# Derived
QUARTER_TURN_TIME = ROTATION_TIME_360 / 4.0
# Black-line pivot rotates slower: wheel-speed difference is (1 - ratio)*TURN_SPEED instead of 2*GREEN_TURN_SPEED
LINE_PIVOT_TIME_360 = ROTATION_TIME_360 * (2.0 * GREEN_TURN_SPEED) / ((1.0 - PIVOT_INNER_RATIO) * TURN_SPEED)

# ---------------------------------------------------------------- perception: black line
BLACK_THRESHOLD = 70
BANDS = [("near", 0.72, 0.88), ("middle", 0.54, 0.70), ("far", 0.36, 0.52)]
CROSS_BAND_WIDTH = 0.40     # contour wider than this fraction of the image = horizontal stroke in the band
STROKE_FILL = 0.85          # a column black over this fraction of the band height belongs to the through-line
CROSS_ROW_FRACTION = 0.25   # a row with more black than this fraction of width belongs to a horizontal stroke
CROSS_MIN_ROWS = 3
CROSS_SEARCH = (0.30, 0.95)
# v16: crossbars seen at an angle (robot not square to the junction) are found by repeating the row test
# on the mask rotated by these angles (degrees). Larger angles risk reading the robot's own line as a crossbar.
JUNCTION_ANGLES = (0, -15, 15, -30, 30)
CROSS_MAX_ROWS_TILTED = 0.20  # a tilted "stroke" thicker than this fraction of height is the line itself, not a crossbar
JUNCTION_MERGE = 0.05         # strokes closer than this (fraction of height) are the same crossbar

# ---------------------------------------------------------------- perception: green markers
GREEN_LOWER = np.array([35, 70, 50], dtype=np.uint8)
GREEN_UPPER = np.array([90, 255, 255], dtype=np.uint8)
GREEN_MIN_AREA = 40
GREEN_MAX_AREA = 3000
GREEN_ROI_TOP = 0.45
GREEN_ROI_BOTTOM = 0.92
GREEN_TRIGGER_Y = 0.65
GREEN_SIDE_MARGIN = 8.0
GREEN_MAX_SIDE_DISTANCE = 65.0
GREEN_PAIR_Y_TOLERANCE = 0.15
# v15: a marker belongs to the nearest crossbar ABOVE it, which must be within this fraction of image height.
# (v13 used the lowest stroke in view, so the old line lying across the bottom after a turn hid every marker.)
GREEN_JUNCTION_MAX_GAP = 0.22
# v16: left/right is judged against the approach line traced up from the bottom of the image
GREEN_TRACE_START = 0.92      # row where the trace starts
GREEN_TRACE_MAX_WIDTH = 0.30  # wider black runs are crossbars, not the line
GREEN_TRACE_MAX_STEP = 8      # px the line may shift between traced rows (every 2nd row)
GREEN_TRACE_MAX_MISSES = 8    # rows without the line before giving up
GREEN_AHEAD_SEARCH = 18       # v18.5: px ahead of the marker's edge to look for its crossbar's tape
GREEN_TRACE_MARGIN = 10       # px: trace up to just above the highest marker

# ---------------------------------------------------------------- perception: finish (red band, then silver foil)
FINISH_RED_MIN_COVERAGE = 0.30
FINISH_SILVER_MIN_COVERAGE = 0.48
FINISH_ROW_MIN_PIXELS = 3
FINISH_ROI_TOP = 0.42
FINISH_ROI_BOTTOM = 0.96
FINISH_SEQUENCE_TIMEOUT = 3.0
# v15: stop only when the foil reaches the robot: its lowest edge must be at or below this image row
# (near band is 0.72-0.88). Then drive straight FINISH_ROLL_TIME more (0 = stop at once) if the robot
# should end further onto the foil.
FINISH_STOP_Y = 0.80
FINISH_RED_NEAR_Y = 0.85        # v18.10: red band's lower edge must reach this row (robot is on the paper)
FINISH_ROLL_TIME = 0.0
FINISH_RED_CONFIRM_FRAMES = 3
FINISH_SILVER_CONFIRM_FRAMES = 2
FINISH_CENTER_COVERAGE = 0.65
# v18.14: once the robot is on the red paper, the black line has ended. Instead of searching for it (which
# turned the robot left before it stopped), drive straight on until the foil is confirmed under the robot.
FINISH_PAST_RED_TIME = 0.6     # s after the red leaves the bottom of the view -> on the foil: stop
FINISH_APPROACH_TIMEOUT = 4.0
FINISH_RED_IGNORE_TIME = 1.5    # (v18.18) after a red object turned out not to be the finish, ignore red this long   # s of straight driving at most (the red paper is about one tile long)

# ---------------------------------------------------------------- black-line controller
TURN_ENTER = 0.55
TURN_EXIT = 0.22
TURN_EXIT_NEXT_BEND = 0.30     # (18.14-d) pivot end when the next bend (other side) is already in view
TURN_EXIT_MIDDLE = 0.35     # middle band need only be roughly aligned; the next bend may already be visible
LOOKAHEAD_GAIN = 0.40
ZIGZAG_SPREAD = 0.60        # near and far on opposite sides by this much = two bends in view
STEERING_FILTER_ALPHA = 0.55  # light smoothing; lower is smoother but slower to react
BAND_WEIGHTS = {"near": 0.45, "middle": 0.35, "far": 0.20}
TURN_PROGRESS = 0.03
TURN_STALL_TIMEOUT = 0.8    # fail only if the error stops shrinking for this long
TURN_HARD_TIMEOUT = 0.5 * LINE_PIVOT_TIME_360   # never rotate more than ~180 degrees
SEARCH_TIMEOUT = LINE_PIVOT_TIME_360 / 3.0      # search up to ~120 degrees

DASH_OFFSET_MM = 20.0            # v18.20: a separate tape piece this far to the side of our line is a decoy
DASH_OFFSET_MAX_MM = 60.0        # v18.20: ...but not further (that is another part of the course, or a corner)
DASH_GAP_TOL_MM = 22.0           # v18.20: crossing a gap next to decoys, new tape must be this close to our old line
DASH_PARALLEL_DEG = 25.0
DASH_MODE_TIME = 0.8             # s: dash mode lasts this long after the last side dash was seen
DASH_ERROR_MAX = 0.12            # steering error cap in dash mode (follow the dashes, no sharp turns)         # v18.20: decoy dashes run parallel to our line; a corner leaves at an angle
NEAR_JUMP_MAX = 1.0              # v18.10: near-band jump (of 2.0 image width) that means "our line is gone"
LINE_CENTER_LIMIT = 0.22         # near + middle centred -> ignore the far band (side branches)
LINE_MIDDLE_CENTER_LIMIT = 0.35
LINE_TURN_NEAR_MIN = 0.40        # a pivot needs near AND middle on the same side...
LINE_TURN_MIDDLE_MIN = 0.20
LINE_TURN_CONFIRM_FRAMES = 3     # ...for this many frames
LINE_TURN_NEAR_ONLY_MIN = 0.70   # corner where the middle band is empty
LINE_TURN_NEAR_ONLY_FRAMES = 5
LINE_PENDING_ERROR_LIMIT = 0.30  # steering limit while a pivot is not yet confirmed
# v18.6: square corner seen early. The middle band already lies on the new stroke while the near band is only
# starting to bend toward it. Waiting for near >= LINE_TURN_NEAR_MIN let the robot drive ~2 cm past the corner.
LINE_TURN_EARLY_NEAR_MIN = 0.15
LINE_TURN_EARLY_MIDDLE_MIN = 0.65
LINE_TURN_EARLY_FRAMES = 2
LINE_TURN_MIDDLE_ONLY_MIN = 0.75    # (v18.22) corner where the near band is empty and the line is far to the side
LINE_TURN_MIDDLE_ONLY_FRAMES = 3    # in the middle band (square wave: the robot drove past it)

# ---------------------------------------------------------------- gap crossing
GAP_SPEED = BASE_SPEED
GAP_TIMEOUT = 2.3
GAP_STEER_LIMIT = 0.015
# v18.8: the gap was driven with the steering saved from the last straight frames (~-0.011, i.e. slightly
# left) and every recorded gap ended with the line 0.3-0.5 to the RIGHT: the robot curved left across the gap.
# That saved steering mostly holds a camera/line offset, not a motor imbalance, so the gap now uses a fixed
# trim instead. Positive = steer right. Robot still exits gaps with the line on the right -> raise; left -> lower.
GAP_TRIM = 0.004
GAP_APPROACH_FRAMES = 3
GAP_APPROACH_MAX_AGE = 0.6
GAP_ALIGNMENT = 0.35            # track_a: was 0.25 (layout B offset gap; from v18.19)
GAP_STRAIGHT_SPREAD = 0.12
GAP_CONFIRM_FRAMES = 2

# ---------------------------------------------------------------- green markers: confirmation
# v14: votes are counted over a short TIME window instead of "3 of the last 5 frames", and are not thrown
# away while the line controller is briefly busy. A marker seen right after a previous turn is only in the
# trigger zone for a few frames, which the old 3-of-5 rule plus a 0.4 s blind cooldown could not catch.
GREEN_VOTE_WINDOW_TIME = 0.30   # seconds of history that count
GREEN_VOTES_NEEDED = 2          # frames of the same direction inside that window
GREEN_COOLDOWN = 0.15           # after a green turn, ignore markers this long (was 0.4)
GREEN_BOTH_UPGRADE = 2          # BOTH frames seen early in the advance that turn LEFT/RIGHT into a U-turn
GREEN_RECHECK_TIME = 0.20       # how long into the advance the BOTH upgrade is allowed
# v17: when two junctions are very close, the next marker is only visible while the current turn is still
# running. Valid markers seen after this much of the turn are remembered; if they confirm a direction when the
# turn ends, the next maneuver starts immediately (no cooldown).
GREEN_CHAIN_START = 0.6         # fraction of the expected turn time after which markers are remembered
JUNCTION_REACQUIRE = 0.15       # chained advance: how far the crossbar may have moved while the robot rotated

# ---------------------------------------------------------------- green markers: advance to the junction
GREEN_ADVANCE_SPEED = 0.12
GREEN_ADVANCE_STEER = 0.02
JUNCTION_NEAR_Y = 0.75          # crossbar must have come this low before its disappearance counts
JUNCTION_EXIT_Y = 0.90          # ...or reached this row
# v15: the advance follows the marker's own crossbar, ignoring other strokes (e.g. the line just turned off)
JUNCTION_TRACK_BACK = 0.05      # tracked crossbar may appear to move up this much (noise)
JUNCTION_TRACK_STEP = 0.15      # ...or down this much between frames
JUNCTION_TRACK_STEP_MAX = 0.25  # v18.9: if nothing is within that, the nearest stroke this far below...
JUNCTION_FAST_Y = 0.65          # ...but only once the tracked crossbar is this low (where it moves fastest)
GREEN_PASS_FRAMES = 2           # frames the crossbar must read as "under the camera"
GREEN_NO_JUNCTION_WAIT = 0.30   # crossbar never seen while advancing: assume already under the camera
GREEN_ADVANCE_TIMEOUT = 2.0
GREEN_ADVANCE_MAX_TIME = 0.55   # v18.4 (was 0.8): good advances take 0.36-0.70 s (most ~0.45); lost tracking runs to this
CHASSIS_BOXES = [(35, 190, 55, 224), (176, 186, 200, 224), (0, 214, 8, 224)]   # v18.2: chassis (x0, y0, x1, y1), 224x224 frame
# v14: extra straight driving after the crossbar leaves the image (was CAMERA_BLIND_TIME = 0.12).
# The turn ramp below still rolls forward for about half of GREEN_TURN_RAMP_TIME, and the robot no longer
# stops first, so the old value overshot. Overshoots -> lower it; pivots short of the junction -> raise it.
GREEN_POST_JUNCTION_TIME = 0.04

# ---------------------------------------------------------------- green markers: the turn itself
GREEN_TURN_RAMP_TIME = 0.12     # blend from forward driving into the in-place turn
GREEN_TURN_MIN_TIME = 0.6 * QUARTER_TURN_TIME
GREEN_TURN_TIMEOUT = 2.5 * QUARTER_TURN_TIME
UTURN_MIN_TIME = 0.75 * 2 * QUARTER_TURN_TIME
UTURN_TIMEOUT = 2.0 * 2 * QUARTER_TURN_TIME
GREEN_REACQUIRE_FRAMES = 3      # line centred for this many frames = turn finished
# v18: if the axle is not exactly over the junction, the new line sweeps through the view diagonally and is
# never "centred" in near AND middle at once, so the robot spun past it. The turn now also ends when the new
# line, first seen ahead of the centre in the turning direction, has crossed the centre.
GREEN_AHEAD_MIN = 0.25          # line this far ahead (turning side) = the new line is approaching
GREEN_CROSS_TOL = 0.05          # ...and is "crossed" once it is within this of the centre or past it
GREEN_CROSS_FRAMES = 2          # frames the crossing must hold (rejects a single noisy frame)
GREEN_CROSS_MIN_TIME = 0.25 * QUARTER_TURN_TIME   # v18.3: crossing may end a turn this early (~0.13 s)
GREEN_ENTRY_MAX_GAP = 0.12      # v18.13: discard entry evidence across a control-loop gap
GREEN_ENTRY_MAX_STEP = 0.25     # maximum measured per-band change between entry samples
GREEN_ENTRY_JITTER = 0.02       # tolerate small motion against the expected sweep
GREEN_ENTRY_MIN_SPAN = 0.04    # three approach readings must span at least this many seconds
GREEN_ENTRY_CROSS_HOLD = 0.12   # hold a confirmed early crossing only until the existing minimum
# v18.8: the camera image lags and the robot keeps rotating briefly after the turn command stops, so every
# green turn ended ~0.15 s late and over-rotated (after a RIGHT turn the line drifted to -0.2..-0.35). The end
# checks now use each band's position PREDICTED this far ahead from its current sweep rate.
GREEN_EXIT_LEAD = 0.15          # s; over-rotation -> raise, stops short of the line -> lower
GREEN_EXIT_SAME_LINE = 0.30     # near and middle within this = one line; otherwise no extrapolation
GREEN_EXIT_RATE_MAX = 3.0       # |band sweep rate| used for the prediction is capped (band jumps are not sweeps)
GREEN_SLOW_ZONE = 0.6           # line within this offset in near or middle -> slow down
FEEDFORWARD_FRACTION = 0.75     # fraction of the expected angle done fast, open-loop
# === PARAMETERS END ===


def clamp(value, low, high):
    return max(low, min(high, value))

# -------------------- perception
Observation = namedtuple("Observation",
                         "positions direction junction_y zone_markers markers crossing finish "
                         "junctions marker_junction_y junction_lines")
# junctions         : every crossbar in view, as y fractions where it meets the line, top -> bottom
# junction_y        : the lowest of them (None if none)
# marker_junction_y : the crossbar the valid green marker(s) belong to (None if no valid marker)
# junction_lines    : v16 - each crossbar as (y at image centre in px, slope); crossbars may be tilted

def detect_green(hsv, height):
    colour = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    kernel = np.ones((3, 3), dtype=np.uint8)
    colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, kernel)
    colour = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, kernel)
    roi = colour.copy()
    roi[:int(height * GREEN_ROI_TOP), :] = 0
    roi[int(height * GREEN_ROI_BOTTOM):, :] = 0
    contours = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    markers = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if not GREEN_MIN_AREA <= area <= GREEN_MAX_AREA or h == 0 or not 0.4 <= w / float(h) <= 2.5:
            continue
        m = cv2.moments(contour)
        if m["m00"] <= 0:
            continue
        markers.append(dict(x=m["m10"] / m["m00"], y=m["m01"] / m["m00"], area=area, box=(x, y, w, h)))
    markers.sort(key=lambda item: item["area"], reverse=True)
    return markers, colour, roi

def through_line_x(strip):
    """Column of the vertical through-line in a band that also contains a horizontal stroke, or None."""
    black = strip > 0
    height, width = black.shape

    # 1. Straight vertical stroke: columns that are black over (almost) the whole band height.
    fill = black.mean(axis=0)
    cols = np.flatnonzero(fill >= STROKE_FILL)

    if cols.size:
        runs = np.split(
            cols, np.flatnonzero(np.diff(cols) > 1) + 1
        )
        return float(max(runs, key=len).mean())

    # 2. Slightly slanted through-line: match line ends at the top and bottom of the band.
    if height < 8:
        return None

    edge_rows = max(2, height // 8)
    max_line_width = 0.25 * width

    def edge_runs(edge):
        cols = np.flatnonzero(edge.mean(axis=0) >= 0.75)
        if cols.size == 0:
            return []

        runs = np.split(
            cols, np.flatnonzero(np.diff(cols) > 1) + 1
        )

        # A broad horizontal branch is not a through-line endpoint.
        return [
            r for r in runs
            if 2 <= len(r) <= max_line_width
        ]

    top_runs = edge_runs(black[:edge_rows])
    bottom_runs = edge_runs(black[-edge_rows:])

    if not top_runs or not bottom_runs:
        return None

    y_top = (edge_rows - 1) / 2.0
    y_bottom = height - 1 - y_top
    rows = np.arange(height)
    candidates = []

    for bottom in bottom_runs:
        for top in top_runs:
            x_bottom = float(bottom.mean())
            x_top = float(top.mean())

            slope = (x_bottom - x_top) / (y_bottom - y_top)

            # Only handle modest tilt here.
            # Strong bends remain with the existing corner logic.
            if abs(slope) > 0.8:
                continue

            xs = x_top + slope * (rows - y_top)
            supported = np.zeros(height, dtype=bool)

            # Small tolerance for image noise and tape edges.
            for offset in (-2, -1, 0, 1, 2):
                xi = np.rint(xs + offset).astype(int)
                valid = (xi >= 0) & (xi < width)
                supported[valid] |= black[rows[valid], xi[valid]]

            coverage = float(supported.mean())

            # Require a connected-looking path across almost all rows.
            if coverage < STROKE_FILL:
                continue

            midpoint = x_top + slope * (
                (height - 1) / 2.0 - y_top
            )
            candidates.append((coverage, midpoint))

    if not candidates:
        return None

    # Several plausible paths disagree: give up and let the caller use the centroid.
    centers = [candidate[1] for candidate in candidates]
    if max(centers) - min(centers) > 0.08 * width:
        return None

    return float(max(candidates, key=lambda item: item[0])[1])

def find_junctions(mask, height, width, ref_x):
    """Crossbars, corners and leftover line segments, including TILTED ones.

    v16: when the robot meets a junction at an angle (e.g. coming off a zig-zag) the crossbar is diagonal in
    the image, and no single row is mostly black. The mask is therefore also rotated by a few angles and the
    same row test is repeated (a projection at several angles). Each stroke becomes a straight line
    y = y0 + slope * (x - width/2) in the original image.
    Returns (lines, ys): lines as (y0 px, slope); ys = where each line crosses column ref_x, as fractions."""
    centre = (width / 2.0, height / 2.0)
    r0, r1 = int(CROSS_SEARCH[0] * height), int(CROSS_SEARCH[1] * height)
    lines = []
    for angle in JUNCTION_ANGLES:
        if angle == 0:
            rotated = mask
        else:
            M = cv2.getRotationMatrix2D(centre, angle, 1.0)
            rotated = cv2.warpAffine(mask, M, (width, height), flags=cv2.INTER_NEAREST)
        counts = (rotated[r0:r1] > 0).sum(axis=1)
        rows = np.flatnonzero(counts > CROSS_ROW_FRACTION * width)
        if rows.size == 0:
            continue
        max_rows = height if angle == 0 else CROSS_MAX_ROWS_TILTED * height
        for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            if not CROSS_MIN_ROWS <= len(run) <= max_rows:
                continue
            yr = r0 + float(run.mean())
            if angle == 0:
                lines.append((yr, 0.0))
                continue
            # map the horizontal line y = yr of the rotated mask back into the original image
            inv = cv2.invertAffineTransform(M)
            (xa, ya), (xb, yb) = [inv.dot([x, yr, 1.0]) for x in (0.0, width - 1.0)]
            slope = (yb - ya) / (xb - xa)
            lines.append((ya + slope * (width / 2.0 - xa), slope))
    # the same stroke is usually found at neighbouring angles: keep one per position along the line
    lines.sort(key=lambda l: l[0] + l[1] * (ref_x - width / 2.0))
    merged = []
    for line in lines:
        y = line[0] + line[1] * (ref_x - width / 2.0)
        if merged and y - (merged[-1][0] + merged[-1][1] * (ref_x - width / 2.0)) < JUNCTION_MERGE * height:
            if abs(line[1]) < abs(merged[-1][1]):     # prefer the least-rotated estimate
                merged[-1] = line
            continue
        merged.append(line)
    ys = [(l[0] + l[1] * (ref_x - width / 2.0)) / height for l in merged]
    return merged, ys

_LAST_NEAR_X = [None]
_DECOY_SEEN = [None]         # v18.20: time a decoy dash was last recognised (in detect_line), else None
_GAP_LINE = [None]           # v18.20: floor lateral (mm) of our line when a gap crossing started, else None
_NEAR_LATERAL = [None]       # v18.20: floor lateral (mm) of the near-band line in the latest frame
_NEAR_CONTINUITY = [False]   # v18.2: set by NavigationCoordinator.step: True while in plain FOLLOW   # v18.2: where the line was in the near band last frame (for band continuity)


# v18.20: image point -> floor point (camera model fitted to a real frame; same tables as the simulator)
GROUND_ROWS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
GROUND_COLS = [0, 28, 56, 84, 112, 140, 168, 196, 223]
GROUND_X = [   # forward mm from the wheel axle of image point (row, col)
    [60, 714, 428, 370, 366, 412, 619, 60, 60], [2796, 425, 320, 292, 290, 313, 395, 1166, 60],
    [610, 309, 259, 244, 243, 255, 296, 492, 60], [345, 242, 217, 208, 207, 214, 236, 313, 60],
    [252, 204, 189, 184, 184, 188, 200, 238, 631], [201, 177, 168, 165, 165, 168, 175, 194, 305],
    [168, 156, 152, 150, 150, 151, 155, 165, 205], [144, 140, 138, 138, 138, 138, 139, 143, 155],
    [124, 125, 126, 126, 126, 126, 125, 125, 122], [110, 114, 116, 117, 117, 116, 115, 111, 101],
    [98, 104, 107, 108, 108, 107, 105, 99, 84], [87, 96, 99, 101, 101, 100, 96, 89, 71],
    [78, 88, 92, 94, 94, 92, 89, 80, 59], [69, 80, 85, 87, 87, 85, 81, 71, 47],
    [60, 73, 78, 81, 81, 79, 74, 63, 36], [52, 66, 72, 75, 75, 73, 67, 55, 26],
    [44, 59, 66, 69, 69, 67, 61, 48, 16], [36, 53, 60, 63, 64, 61, 54, 40, 5]]
GROUND_Y = [   # mm to the LEFT of the robot's centre line
    [0, 544, 170, 51, -36, -145, -426, 0, 0], [3932, 315, 125, 39, -28, -108, -265, -1460, 0],
    [829, 225, 100, 32, -23, -87, -195, -597, 0], [457, 173, 82, 27, -19, -72, -153, -371, 0],
    [329, 145, 71, 24, -17, -63, -129, -279, -1636], [261, 125, 64, 22, -15, -56, -112, -226, -778],
    [218, 111, 57, 20, -14, -51, -100, -192, -522], [188, 100, 53, 18, -13, -46, -90, -168, -399],
    [166, 91, 48, 17, -12, -43, -82, -149, -323], [150, 84, 45, 16, -11, -40, -77, -136, -277],
    [138, 79, 43, 15, -11, -38, -72, -125, -246], [129, 74, 41, 14, -10, -36, -68, -117, -223],
    [121, 71, 39, 14, -10, -34, -65, -111, -206], [115, 67, 37, 13, -9, -33, -62, -105, -191],
    [110, 65, 36, 13, -9, -32, -59, -100, -182], [106, 63, 35, 12, -9, -31, -57, -97, -174],
    [103, 61, 34, 12, -8, -30, -56, -94, -169], [101, 60, 33, 12, -8, -29, -55, -92, -166]]
_GR, _GC = np.array(GROUND_ROWS, float), np.array(GROUND_COLS, float)


def _ground_maps(size=224):
    rows = (np.arange(size) + 0.5) / size
    cols = np.arange(size) * 224.0 / size
    def expand(table):
        table = np.array(table, float)
        tmp = np.array([np.interp(cols, _GC, table[i]) for i in range(len(_GR))])
        return np.array([np.interp(rows, _GR, tmp[:, j]) for j in range(size)]).T
    return expand(GROUND_X), expand(GROUND_Y)


GROUND_FX, GROUND_FY = _ground_maps()          # (forward, left) mm of every pixel of a 224x224 frame


def _floor_y(cx, y_row, width, height):
    """Lateral floor position (mm, left +) of image point (cx, y_row) and its forward distance (mm)."""
    col = min(223, max(0, int(cx * 224.0 / width)))
    row = min(223, max(0, int(y_row * 224.0 / height)))
    return float(GROUND_FY[row, col]), float(GROUND_FX[row, col])


def _piece_angle(labels, label, width, height):
    """Direction (deg from straight ahead, left +) of one tape piece on the floor, or None."""
    pts = np.argwhere(labels == label)
    if len(pts) < 12:
        return None
    pts = pts[:: max(1, len(pts) // 200)]
    rows = np.clip((pts[:, 0] * 224.0 / height).astype(int), 0, 223)
    cols = np.clip((pts[:, 1] * 224.0 / width).astype(int), 0, 223)
    fx, fy = GROUND_FX[rows, cols], GROUND_FY[rows, cols]
    ok = (fx > 0) & (fx < 400)
    if ok.sum() < 12:
        return None
    fx, fy = fx[ok] - fx[ok].mean(), fy[ok] - fy[ok].mean()
    cov = np.cov(np.vstack([fx, fy]))
    w, v = np.linalg.eigh(cov)
    d = v[:, int(np.argmax(w))]
    length, thickness = 3.46 * np.sqrt(w.max()), 3.46 * np.sqrt(max(w.min(), 0.0))
    if length < 25.0 or thickness > 35.0 or length < 2.0 * thickness:   # not a strip of tape (blob, shadow)
        return None
    return float(np.degrees(np.arctan2(d[1], d[0])))


def _is_decoy(labels, label, offset, line_angle, width, height):
    """v18.20: a separate tape piece beside our line that runs parallel to it = decoy dash."""
    if not DASH_OFFSET_MM < offset < DASH_OFFSET_MAX_MM:
        return False
    a = _piece_angle(labels, label, width, height)
    if a is None:
        return False
    diff = abs((a - line_angle + 90.0) % 180.0 - 90.0)
    return diff <= DASH_PARALLEL_DEG


def detect_line(frame, gray, green_colour):
    height, width = frame.shape[:2]
    _, mask = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    # dark green tape must never be mistaken for black tape
    mask[cv2.dilate(green_colour, np.ones((5, 5), np.uint8)) > 0] = 0
    # v18.2: the chassis / wheel guards are always dark in the same places: never read them as the line.
    # Only the steering bands use this; junction / marker logic gets the unmodified mask, as in v18.
    band_mask = mask.copy()
    for x0, y0, x1, y1 in CHASSIS_BOXES:
        band_mask[int(y0 * height / 224.0):int(y1 * height / 224.0), int(x0 * width / 224.0):int(x1 * width / 224.0)] = 0
    overlay = frame.copy()
    positions, crossing = {}, set()
    # v18.20: which tape pieces are connected (to tell a broken line's decoy dashes from our own line)
    # (on the full mask: blanking the chassis boxes can cut one tape into two pieces)
    labels = cv2.connectedComponents((mask > 0).astype(np.uint8))[1] if _NEAR_CONTINUITY[0] else None
    chosen = {}          # band -> (label, floor lateral mm, floor forward mm)
    for name, top, bottom in BANDS:
        y0, y1 = int(top * height), int(bottom * height)
        strip = band_mask[y0:y1, :]
        contours = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        positions[name] = None
        # v18.2 band continuity: of the tape-sized blobs in this band, take the one closest to the line in
        # the band below (near band: closest to last frame's near line), not simply the biggest one
        cands = []
        for c in contours:
            mm = cv2.moments(c)
            fr = cv2.contourArea(c) / float(strip.size)
            if 0.005 < fr < 0.80 and mm["m00"] > 0:
                cands.append((c, mm["m10"] / mm["m00"]))
        ref = None
        if name == "near":
            # near band: continuity only while plainly following; during green turns, pivots and searches a
            # NEW line must be able to take over, so there it is the biggest blob, as in v18
            ref = _LAST_NEAR_X[0] if _NEAR_CONTINUITY[0] else None
        else:
            below = positions.get("near") if name == "middle" else (positions.get("middle") if positions.get("middle") is not None else positions.get("near"))
            if below is not None:
                ref = width / 2.0 * (1.0 + below)
        if cands and _GAP_LINE[0] is not None:
            # v18.20: crossing a gap next to decoy dashes: only tape in line with where our line was counts
            yc = (y0 + y1) / 2.0
            cands = [t for t in cands if abs(_floor_y(t[1], yc, width, height)[0] - _GAP_LINE[0]) <= DASH_GAP_TOL_MM]
        if cands:
            if ref is None:
                contour = max((c for c, _ in cands), key=cv2.contourArea)
            else:
                contour, cx_best = min(cands, key=lambda t: abs(t[1] - ref))
                if labels is not None and name == "near":
                    # v18.20: broken line with decoy dashes beside it (layout B): our piece has ended and the
                    # closest tape is a separate dash well to the side. Report the line as lost, so the gap
                    # logic drives straight on instead of steering onto the decoy.
                    yc = (y0 + y1) / 2.0
                    bx, _, bw, _ = cv2.boundingRect(contour)
                    covers_ref = bx - 2 <= ref <= bx + bw + 2       # same tape still under the old position
                    jump = abs(_floor_y(cx_best, yc, width, height)[0] - _floor_y(ref, yc, width, height)[0])
                    # our piece is the tape just below the near band, under the old position; the candidate
                    # is a decoy only if it is a different piece (a zig-zag swings fast but stays one piece)
                    below_rows = labels[y1:min(height, int(0.96 * height)), max(0, int(ref) - 15):int(ref) + 16]
                    ours = set(int(v) for v in np.unique(below_rows) if v != 0)
                    px0, py0 = contour[0][0]
                    other_piece = bool(ours) and int(labels[y0 + py0, px0]) not in ours
                    if (not covers_ref and other_piece
                            and _is_decoy(labels, int(labels[y0 + py0, px0]), jump, 0.0, width, height)):
                        _DECOY_SEEN[0] = True     # dashed section: keep following, softly (dash mode)
                if name == "near" and abs(cx_best - ref) > NEAR_JUMP_MAX * width / 2.0:
                    # v18.10: while plainly following, the line we were on has left the near band and the only
                    # tape left is another stroke far across the image. Jumping onto it steered the robot
                    # the wrong way (attempt 18: near -0.95 -> +0.80 in one frame at a left corner of the 3rd
                    # loop, robot turned right off the course). Report the line as lost instead, so the
                    # search pivots toward the side it was last seen on.
                    _LAST_NEAR_X[0] = None
                    for n2, _, _ in BANDS:
                        positions[n2] = None
                    return positions, crossing, mask, overlay
            fraction = cv2.contourArea(contour) / float(strip.size)
            m = cv2.moments(contour)
            if 0.005 < fraction < 0.80 and m["m00"] > 0:
                cx = m["m10"] / m["m00"]
                if cv2.boundingRect(contour)[2] > CROSS_BAND_WIDTH * width:   # junction in this band
                    # v18.12: refine only the contour selected above. Searching the
                    # entire band could replace our corner with a disconnected
                    # vertical stroke on the other side of the loop. Intersect
                    # with the original mask so filling the contour adds no tape.
                    selected_strip = np.zeros_like(strip)
                    cv2.drawContours(selected_strip, [contour], -1, 255, -1)
                    selected_strip = cv2.bitwise_and(strip, selected_strip)
                    sx = through_line_x(selected_strip)
                    if sx is not None:
                        cx = sx
                        crossing.add(name)
                if labels is not None:
                    px, py = contour[0][0]
                    label = int(labels[y0 + py, px])
                    lat, fwd = _floor_y(cx, (y0 + y1) / 2.0, width, height)
                    lower = [chosen[n] for n in ("near", "middle") if n in chosen and n != name]
                    if name != "near" and lower and label not in [l[0] for l in lower]:
                        # v18.20: a separate piece of tape: keep it only if it continues our line (a gap in a
                        # broken line), not if it lies off to the side (a decoy dash).
                        slope = 0.0
                        if len(lower) >= 2:
                            (_, la, fa), (_, lb, fb) = lower[0], lower[1]
                            slope = (lb - la) / (fb - fa) if abs(fb - fa) > 1e-3 else 0.0
                            pred = lb + slope * (fwd - fb)
                        else:
                            pred = lower[-1][1]
                        if _is_decoy(labels, label, abs(lat - pred), float(np.degrees(np.arctan(slope))),
                                     width, height):
                            _DECOY_SEEN[0] = True     # dashed section: keep following, softly (dash mode)
                            cv2.rectangle(overlay, (0, y0), (width - 1, y1), (0, 0, 255), 1)
                    chosen[name] = (label, lat, fwd)
                positions[name] = (cx - width / 2.0) / (width / 2.0)
                cv2.circle(overlay, (int(cx), (y0 + y1) // 2), 4, (0, 255, 0), -1)
        cv2.rectangle(overlay, (0, y0), (width - 1, y1), (255, 0, 0), 1)
    near = positions.get("near")
    _LAST_NEAR_X[0] = None if near is None else width / 2.0 * (1.0 + near)
    _NEAR_LATERAL[0] = None if near is None else _floor_y(_LAST_NEAR_X[0], (BANDS[0][1] + BANDS[0][2]) / 2.0 * height, width, height)[0]
    return positions, crossing, mask, overlay

def get_line_points(positions, width, height):
    band_y = {name: (top + bottom) / 2.0 for name, top, bottom in BANDS}
    return [(width * (1.0 + positions[name]) / 2.0, height * band_y[name])
            for name in ("far", "middle", "near") if positions.get(name) is not None]

def trace_approach_line(mask, width, height, start_x, top_row):
    """v16: follow the tape the robot is on, from the bottom of the view up to top_row.
    Returns {row: x}. At each row it keeps the narrow black run closest to the previous x, so it stays on
    the approach line and is not pulled onto a branch, unlike the band centroids."""
    path, x, misses = {}, float(start_x), 0
    max_width = GREEN_TRACE_MAX_WIDTH * width
    for row in range(int(GREEN_TRACE_START * height), int(top_row) - 1, -2):
        cols = np.flatnonzero(mask[row] > 0)
        best = None
        if cols.size:
            runs = [r for r in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(r) <= max_width]
            if runs:
                best = min((float(r.mean()) for r in runs), key=lambda c: abs(c - x))
        if best is not None and (not path or abs(best - x) <= GREEN_TRACE_MAX_STEP):
            x = best
            path[row] = x
            misses = 0
        else:
            misses += 1
            if misses > GREEN_TRACE_MAX_MISSES:
                break
    return path

def crossbar_above(marker, line_x, junction_lines, width, height):
    """The crossbar a marker belongs to = the nearest stroke ABOVE it, measured at the approach line,
    if close enough. Returns its y (fraction) or None."""
    above = []
    for y0, slope in junction_lines:
        y = y0 + slope * (line_x - width / 2.0)          # where the crossbar meets the approach line
        y_at_marker = y0 + slope * (marker["x"] - width / 2.0)
        if y_at_marker < marker["y"] and y < marker["y"]:     # v18.7: above it at the approach line too
            above.append(y)
    if not above:
        return None
    nearest = max(above) / height
    return nearest if marker["y"] / height - nearest <= GREEN_JUNCTION_MAX_GAP else None

def crossbar_ahead_of_marker(marker, mask, dx, dy, width, height, outward=1.0):
    """v18.5: angle-independent version of the rule-1.5.6 check. From the marker's far edge, step ahead
    along the approach line's direction (dx, dy; dy < 0 = up the image): a marker BEFORE its junction has
    the crossbar's tape right in front of it; a marker after the junction has floor there. Returns the y
    (fraction) of the tape found, or None.
    Needed when the junction is approached at a steep angle: the crossbar then appears tilted ~45 deg,
    more than find_junctions() looks for, and crossbar_above() finds nothing (attempt 7).
    v18.7: only the centre ray and the ray on the side AWAY from the approach line count, and both must hit:
    a ray on the line side drifted onto the approach line itself and "found" a crossbar for a marker that
    was past its junction (attempt 10: right turn + chained left = U-turn at the crossroads).
    outward = +1 if the marker lies on the (-dy, dx) side of the line, else -1."""
    x0, y0, w, h = marker["box"]
    cx, cy = marker["x"], marker["y"]
    reach = 0.5 * max(w, h) + GREEN_AHEAD_SEARCH

    def first_hit(off):
        for step in range(int(0.5 * max(w, h)), int(reach) + 1, 2):
            px = int(round(cx + dx * step - dy * off))
            py = int(round(cy + dy * step + dx * off))
            if 0 <= px < width and 0 <= py < height and mask[py, px] > 0:
                return py
        return None

    centre = first_hit(0.0)
    if centre is None or first_hit(outward * 0.25 * w) is None:
        return None
    return centre / float(height)


def classify_green_direction(positions, markers, width, height, mask, junction_lines):
    """Returns (direction, number of markers in the trigger zone, crossbar the valid markers belong to).

    v16: left/right is judged against the approach line traced at the marker's own height (perpendicular
    distance to that local line), not against the near->far band points, which jump onto a branch when the
    junction is seen at an angle."""
    zone = [m for m in markers if m["y"] >= height * GREEN_TRIGGER_Y]
    if not markers:
        return "NONE", 0, None
    if not zone:
        return "CENTER", 0, None
    # v16: seen at an angle, one marker of a dead-end pair reaches the zone before the other. Judge the
    # partner too, so the pair is read as BOTH instead of the first marker alone confirming LEFT/RIGHT.
    lowest_in_zone = min(m["y"] for m in zone)
    zone = [m for m in markers if m["y"] >= lowest_in_zone - height * GREEN_PAIR_Y_TOLERANCE]
    near = positions.get("near")
    start_x = width * (1.0 + near) / 2.0 if near is not None else width / 2.0
    path = trace_approach_line(mask, width, height, start_x, min(m["y"] for m in zone) - GREEN_TRACE_MARGIN)
    if len(path) < 3:
        return "UNKNOWN", len(zone), None
    sides = {"LEFT": [], "RIGHT": []}
    crossbars = []
    bottom = max(path)
    for marker in zone:
        rows = [r for r in path if abs(r - marker["y"]) <= GREEN_TRACE_MARGIN]
        if not rows:
            continue
        row = min(rows, key=lambda r: abs(r - marker["y"]))
        line_x = path[row]
        # local direction of the approach line: from the bottom of the trace up to the marker
        dx, dy = line_x - path[bottom], row - bottom
        if bottom - row < 10:
            dx, dy = 0.0, -1.0
        length = (dx * dx + dy * dy) ** 0.5
        dx, dy = dx / length, dy / length
        # Rule 1.5.6 - a valid marker sits just BEFORE a junction: its crossbar must be just above it.
        crossbar = crossbar_above(marker, line_x, junction_lines, width, height)
        if crossbar is None:
            outward = 1.0 if (marker["x"] - line_x) * (-dy) + (marker["y"] - row) * dx >= 0 else -1.0
            crossbar = crossbar_ahead_of_marker(marker, mask, dx, dy, width, height, outward)    # v18.5/18.7
        if crossbar is None:
            continue
        score = (marker["x"] - line_x) * dy - (marker["y"] - row) * dx
        if GREEN_SIDE_MARGIN < abs(score) <= GREEN_MAX_SIDE_DISTANCE:
            sides["LEFT" if score > 0 else "RIGHT"].append(marker)
            crossbars.append(crossbar)
    marker_junction = max(crossbars) if crossbars else None
    if sides["LEFT"] and sides["RIGHT"]:
        paired = any(abs(a["y"] - b["y"]) <= height * GREEN_PAIR_Y_TOLERANCE
                     for a in sides["LEFT"] for b in sides["RIGHT"])
        return ("BOTH" if paired else "UNKNOWN"), len(zone), marker_junction
    if sides["LEFT"]:
        return "LEFT", len(zone), marker_junction
    if sides["RIGHT"]:
        return "RIGHT", len(zone), marker_junction
    return "CENTER", len(zone), None

def detect_finish_bands(frame):
    """Find short, broad red and bright neutral bands in the lower camera view.
    Returns (red_y, silver_y, silver_low_y, red_low_y) as fractions of image height, each None if not seen."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    y0, y1 = int(height * FINISH_ROI_TOP), int(height * FINISH_ROI_BOTTOM)
    roi = hsv[y0:y1]
    red1 = cv2.inRange(roi, np.array([0, 75, 45], np.uint8), np.array([12, 255, 255], np.uint8))
    red2 = cv2.inRange(roi, np.array([168, 75, 45], np.uint8), np.array([180, 255, 255], np.uint8))
    red = cv2.bitwise_or(red1, red2)
    silver = cv2.inRange(roi, np.array([0, 0, 135], np.uint8), np.array([180, 75, 255], np.uint8))
    # Only keep rows that are also clearly red / silver across the central 40 % of the image.
    cx0, cx1 = int(width * 0.30), int(width * 0.70)

    for colour_mask in (red, silver):
        centre_coverage = (colour_mask[:, cx0:cx1] > 0).mean(axis=1)
        colour_mask[centre_coverage < FINISH_CENTER_COVERAGE, :] = 0
        
    # White floor can also be bright and neutral. Require a local brightness
    # change at the silver band's edge so a large uniform floor region is rejected.
    gray_roi = cv2.cvtColor(frame[y0:y1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_mean = gray_roi.mean(axis=1)
    edge_change = np.zeros_like(row_mean)
    if len(row_mean) > 6:
        edge_change[3:-3] = np.maximum(
            np.abs(row_mean[3:-3] - row_mean[:-6]),
            np.abs(row_mean[3:-3] - row_mean[6:])
        )

    def broad_band(mask, min_coverage, require_edge=False):
        coverage = (mask > 0).mean(axis=1)
        eligible = coverage >= min_coverage
        if require_edge:
            eligible &= edge_change >= 5.0
        rows = np.flatnonzero(eligible)
        if rows.size < FINISH_ROW_MIN_PIXELS:
            return None
        runs = [r for r in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
                if FINISH_ROW_MIN_PIXELS <= len(r) <= int(0.22 * height)]
        if not runs:
            return None
        run = max(runs, key=len)
        lowest = max(runs, key=lambda r: r.max())
        return (y0 + float(run.mean())) / height, (y0 + float(lowest.max())) / height

    red_y = broad_band(red, FINISH_RED_MIN_COVERAGE)
    silver = broad_band(silver, FINISH_SILVER_MIN_COVERAGE, require_edge=True)
    # v18.10: lowest row that is broadly red, however tall the red area is (the paper fills the view
    # once the robot is on it, too tall for broad_band's run-length limit)
    red_rows = np.flatnonzero((red > 0).mean(axis=1) >= FINISH_RED_MIN_COVERAGE)
    red_low = (y0 + float(red_rows.max())) / height if red_rows.size >= FINISH_ROW_MIN_PIXELS else None
    # (red band centre, silver band centre, lowest silver edge = how close the foil is to the robot,
    #  v18.10: lowest red edge = how close the red paper is)
    return (None if red_y is None else red_y[0],
            None if silver is None else silver[0],
            None if silver is None else silver[1],
            red_low)

def perceive(frame):
    height, width = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    markers, green_colour, green_roi = detect_green(hsv, height)
    positions, crossing, mask, overlay = detect_line(frame, gray, green_colour)
    near = positions.get("near")
    ref_x = width * (1.0 + near) / 2.0 if near is not None else width / 2.0
    junction_lines, junctions = find_junctions(mask, height, width, ref_x)
    junction_y = max(junctions) if junctions else None
    direction, zone, marker_junction_y = classify_green_direction(positions, markers, width, height,
                                                                  mask, junction_lines)
    finish = detect_finish_bands(frame)
    obs = Observation(positions, direction, junction_y, zone, markers, crossing, finish,
                      junctions, marker_junction_y, junction_lines)
    return obs, overlay, green_roi

# -------------------- black line
class BlackLineController:
    """Follow black tape, pivot on sharp bends, and search briefly when the tape is lost.

    One step() per frame:  line lost? -> search  |  else compute error -> manage pivot -> follow.
    """
    def __init__(self):
        self.stopped = False
        self.dash_until = 0.0        # dash mode (side dashes seen recently) until this time
        self.last_direction = 0      # sign of the last clear steering error (+1 right, -1 left)
        self.lost_started = None     # time the line disappeared
        self.filtered_error = None   # smoothed error, ordinary following only
        # active pivot
        self.turn_started = None
        self.turn_direction = 0
        self.best_turn_error = None
        self.last_progress = None
        # pivot waiting for confirmation
        self.reset_candidate()

    # ------------------------------------------------------------ helpers
    def stop(self, reason):
        self.stopped = True
        return 0.0, 0.0, "STOP: " + reason

    def reset_candidate(self):
        self.turn_candidate = 0
        self.turn_candidate_frames = 0
        self.turn_candidate_near_only = False

    def pivot(self, direction):
        speed = clamp(TURN_SPEED, 0.0, MAX_SPEED)
        inner = clamp(PIVOT_INNER_RATIO * speed, -MAX_SPEED, 0.0)
        return (speed, inner) if direction > 0 else (inner, speed)

    def start_turn(self, direction, now, error=1.0):
        self.turn_started = now
        self.turn_direction = direction
        self.best_turn_error = abs(error)
        self.last_progress = now

    # ------------------------------------------------------------ main step
    def step(self, positions, now):
        if self.stopped:
            return 0.0, 0.0, "STOP: controller stopped"
        near, middle = positions.get("near"), positions.get("middle")
        visible = [(name, value) for name, value in positions.items() if value is not None]

        if not visible:
            return self.search(now)

        returning = self.lost_started is not None
        self.lost_started = None

        error, zigzag = self.steering_error(positions, visible)
        if now < self.dash_until and self.turn_started is None:
            # dashed section with side dashes: follow the general path of the pieces, gently, and never
            # pivot on a dash (a pivot there lost the line). Steering error is the plain average of the
            # bands, capped.
            values = [v for _, v in visible]
            error = clamp(sum(values) / len(values), -DASH_ERROR_MAX, DASH_ERROR_MAX)
            self.reset_candidate()
            return self.follow(error, False)
        if abs(error) > 0.15:
            self.last_direction = 1 if error > 0 else -1

        if self.turn_started is not None:
            failure = self.update_active_turn(error, near, middle, now, returning)
            if failure is not None:
                return failure

        if self.turn_started is None:
            error = self.update_turn_candidate(error, near, middle, now)

        if self.turn_started is not None:
            left, right = self.pivot(self.turn_direction)
            return left, right, "TURN"

        return self.follow(error, zigzag)

    # ------------------------------------------------------------ 1. line lost
    def search(self, now):
        self.reset_candidate()
        if self.lost_started is None:
            self.lost_started = now
        if not self.last_direction:
            return self.stop("line lost without a known turn direction")
        if now - self.lost_started >= SEARCH_TIMEOUT:
            return self.stop("line not reacquired")
        if self.turn_started is None:
            self.start_turn(self.last_direction, now)
        if now - self.turn_started >= TURN_HARD_TIMEOUT:
            return self.stop("turn timed out")
        left, right = self.pivot(self.turn_direction)
        return left, right, "SEARCH"

    # ------------------------------------------------------------ 2. steering error
    def steering_error(self, positions, visible):
        """Weighted band offset plus look-ahead. Returns (error in [-1, 1], zigzag flag)."""
        near, middle = positions.get("near"), positions.get("middle")
        farthest = positions.get("far")
        if farthest is None:
            farthest = middle

        # Near and middle already centred: ignore the far band so a side branch cannot pull the robot.
        protect_forward = (self.turn_started is None
                           and near is not None and abs(near) < LINE_CENTER_LIMIT
                           and (middle is None or abs(middle) < LINE_MIDDLE_CENTER_LIMIT))
        # Near and far on opposite sides: two bends in view, steer on the closer one only.
        zigzag = (near is not None and farthest is not None
                  and near * farthest < 0 and abs(farthest - near) >= ZIGZAG_SPREAD)

        used = [(n, v) for n, v in visible if n != "far"] if (protect_forward or zigzag) else visible
        error = sum(BAND_WEIGHTS[n] * v for n, v in used) / sum(BAND_WEIGHTS[n] for n, _ in used)

        if not protect_forward and not zigzag and near is not None and farthest is not None:
            error += LOOKAHEAD_GAIN * (farthest - near)
        return clamp(error, -1.0, 1.0), zigzag

    # ------------------------------------------------------------ 3a. pivot in progress
    def update_active_turn(self, error, near, middle, now, returning):
        """End the pivot when the line is centred; stop the robot if it stops making progress."""
        if returning:   # line reappeared after a search: restart progress tracking from here
            self.best_turn_error, self.last_progress = abs(error), now
        if near is not None and abs(near) < TURN_EXIT and (middle is None or abs(middle) < TURN_EXIT_MIDDLE):
            self.turn_started = None
            self.turn_direction = 0
            return None
        # (18.14-d) zig-zag / square wave: the next bend is already in view, on the other side, so the middle
        # band never centres. End the pivot once the near band is roughly centred instead of spinning on
        # (runs 14:57 / 14:59: zig-zag tip; 15:03: square wave).
        if (near is not None and middle is not None and abs(near) < TURN_EXIT_NEXT_BEND
                and near * middle < 0 and abs(middle) >= TURN_EXIT_MIDDLE
                and middle * self.turn_direction < 0):      # next bend on the side we turned away from
            self.turn_started = None
            self.turn_direction = 0
            return None
        if abs(error) < self.best_turn_error - TURN_PROGRESS:
            self.best_turn_error, self.last_progress = abs(error), now
        if now - self.last_progress >= TURN_STALL_TIMEOUT:
            return self.stop("turn made no progress")
        if now - self.turn_started >= TURN_HARD_TIMEOUT:
            return self.stop("turn timed out")
        return None

    # ------------------------------------------------------------ 3b. should a pivot start?
    def update_turn_candidate(self, error, near, middle, now):
        """Start a pivot only after several frames of consistent evidence.
        Returns the error to steer with (limited while a large error is still unconfirmed)."""
        candidate, near_only, required = 0, False, LINE_TURN_CONFIRM_FRAMES
        if abs(error) >= TURN_ENTER:
            sign = 1 if error > 0 else -1
            near_and_middle_agree = (near is not None and middle is not None
                                     and abs(near) >= LINE_TURN_NEAR_MIN and abs(middle) >= LINE_TURN_MIDDLE_MIN
                                     and near * middle > 0 and near * sign > 0)
            near_alone = (near is not None and middle is None
                          and abs(near) >= LINE_TURN_NEAR_ONLY_MIN and near * sign > 0)
            early_corner = (near is not None and middle is not None
                            and abs(near) >= LINE_TURN_EARLY_NEAR_MIN and abs(middle) >= LINE_TURN_EARLY_MIDDLE_MIN
                            and near * middle > 0 and near * sign > 0)       # v18.6
            middle_alone = (near is None and middle is not None and abs(middle) >= LINE_TURN_MIDDLE_ONLY_MIN
                            and middle * sign > 0)                            # (v18.22)
            if early_corner:
                candidate, required = sign, LINE_TURN_EARLY_FRAMES
            elif middle_alone:
                candidate, near_only, required = sign, True, LINE_TURN_MIDDLE_ONLY_FRAMES
            elif near_and_middle_agree:
                candidate = sign
            elif near_alone:
                candidate, near_only, required = sign, True, LINE_TURN_NEAR_ONLY_FRAMES

        if candidate == 0:
            self.reset_candidate()
        else:
            if candidate == self.turn_candidate and near_only == self.turn_candidate_near_only:
                self.turn_candidate_frames += 1
            else:
                self.turn_candidate, self.turn_candidate_frames, self.turn_candidate_near_only = candidate, 1, near_only
            if self.turn_candidate_frames >= required:
                self.start_turn(candidate, now, error)
                self.reset_candidate()

        if self.turn_started is None and abs(error) >= TURN_ENTER:
            # Unconfirmed: keep driving and steer gently on the near band only.
            error = clamp(near if near is not None else 0.0, -LINE_PENDING_ERROR_LIMIT, LINE_PENDING_ERROR_LIMIT)
            self.filtered_error = error
        return error

    # ------------------------------------------------------------ 4. ordinary following
    def follow(self, error, zigzag):
        bend = min(abs(error) / TURN_ENTER, 1.0)
        base = BASE_SPEED + (CURVE_SPEED - BASE_SPEED) * bend
        base = MIN_DRIVE_SPEED if zigzag else max(base, MIN_DRIVE_SPEED)
        steering_error = error
        if not zigzag and abs(error) < TURN_ENTER:
            if self.filtered_error is None:
                self.filtered_error = error
            else:
                self.filtered_error = (STEERING_FILTER_ALPHA * error
                                       + (1.0 - STEERING_FILTER_ALPHA) * self.filtered_error)
            steering_error = self.filtered_error
        else:
            self.filtered_error = error
        correction = KP * steering_error
        left = clamp(base + correction, 0.0, MAX_SPEED)
        right = clamp(base - correction, 0.0, MAX_SPEED)
        return left, right, ("FOLLOW_SLOW" if zigzag else "FOLLOW")

# -------------------- gap
class GapCrossingController:
    """Own gap evidence/crossing; delegate ordinary driving to BlackLineController."""
    def __init__(self):
        self.black_line = BlackLineController()
        self.straight_frames = 0
        self.straight_seen = None
        self.saved_correction = 0.0
        self.gap_started = None
        self.confirm_frames = 0
        self.last_lateral = None
        self.decoy_at = None
        _GAP_LINE[0] = None

    def gap_commands(self):
        return (clamp(GAP_SPEED + GAP_TRIM, 0.0, MAX_SPEED),        # v18.8: fixed trim, not saved steering
                clamp(GAP_SPEED - GAP_TRIM, 0.0, MAX_SPEED),
                "GAP: forward, awaiting tape")

    def step(self, positions, now):
        if self.black_line.stopped:
            return 0.0, 0.0, "STOP: controller stopped"
        near, middle = positions.get("near"), positions.get("middle")
        values = [v for v in positions.values() if v is not None]
        if _DECOY_SEEN[0]:
            self.decoy_at = now
            self.black_line.dash_until = now + DASH_MODE_TIME
            _DECOY_SEEN[0] = None

        if self.gap_started is not None:
            if now - self.gap_started >= GAP_TIMEOUT:
                _GAP_LINE[0] = None
                return self.black_line.stop("gap crossing timed out")
            self.confirm_frames = self.confirm_frames + 1 if (near is not None and middle is not None) else 0
            if self.confirm_frames < GAP_CONFIRM_FRAMES:
                return self.gap_commands()
            self.gap_started = None
            _GAP_LINE[0] = None
            self.confirm_frames = 0
            self.black_line.lost_started = None
            self.black_line.last_direction = 0

        if not values:
            recent = self.straight_seen is not None and now - self.straight_seen <= GAP_APPROACH_MAX_AGE
            if self.black_line.turn_started is None and recent and self.straight_frames >= GAP_APPROACH_FRAMES:
                self.gap_started = now
                # v18.20: only next to decoy dashes: accept only tape in line with our old line
                recent_decoy = self.decoy_at is not None and now - self.decoy_at <= 1.0
                _GAP_LINE[0] = None   # soft dash mode: any tape ahead may be the next dash
                self.straight_frames = 0
                self.straight_seen = None
                self.confirm_frames = 0
                return self.gap_commands()
            return self.black_line.step(positions, now)

        left, right, state = self.black_line.step(positions, now)
        # judged on near/middle only (the far band can see decoy dashes or the bent end of the tape)
        close = [v for v in (near, middle) if v is not None]
        aligned = bool(close) and max(abs(v) for v in close) <= GAP_ALIGNMENT
        straight = len(close) >= 2 and max(close) - min(close) <= GAP_STRAIGHT_SPREAD
        if near is not None:
            self.last_lateral = _NEAR_LATERAL[0]       # decoy dashes: where our line is on the floor
        if state == "FOLLOW" and near is not None and aligned and straight:
            if self.straight_seen is None or now - self.straight_seen > GAP_APPROACH_MAX_AGE:
                self.straight_frames = 0
            self.straight_frames += 1
            self.straight_seen = now
            correction = clamp((left - right) / 2.0, -GAP_STEER_LIMIT, GAP_STEER_LIMIT)
            self.saved_correction = 0.5 * self.saved_correction + 0.5 * correction
        elif state == "FOLLOW" and aligned and len(close) == 1 and self.straight_seen is not None:
            # only the near band still sees our line (the bands above see a gap or decoy dashes):
            # the straight approach is still on, keep it fresh
            self.straight_seen = now
        elif state != "FOLLOW" or not aligned or (len(close) >= 2 and not straight):
            self.straight_frames = 0
            self.straight_seen = None
        return left, right, state

# -------------------- green
GREEN_DIRECTIONS = ("LEFT", "RIGHT", "BOTH")
GREEN_PREEMPT_NEAR_MAX = 0.35   # green may interrupt a black-line pivot only with the near band this centred

def line_centered(positions):
    return all(positions.get(n) is not None and abs(positions[n]) < TURN_EXIT for n in ("near", "middle"))


class GreenMarkerTurnController:
    """Confirm a green instruction and execute it. step() returns None while not in control.

    FOLLOW --(votes confirm LEFT/RIGHT)--> GREEN_ADVANCE --(axle over junction)--> GREEN_TURN --> FOLLOW
    FOLLOW --(votes confirm BOTH)------------------------------------------------> GREEN_TURN (U-turn)
    """
    def __init__(self):
        self.state = "FOLLOW"
        self.state_started = None
        self.direction = None
        self.votes = deque()          # (time, direction) of recent frames that showed a valid marker
        self.vote_junction_y = None   # crossbar the latest valid marker belongs to (handed to the advance)
        self.chain_votes = []         # v17: valid markers seen near the end of the current turn
        self.carried = set()          # v18.11: directions of chain votes carried into FOLLOW
        self.cooldown_until = 0.0
        self.approach_command = (BASE_SPEED, BASE_SPEED)
        self.ramp_from = self.approach_command
        self.stopped = False
        self.reason = ""
        self.gate = ""                # why a visible marker is not acted on yet (shown in the log)
        self.entry_history = []        # v18.13: measured approach positions, never predictions

    def stop(self, reason):
        self.stopped = True
        self.reason = reason
        return 0.0, 0.0, "STOP: " + reason

    def enter(self, state, now):
        self.state = state
        self.state_started = now

    # ------------------------------------------------------------ main step
    def step(self, obs, now, can_start=True, last_command=(BASE_SPEED, BASE_SPEED)):
        if self.stopped:
            return self.stop(self.reason)
        self.gate = ""
        # A state may hand over to the next one within the same frame, hence plain ifs.
        if self.state == "FOLLOW":
            if not self.watch_for_marker(obs, now, can_start, last_command):
                return None
        if self.state == "GREEN_ADVANCE":
            command = self.advance_step(obs, now)
            if command is not None:
                return command
        if self.state == "GREEN_TURN":
            return self.turn_step(obs, now)
        return None

    # ------------------------------------------------------------ 1. confirm the marker
    def watch_for_marker(self, obs, now, can_start, last_command):
        """Collect votes; start a maneuver once they confirm a direction. Returns True if one started."""
        direction = obs.direction
        if direction in GREEN_DIRECTIONS and now >= self.cooldown_until:
            if self.carried and direction not in self.carried:
                # v18.11: a fresh reading contradicts the votes carried over from the end of the turn: those
                # were the marker just turned at, not the next one. Drop them. (Attempt 19: a carried LEFT
                # tied with the next marker's RIGHT and neither was ever confirmed.)
                self.votes = deque(v for v in self.votes if v[1] not in self.carried)
            self.carried = set()
            self.votes.append((now, direction))
            self.vote_junction_y = obs.marker_junction_y    # crossbar of the most recent valid marker
        while self.votes and now - self.votes[0][0] > GREEN_VOTE_WINDOW_TIME:
            self.votes.popleft()

        if now < self.cooldown_until:
            self.gate = "cooldown" if direction in GREEN_DIRECTIONS else ""
            return False
        if not can_start:
            self.gate = "blocked" if self.votes else ""
            return False
        decided = self.confirmed()
        if decided is None:
            self.gate = "votes %d/%d" % (len(self.votes), GREEN_VOTES_NEEDED) if self.votes else ""
            return False
        self.start_maneuver(decided, now, last_command)
        return True

    def start_maneuver(self, decided, now, last_command, chained=False):
        self.direction = decided
        self.votes.clear()
        self.both_votes = 0
        self.recheck_until = now + GREEN_RECHECK_TIME
        self.approach_command = tuple(last_command)
        if decided == "BOTH":
            self.begin_turn(now)          # dead end: turn around before the junction, no advance
        else:
            self.begin_advance(now, self.vote_junction_y, chained)   # keep rolling, no stop

    def confirmed(self, votes=None):
        counts = {d: 0 for d in GREEN_DIRECTIONS}
        for _, d in (self.votes if votes is None else votes):
            counts[d] += 1
        if counts["BOTH"] >= GREEN_VOTES_NEEDED:
            return "BOTH"
        left, right = counts["LEFT"], counts["RIGHT"]
        if max(left, right) >= GREEN_VOTES_NEEDED and left != right:
            return "LEFT" if left > right else "RIGHT"
        return None

    # ------------------------------------------------------------ 2. advance until the axle is over the junction
    def begin_advance(self, now, crossbar_y=None, chained=False):
        self.entry_history = []
        self.junction_seen = crossbar_y is not None
        self.last_junction_y = crossbar_y           # v15: the crossbar the marker belongs to
        self.reacquire = chained                    # v17: robot just rotated, crossbar may have moved
        self.passed_frames = 0
        self.post_started = None
        self.enter("GREEN_ADVANCE", now)

    def advance_step(self, obs, now):
        """Returns a drive command, or None once the turn has been started."""
        self.entry_history.append((now, obs.positions.get("near"), obs.positions.get("middle")))
        self.entry_history = self.entry_history[-3:]
        if now <= self.recheck_until and obs.direction == "BOTH":
            self.both_votes += 1
        if self.both_votes >= GREEN_BOTH_UPGRADE:      # the second marker showed up: U-turn instead
            self.direction = "BOTH"
            self.begin_turn(now)
            return None
        command = self.advance(obs, now)
        if command is not None:
            if not self.stopped:
                self.approach_command = command[:2]
            return command
        self.begin_turn(now)
        return None

    def advance(self, obs, now):
        """Closed-loop approach: drive until the crossbar has left the image bottom, then a short extra
        GREEN_POST_JUNCTION_TIME. Returns a command, or None when the axle is over the junction."""
        elapsed = now - self.state_started
        if elapsed >= GREEN_ADVANCE_TIMEOUT:
            return self.stop("junction not passed during advance")
        if self.post_started is None and elapsed >= GREEN_ADVANCE_MAX_TIME:
            self.post_started = now     # v18.1: crossbar tracking lost (angled approach): we are over the junction
        if self.post_started is None:
            jy = self.track_crossbar(obs)
            if jy is not None:
                self.junction_seen = True
                self.last_junction_y = jy
                under = jy >= JUNCTION_EXIT_Y
            elif self.junction_seen:
                under = self.last_junction_y >= JUNCTION_NEAR_Y
            else:
                under = elapsed >= GREEN_NO_JUNCTION_WAIT
            self.passed_frames = self.passed_frames + 1 if under else 0
            if self.passed_frames >= GREEN_PASS_FRAMES:
                self.post_started = now
        if self.post_started is not None and now - self.post_started >= GREEN_POST_JUNCTION_TIME:
            return None
        near = obs.positions.get("near")
        steer = clamp(KP * near, -GREEN_ADVANCE_STEER, GREEN_ADVANCE_STEER) if near is not None else 0.0
        speed = clamp(GREEN_ADVANCE_SPEED, 0.0, MAX_SPEED)
        label = "GREEN_ADVANCE_BLIND" if self.post_started is not None else "GREEN_ADVANCE"
        return clamp(speed + steer, 0.0, MAX_SPEED), clamp(speed - steer, 0.0, MAX_SPEED), label

    def track_crossbar(self, obs):
        """v15: position of the marker's crossbar in this frame, or None if it is no longer visible.
        Picks the stroke closest to where it was last frame, so a different stroke (the old line after
        a turn, or a farther junction) cannot be mistaken for it."""
        if self.last_junction_y is None:
            return obs.junction_y                  # nothing tracked yet: lowest stroke, as before
        last = self.last_junction_y
        if self.reacquire:   # first frame after a chained turn: search both ways, then track as usual
            low, high = last - JUNCTION_REACQUIRE, last + JUNCTION_REACQUIRE
            self.reacquire = False
        else:
            low, high = last - JUNCTION_TRACK_BACK, last + JUNCTION_TRACK_STEP
        near = [y for y in obs.junctions if low <= y <= high]
        if not near:
            # v18.9: near the image bottom the crossbar moves further per frame (perspective, and a slow frame
            # makes it worse): it jumped 0.73 -> 0.88 and tracking was lost at 0.73, below JUNCTION_NEAR_Y, so
            # its disappearance did not count and the advance ran to the 0.55 s cap (late right turn before
            # the dashed lines). Strokes only move DOWN during the advance: accept the nearest one below.
            if last >= JUNCTION_FAST_Y:
                near = [y for y in obs.junctions
                        if last < y <= last + JUNCTION_TRACK_STEP_MAX and y >= JUNCTION_NEAR_Y]
        return min(near, key=lambda y: abs(y - last)) if near else None

    # ------------------------------------------------------------ 3. ramp into the turn, rotate, reacquire
    def begin_turn(self, now):
        self.ramp_from = self.approach_command
        self.departed = False
        self.reacquire_frames = 0
        self.seen_ahead = False
        self.cross_frames = 0
        self.chain_votes = []
        self.band_history = []          # v18.8: (time, near, middle) during the turn
        self.entry_previous = self.entry_trace(now)
        self.entry_cross_frames = 0
        self.entry_crossed_at = None
        self.enter("GREEN_TURN", now)

    def entry_trace(self, now):
        """A narrow exception for a line that moved from the turning side toward
        centre BEFORE the ramp. Band continuity is evidence, not physical line identity.
        No entry exception is available to BOTH/U-turn or to an already-centred approach.
        """
        if self.direction not in ("LEFT", "RIGHT") or len(self.entry_history) != 3:
            return None
        sign = 1.0 if self.direction == "RIGHT" else -1.0
        trace = self.entry_history
        if not 0 <= now - trace[-1][0] <= GREEN_ENTRY_MAX_GAP:
            return None
        if trace[-1][0] - trace[0][0] < GREEN_ENTRY_MIN_SPAN:
            return None
        for _, near, middle in trace:
            if (near is None or middle is None or min(sign * near, sign * middle) <= 0
                    or abs(near - middle) >= GREEN_EXIT_SAME_LINE):
                return None
        first = sign * (trace[0][1] + trace[0][2]) / 2.0
        last = sign * (trace[-1][1] + trace[-1][2]) / 2.0
        if not (first > GREEN_AHEAD_MIN and GREEN_CROSS_TOL < last <= GREEN_AHEAD_MIN):
            return None
        for before, after in zip(trace, trace[1:]):
            if not 0 < after[0] - before[0] <= GREEN_ENTRY_MAX_GAP:
                return None
            for k in (1, 2):
                if not 0 < sign * (before[k] - after[k]) <= GREEN_ENTRY_MAX_STEP:
                    return None
        return trace[-1]

    def entry_crossing_ready(self, positions, now):
        """Confirm the measured sweep without weakening the ordinary crossing test.
        Invalidate permanently for this turn on ambiguous evidence. A confirmed crossing
        may survive the short wait for GREEN_CROSS_MIN_TIME, never the hard timeout.
        """
        previous = self.entry_previous
        if previous is None or self.direction not in ("LEFT", "RIGHT"):
            return False
        near, middle = positions.get("near"), positions.get("middle")
        sign = 1.0 if self.direction == "RIGHT" else -1.0
        dt = now - previous[0]
        # advance_step and turn_step process the same observation at ramp entry.
        if dt == 0 and (near, middle) == previous[1:]:
            return False
        entry_window = GREEN_TURN_RAMP_TIME + GREEN_CROSS_MIN_TIME + GREEN_ENTRY_CROSS_HOLD
        valid = (now - self.state_started <= entry_window
                 and 0 < dt <= GREEN_ENTRY_MAX_GAP and near is not None and middle is not None
                 and abs(near - middle) < GREEN_EXIT_SAME_LINE)
        if valid:
            valid = all(-GREEN_ENTRY_JITTER <= sign * (before - after) <= GREEN_ENTRY_MAX_STEP
                        for before, after in zip(previous[1:], (near, middle)))
        if not valid:
            self.entry_previous = None
            self.entry_cross_frames = 0
            self.entry_crossed_at = None
            return False
        self.entry_previous = (now, near, middle)
        crossed = max(sign * near, sign * middle) <= GREEN_CROSS_TOL
        self.entry_cross_frames = self.entry_cross_frames + 1 if crossed else 0
        if not crossed:
            self.entry_crossed_at = None
        elif self.entry_crossed_at is None and self.entry_cross_frames >= GREEN_CROSS_FRAMES:
            self.entry_crossed_at = now
        if self.entry_crossed_at is None:
            return False
        if now - self.entry_crossed_at > GREEN_ENTRY_CROSS_HOLD:
            self.entry_previous = None
            self.entry_crossed_at = None
            return False
        turn_elapsed = now - self.state_started - GREEN_TURN_RAMP_TIME
        return self.departed and turn_elapsed >= GREEN_CROSS_MIN_TIME

    def turn_command(self, positions, elapsed):
        expected = (2 if self.direction == "BOTH" else 1) * QUARTER_TURN_TIME
        near, middle = positions.get("near"), positions.get("middle")
        line_close = any(v is not None and abs(v) < GREEN_SLOW_ZONE for v in (near, middle))
        slow = elapsed >= FEEDFORWARD_FRACTION * expected and line_close
        speed = clamp(GREEN_TURN_SLOW_SPEED if slow else GREEN_TURN_SPEED, 0.0, MAX_SPEED)
        suffix = "_SLOW" if slow else ""
        if self.direction == "RIGHT":
            return speed, -speed, "GREEN_TURN_RIGHT" + suffix
        label = "GREEN_U_TURN" if self.direction == "BOTH" else "GREEN_TURN_LEFT"
        return -speed, speed, label + suffix

    def predicted_positions(self, positions, now):
        """v18.8: near/middle extrapolated GREEN_EXIT_LEAD ahead along their current sweep. Only a sweep in
        the direction the rotation moves the image (RIGHT turn: values fall) is extrapolated."""
        self.band_history.append((now, positions.get("near"), positions.get("middle")))
        self.band_history = self.band_history[-4:]
        sweep = -1.0 if self.direction == "RIGHT" else 1.0
        out = dict(positions)
        for k, name in ((1, "near"), (2, "middle")):
            pts = [(h[0], h[k]) for h in self.band_history if h[k] is not None]
            value = positions.get(name)
            if value is None or len(pts) < 3 or pts[-1][0] - pts[0][0] <= 0:
                continue
            rate = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
            if rate * sweep <= 0 or abs(rate) > GREEN_EXIT_RATE_MAX:
                continue
            out[name] = value + rate * GREEN_EXIT_LEAD
        return out

    def line_crossed(self, positions, predicted=None):
        """v18: has the new line swept across the centre of the view?
        ahead > 0: line is still on the side the robot is turning towards (it moves toward the centre).
        The old line moves away from the centre on the other side, so it never counts as 'ahead'.
        v18.8: 'seen ahead' is judged on the measured positions, the crossing itself on the predicted ones."""
        # Do not average two lines on opposite sides of the centre into a false "turn finished".
        near = positions.get("near")
        middle = positions.get("middle")

        split_lines = (
            near is not None and middle is not None
            and near * middle < 0
            and min(abs(near), abs(middle)) > GREEN_AHEAD_MIN
            and abs(near - middle) > GREEN_EXIT_SAME_LINE
        )
        if split_lines:
            return False

        
        def ahead_of(pos):
            values = [v for v in (pos.get("near"), pos.get("middle")) if v is not None]
            if not values:
                return None
            offset = sum(values) / len(values)
            return offset if self.direction == "RIGHT" else -offset    # LEFT and U-turn rotate left
        ahead = ahead_of(positions)
        if ahead is None:
            return False
        if ahead > GREEN_AHEAD_MIN:
            self.seen_ahead = True
        elif ahead < -GREEN_AHEAD_MIN:
            self.seen_ahead = False      # a line well past the centre is some other stroke: start over
        near, middle = positions.get("near"), positions.get("middle")
        same_line = near is not None and middle is not None and abs(near - middle) < GREEN_EXIT_SAME_LINE
        if predicted is not None and same_line:      # extrapolate only when both bands see the same line
            ahead = ahead_of(predicted)
        return self.seen_ahead and ahead <= GREEN_CROSS_TOL

    def turn_step(self, obs, now):
        positions = obs.positions
        elapsed = now - self.state_started
        centered = line_centered(positions)
        if not centered:
            self.departed = True
        predicted = self.predicted_positions(positions, now)    # v18.8
        entry_ready = self.entry_crossing_ready(positions, now)

        # Smooth blend from the last forward command to the in-place turn (smoothstep).
        if elapsed < GREEN_TURN_RAMP_TIME:
            self.line_crossed(positions)    # v18.8: a new line already on the turning side counts as "seen ahead"
            a = clamp(elapsed / GREEN_TURN_RAMP_TIME, 0.0, 1.0)
            blend = a * a * (3.0 - 2.0 * a)
            target_left, target_right, _ = self.turn_command(positions, 0.0)
            start_left, start_right = self.ramp_from
            return (start_left + blend * (target_left - start_left),
                    start_right + blend * (target_right - start_right), "GREEN_TURN_RAMP")

        turn_elapsed = elapsed - GREEN_TURN_RAMP_TIME
        uturn = self.direction == "BOTH"
        if turn_elapsed >= (UTURN_TIMEOUT if uturn else GREEN_TURN_TIMEOUT):
            return self.stop("green turn timed out")
        minimum = UTURN_MIN_TIME if uturn else GREEN_TURN_MIN_TIME
        # v17: remember valid markers for the NEXT junction seen late in this turn
        expected = (2 if uturn else 1) * QUARTER_TURN_TIME
        # v18.11: earlier in the turn, a marker reading the OTHER way than this turn is also remembered
        # (it cannot be the marker just turned at). Short bridges put the next marker in view only briefly,
        # right at the start of the turn (attempt 19: the RIGHT after the LEFT before the 3rd loop).
        late = turn_elapsed >= GREEN_CHAIN_START * expected
        other_way = (not uturn and obs.direction in ("LEFT", "RIGHT") and obs.direction != self.direction)
        if obs.direction in GREEN_DIRECTIONS and (late or other_way):
            self.chain_votes.append((now, obs.direction))
            self.vote_junction_y = obs.marker_junction_y
        if self.chain_votes:
            self.gate = "chain %d/%d" % (len(self.chain_votes), GREEN_VOTES_NEEDED)
        if self.departed and turn_elapsed >= minimum and line_centered(predicted):
            self.reacquire_frames += 1
        else:
            self.reacquire_frames = 0
        crossed = self.line_crossed(positions, predicted)
        # v18.3: a crossing (new line seen on the turning side, then swept to the centre) cannot be the old
        # line, so it only needs a short minimum. Approaching at an angle, the new line can reach the centre
        # after ~50 deg, before GREEN_TURN_MIN_TIME; ignoring it there made the robot spin into a U-turn.
        cross_minimum = UTURN_MIN_TIME if uturn else GREEN_CROSS_MIN_TIME

        # LEFT/RIGHT: collect crossing evidence even before the minimum turn time.
        # BOTH (U-turn) keeps the original condition.
        if self.departed and crossed and (
                not uturn or turn_elapsed >= cross_minimum):
            self.cross_frames += 1
        else:
            self.cross_frames = 0

        # Even with enough evidence, never end before the minimum turn time.
        cross_ready = (
            turn_elapsed >= cross_minimum
            and self.cross_frames >= GREEN_CROSS_FRAMES
        )

        if self.reacquire_frames < GREEN_REACQUIRE_FRAMES and not cross_ready and not entry_ready:
            return self.turn_command(positions, turn_elapsed)

        # v17: the next junction's marker was already confirmed during this turn: go straight into it.
        chained = self.confirmed(self.chain_votes)
        if chained is not None:
            self.chain_votes = []
            self.start_maneuver(chained, now, self.turn_command(positions, turn_elapsed)[:2], chained=True)
            if self.state == "GREEN_ADVANCE":
                command = self.advance_step(obs, now)
                if command is not None:
                    return command
            return self.turn_step(obs, now)

        # Done. The coordinator replaces this (0, 0) with a line-following command in the same frame.
        self.enter("FOLLOW", now)
        self.votes.clear()
        if self.chain_votes:
            # v18.9: the next junction's marker was seen late in this turn but not confirmed yet (v18.8 ends
            # turns earlier, leaving less time to collect chain votes). Keep those votes and skip the
            # cooldown, so one more frame of the same marker after the turn confirms it. (Attempt 15: the
            # RIGHT marker of the left-right pair before the 3rd loop was missed.)
            self.votes.extend(self.chain_votes)
            self.carried = set(d for _, d in self.chain_votes)     # v18.11: dropped if contradicted
            self.chain_votes = []
            self.cooldown_until = now
        else:
            self.cooldown_until = now + GREEN_COOLDOWN
        return 0.0, 0.0, "GREEN_DONE"

def rotating(state):
    """True for the pivot states (black-line TURN/SEARCH and the green turn itself)."""
    return state in ("TURN", "SEARCH") or state.startswith(("GREEN_TURN_", "GREEN_U_TURN"))

# -------------------- coordinator
class NavigationCoordinator:
    """Single decision point, highest priority first: finish > green maneuver > gap crossing > black line."""
    def __init__(self):
        self.green_turn = GreenMarkerTurnController()
        self.gap = GapCrossingController()
        self.stopped = False
        self.reason = ""
        self.active_controller = "BLACK_LINE"
        self.finish_red_seen_at = None
        self.finish_red_frames = 0
        self.finish_silver_frames = 0
        self.finish_reached_at = None     # foil reached the near band; optional short roll before stopping
        self.finish_approach_started = None   # v18.14
        self.finish_red_under_at = None
        self.finish_silver_seen = 0       # (v18.18) frames with the foil close ahead during the approach
        self.finish_ignore_red_until = 0.0
        self.last_command = (BASE_SPEED, BASE_SPEED)   # used to blend smoothly into a green turn
        self.last_state = "FOLLOW"
        _LAST_NEAR_X[0] = None          # v18.2: a new run starts without band-continuity memory
        _NEAR_CONTINUITY[0] = False

    def stop(self, reason):
        self.stopped = True
        self.reason = reason
        self.active_controller = "STOPPED"
        return 0.0, 0.0, "STOP: " + reason

    def step(self, obs, now):
        command = self.decide(obs, now)
        self.last_command = command[:2]
        self.last_state = str(command[2])
        # v18.2: next frame, keep the near band on the same line only while plainly following it
        _NEAR_CONTINUITY[0] = str(command[2]) in ("FOLLOW", "FOLLOW_SLOW")
        return command

    def finish_detected(self, obs, now):
        red_y, silver_y, silver_low_y, red_low_y = obs.finish

        # During a green maneuver (or with a valid marker in view this frame), forget any finish evidence:
        # the marker takes priority. While pivoting, red off to the side sweeps through the view: forget it
        # too, unless the robot is already driving straight onto the finish (v18.14).
        maneuver = (
            self.green_turn.state != "FOLLOW"
            or (rotating(self.last_state) and self.last_state != "FINISH_APPROACH")
            or obs.direction in GREEN_DIRECTIONS
        )

        if maneuver:
            self.finish_red_seen_at = None
            self.finish_red_frames = 0
            self.finish_silver_frames = 0
            return False

        on_red = (
            red_low_y is not None
            and red_low_y >= FINISH_RED_NEAR_Y
        )

        # Red under the robot must be seen for several frames in a row before it is remembered.
        self.finish_red_frames = (
            self.finish_red_frames + 1 if on_red else 0
        )

        if self.finish_red_frames >= FINISH_RED_CONFIRM_FRAMES:
            self.finish_red_seen_at = now

        if (
            self.finish_red_seen_at is None
            or now - self.finish_red_seen_at > FINISH_SEQUENCE_TIMEOUT
        ):
            self.finish_red_seen_at = None
            self.finish_silver_frames = 0
            return False

        silver_ok = (
            silver_y is not None
            and silver_low_y is not None
            and silver_low_y >= FINISH_STOP_Y
            and (
                not on_red
                or red_y is None
                or silver_y >= red_y - 0.05
            )
        )

        # Likewise, one frame of glare is not enough to confirm the foil.
        self.finish_silver_frames = (
            self.finish_silver_frames + 1 if silver_ok else 0
        )

        return (
            self.finish_silver_frames >= FINISH_SILVER_CONFIRM_FRAMES
        )

    def finish_approach(self, obs, now):
        """v18.14: on the red paper, drive straight instead of following / searching for the line (the line
        ends at the red paper). Starts once red under the robot is confirmed, or as soon as red is under the
        robot and the line has disappeared. Ends with a stop when the foil is confirmed (finish_detected),
        or FINISH_PAST_RED_TIME after the red has left the bottom of the view (the robot is then on the
        foil even if the crumpled foil is not recognised), or after FINISH_APPROACH_TIMEOUT at the latest."""
        if self.green_turn.state != "FOLLOW" or obs.direction in GREEN_DIRECTIONS:
            self.finish_approach_started = None
            return None
        red_low_y = obs.finish[3]
        on_red = red_low_y is not None and red_low_y >= FINISH_RED_NEAR_Y
        if self.finish_approach_started is None:
            if now < self.finish_ignore_red_until:
                return None
            line_gone = all(v is None for v in obs.positions.values())
            if self.finish_red_seen_at is None and not (on_red and line_gone):
                return None
            self.finish_approach_started = now
            self.finish_red_under_at = now
            self.finish_silver_seen = 0
        if on_red:
            self.finish_red_under_at = now
        if obs.finish[2] is not None and obs.finish[2] >= FINISH_STOP_Y:
            self.finish_silver_seen += 1
        if (now - self.finish_red_under_at > FINISH_PAST_RED_TIME
                or now - self.finish_approach_started > FINISH_APPROACH_TIMEOUT):
            if self.finish_silver_seen >= FINISH_SILVER_CONFIRM_FRAMES:
                self.finish_reached_at = now      # red then foil: on the finish area, stop here
                return None
            # (v18.18) red without any silver foil is not the finish (a red object on the course):
            # forget it and go back to following the line.
            self.finish_approach_started = None
            self.finish_red_seen_at = None
            self.finish_red_frames = 0
            self.finish_silver_frames = 0
            self.finish_ignore_red_until = now + FINISH_RED_IGNORE_TIME
            return None
        self.active_controller = "FINISHING"
        return (clamp(GAP_SPEED + GAP_TRIM, 0.0, MAX_SPEED), clamp(GAP_SPEED - GAP_TRIM, 0.0, MAX_SPEED),
                "FINISH_APPROACH")

    def decide(self, obs, now):
        if self.stopped:
            return self.stop(self.reason)

        if self.finish_reached_at is None and self.finish_detected(obs, now):
            self.finish_reached_at = now
        if self.finish_reached_at is None:
            approach = self.finish_approach(obs, now)
            if approach is not None:
                return approach
        if self.finish_reached_at is not None:
            if now - self.finish_reached_at < FINISH_ROLL_TIME:
                self.active_controller = "FINISHING"
                return BASE_SPEED, BASE_SPEED, "FINISH_ROLL"
            self.stopped = True
            self.reason = "FINISH_LINE_DETECTED (red band followed by silver foil)"
            self.active_controller = "FINISHED"
            return 0.0, 0.0, self.reason

        # Green may pre-empt a black-line pivot only if a junction is visible (the crossbar caused it),
        # and never interrupts a gap crossing.
        line_turning = self.gap.black_line.turn_started is not None
        # (from v18.21) a pivot on a corner (the line under the robot, in the near band, is still well off to
        # the side) is finished first; only a pivot caused by a crossbar (near band still on the approach line)
        # may be pre-empted by green. Starting the marker turn half-way round a loop corner made the robot
        # meet the junction at an angle and turn onto the wrong arm.
        near_now = obs.positions.get("near")
        mid_corner = line_turning and (near_now is None or abs(near_now) > GREEN_PREEMPT_NEAR_MAX)
        can_start_green = self.gap.gap_started is None and (not line_turning or obs.junction_y is not None) \
            and not mid_corner
        command = self.green_turn.step(obs, now, can_start=can_start_green, last_command=self.last_command)

        if command is not None:
            self.active_controller = "GREEN_TURN"
            if self.green_turn.stopped:
                return self.stop(self.green_turn.reason)
            if command[2] != "GREEN_DONE":
                return command
            # Turn finished: fresh line controller, and drive on in this same frame instead of sending (0, 0).
            self.gap = GapCrossingController()

        command = self.gap.step(obs.positions, now)
        self.active_controller = "GAP_CROSSING" if self.gap.gap_started is not None else "BLACK_LINE"
        if self.gap.black_line.stopped:
            return self.stop(command[2])
        return command
