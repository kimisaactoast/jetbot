"""JetBot line follower v25 = v23 with the MEMORY steering network (current frame + frames 0.2/0.4/0.8 s ago).
v23 = v22 with the MEASURED motor model (deadband 0.044, track 120 mm) and v18-speed sharp turns.
v22 = v21 + learned steering (steer_net.py / steer_net.pth): a small CNN predicts
where the route goes next and replaces the hand-written line following, corner, jog and gap code.
Green markers, green turns, finish detection stay rule-based. v21 = v20 + counter-rotating sharp turns. v20 = v19 + floor tape memory + finish check on the robot's own line.
(Loop mode and grid-aligned green turns are implemented but switched off - LOOP_MODE / GRID_TURNS.)
See DESIGN_v20.md. The SAME file runs on the robot and in the simulator (--core jetbot_core_v20).

Controllers still think in linear 'speed units' (0.12 = normal driving speed); motor_command() maps them to
set_motors() values that the real motors follow linearly (calibrated: deadband 0.08, 0.12 -> 125 mm/s).
No JetBot hardware imports; every controller takes `now` as an argument, so the simulator can drive it
with a simulated clock.
"""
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

# ---------------------------------------------------------------- v19: motor deadband compensation
# Calibrated on the robot: a wheel stops below 0.08 (MOTOR_DEADBAND), and set_motors(0.12, 0.12) drives at
# 125 mm/s. Every command c the controllers produce is sent as  sign(c) * (MOTOR_DEADBAND + |c| * MOTOR_SCALE),
# so wheel speed is proportional to c: 0.12 -> 0.12 (125 mm/s), 0.06 -> 0.10 (62 mm/s), 0.02 -> 0.087 (21 mm/s).
MOTOR_DEADBAND = 0.044     # v23: MEASURED 0.12 -> 125 mm/s, 0.20 -> 257 mm/s: speed = 1650*(c - 0.044)
MOTOR_SCALE = (0.12 - MOTOR_DEADBAND) / 0.12     # = 0.63; keeps 0.12 unchanged (v19-v22 had 0.33: steering /3)
MOTOR_MIN_COMMAND = 0.004                         # below this a wheel is simply stopped

# ---------------------------------------------------------------- measured geometry / timing
# v19: in compensated units an in-place turn at 0.15 is 156 mm/s per wheel (was 219 uncompensated):
# 2.15 s * 219 / 156. Re-measure with spin_test() through motor_command().
ROTATION_TIME_360 = 2.42    # v23: 0.15 (controller units) = 156 mm/s per wheel, track 120 mm -> pi*120/156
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
FINISH_ROLL_TIME = 0.0

# ---------------------------------------------------------------- black-line controller
TURN_ENTER = 0.55
TURN_EXIT = 0.22
TURN_EXIT_MIDDLE = 0.35     # middle band need only be roughly aligned; the next bend may already be visible
LOOKAHEAD_GAIN = 0.40
ZIGZAG_SPREAD = 0.60        # near and far on opposite sides by this much = two bends in view
STEERING_FILTER_ALPHA = 0.55  # light smoothing; lower is smoother but slower to react
BAND_WEIGHTS = {"near": 0.45, "middle": 0.35, "far": 0.20}
TURN_PROGRESS = 0.03
TURN_STALL_TIMEOUT = 0.8    # fail only if the error stops shrinking for this long
TURN_HARD_TIMEOUT = 0.5 * LINE_PIVOT_TIME_360   # never rotate more than ~180 degrees
SEARCH_TIMEOUT = LINE_PIVOT_TIME_360 / 3.0      # search up to ~120 degrees

LINE_CENTER_LIMIT = 0.22         # near + middle centred -> ignore the far band (side branches)
LINE_MIDDLE_CENTER_LIMIT = 0.35
LINE_TURN_NEAR_MIN = 0.40        # a pivot needs near AND middle on the same side...
LINE_TURN_MIDDLE_MIN = 0.20
LINE_TURN_CONFIRM_FRAMES = 3     # ...for this many frames
LINE_TURN_NEAR_ONLY_MIN = 0.70   # corner where the middle band is empty
LINE_TURN_NEAR_ONLY_FRAMES = 5
LINE_PENDING_ERROR_LIMIT = 0.30  # steering limit while a pivot is not yet confirmed

# ---------------------------------------------------------------- gap crossing
GAP_SPEED = BASE_SPEED
GAP_TIMEOUT = 2.3
GAP_STEER_LIMIT = 0.015
GAP_APPROACH_FRAMES = 3
GAP_APPROACH_MAX_AGE = 0.6
GAP_ALIGNMENT = 0.25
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
GREEN_PASS_FRAMES = 2           # frames the crossbar must read as "under the camera"
GREEN_NO_JUNCTION_WAIT = 0.30   # crossbar never seen while advancing: assume already under the camera
GREEN_ADVANCE_TIMEOUT = 2.0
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
GREEN_SLOW_ZONE = 0.6           # line within this offset in near or middle -> slow down
FEEDFORWARD_FRACTION = 0.75     # fraction of the expected angle done fast, open-loop
# ---------------------------------------------------------------- v19b: path tracing line follower
# Image point -> floor point relative to the WHEEL AXLE, from the camera model fitted to a real frame
# (sim/camera.py). Bilinear interpolation between these grid points.
GROUND_ROWS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
GROUND_COLS = [0, 28, 56, 84, 112, 140, 168, 196, 223]
# forward distance from the wheel axle (mm) of image point (row, col)
GROUND_X = [
    [60, 714, 428, 370, 366, 412, 619, 60, 60],
    [2796, 425, 320, 292, 290, 313, 395, 1166, 60],
    [610, 309, 259, 244, 243, 255, 296, 492, 60],
    [345, 242, 217, 208, 207, 214, 236, 313, 60],
    [252, 204, 189, 184, 184, 188, 200, 238, 631],
    [201, 177, 168, 165, 165, 168, 175, 194, 305],
    [168, 156, 152, 150, 150, 151, 155, 165, 205],
    [144, 140, 138, 138, 138, 138, 139, 143, 155],
    [124, 125, 126, 126, 126, 126, 125, 125, 122],
    [110, 114, 116, 117, 117, 116, 115, 111, 101],
    [98, 104, 107, 108, 108, 107, 105, 99, 84],
    [87, 96, 99, 101, 101, 100, 96, 89, 71],
    [78, 88, 92, 94, 94, 92, 89, 80, 59],
    [69, 80, 85, 87, 87, 85, 81, 71, 47],
    [60, 73, 78, 81, 81, 79, 74, 63, 36],
    [52, 66, 72, 75, 75, 73, 67, 55, 26],
    [44, 59, 66, 69, 69, 67, 61, 48, 16],
    [36, 53, 60, 63, 64, 61, 54, 40, 5],
]
# distance to the LEFT of the robot centre line (mm)
GROUND_Y = [
    [0, 544, 170, 51, -36, -145, -426, 0, 0],
    [3932, 315, 125, 39, -28, -108, -265, -1460, 0],
    [829, 225, 100, 32, -23, -87, -195, -597, 0],
    [457, 173, 82, 27, -19, -72, -153, -371, 0],
    [329, 145, 71, 24, -17, -63, -129, -279, -1636],
    [261, 125, 64, 22, -15, -56, -112, -226, -778],
    [218, 111, 57, 20, -14, -51, -100, -192, -522],
    [188, 100, 53, 18, -13, -46, -90, -168, -399],
    [166, 91, 48, 17, -12, -43, -82, -149, -323],
    [150, 84, 45, 16, -11, -40, -77, -136, -277],
    [138, 79, 43, 15, -11, -38, -72, -125, -246],
    [129, 74, 41, 14, -10, -36, -68, -117, -223],
    [121, 71, 39, 14, -10, -34, -65, -111, -206],
    [115, 67, 37, 13, -9, -33, -62, -105, -191],
    [110, 65, 36, 13, -9, -32, -59, -100, -182],
    [106, 63, 35, 12, -9, -31, -57, -97, -174],
    [103, 61, 34, 12, -8, -30, -56, -94, -169],
    [101, 60, 33, 12, -8, -29, -55, -92, -166],
]
IMAGE_CENTER_X = 112.0
SPEED_MM_PER_UNIT = 125.0 / 0.12   # calibrated: 0.12 -> 125 mm/s (with deadband compensation: linear)
TRACK_MM = 120.0                   # v23: from spin_test (2.15 s at raw 0.15 = 174 mm/s) with the measured motor model

TRACE_START_Y = 0.90        # where the trace starts (just above the chassis)
TRACE_START_MIN_Y = 0.62    # look this high for the start of the line
TRACE_TOP_Y = 0.12          # trace up to here (~330 mm ahead)
TRACE_STEP = 2              # rows
TRACE_LINK = 3              # px: a run must touch the previous row's run (+- this) to be the same tape
TRACE_WIDE = 2.2            # run wider than this x tape width = crossbar / corner leg
TRACE_MERGED = 1.25         # wider than this: a branch merges, follow the line's undisturbed edge
TRACE_MAX_MISSES = 3        # steps without tape before the trace ends
TRACE_START_MAX_WIDTH = 0.35
TRACE_START_CANDIDATES = 3  # starting points tried (nearest to the previous line position first)
TRACE_START_PENALTY = 0.3   # points of path length per px away from the previous position
TRACE_CONTINUE_BONUS = 15
TRACE_CORNER_MIN_POINTS = 8 # a line shorter than this cannot tell a corner from a slanted dash
CORNER_MIN_MASS = 60        # px of CONNECTED tape beside the line end to call it a corner
CORNER_SIDE_RATIO = 2.0
CORNER_MIN_REACH = 2.5
JOG_MAX_LEG_MM = 110        # a corner leg shorter than this that turns again = jog: plan both turns
JOG_LEG_HALF_MM = 14        # half width of the leg band (tape 17.5 mm + tolerance)
JOG_LEAD_MM = 6      # the leg must reach this many tape widths sideways from the line

FOLLOW_SPEED = 0.12         # speed units (compensated, so 0.12 = 125 mm/s and 0.06 = 62 mm/s)
FOLLOW_MIN_SPEED = 0.06
LOOKAHEAD_Y = 0.38          # pure-pursuit target row (~155 mm ahead)
PP_GAIN = 1.0
NEAR_AIM_Y = 0.70           # near pursuit point (~95 mm ahead)
NEAR_WEIGHT = 0.5
CURVATURE_SLOWDOWN = 250.0  # speed / (1 + this * |curvature 1/mm|)
MAX_WHEEL = 0.25

CORNER_CONFIRM = 2          # frames
CORNER_ARM_MM = 230         # start the corner manoeuvre when the vertex is this close to the axle
CORNER_STRAIGHT_SLOPE = 0.6 # |dx/dy| of the line into the vertex (px/row): more = robot not lined up, just follow
CORNER_STRAIGHT_RESID = 0.35  # max deviation of the traced line from a straight line (x tape width)
CORNER_SPEED = 0.10
CORNER_PIVOT_LEAD_MM = 8    # start pivoting this far before the axle reaches the vertex
CORNER_BLIND_MM = 100       # closer than this the vertex is too near the image bottom: dead-reckon the rest
CORNER_RECEDE_MM = 35       # the vertex jumped this much further away: a different corner, re-evaluate
CORNER_AIM_Y = 0.72         # during the approach steer on the line just ahead (keeps the robot square to it)
PIVOT_SPEED = 0.15
PIVOT_SLOW_SPEED = 0.07
PIVOT_MIN_DEG = 35
PIVOT_MAX_DEG = 200
PIVOT_DONE_TOL = 0.18       # new line start within this of the centre = done
PIVOT_AHEAD = 0.25
PIVOT_ANGLE_TOL = 20        # with a measured corner angle: accept the line from angle-25 deg, stop at angle+25
CORNER_COOLDOWN = 0.35

GAP_MAX_MM = 330
GAP_CORNER_CHECK_MM = 120   # early in a gap, a broad one-sided stroke at the bottom = a missed corner
GAP_RECENT = 0.8            # s: the line must have ended straight within this time to call a gap
GAP_REACQUIRE_X = 0.40
SEARCH_FIRST_DEG = 200
SEARCH_TOTAL_DEG = 560
GREEN_TRUST_MM = 85         # v19: crossbar distances closer than this are biased (chassis occlusion): dead-reckon
GREEN_PIVOT_LEAD_MM = 5     # v19: start the green turn this far before the axle is over the crossbar
GREEN_CHAIN_VOTES = 1       # v19: a valid marker seen late in a turn is enough to chain the next junction
GREEN_STRAIGHT_SLOPE = 0.7  # v19: act on a marker only when the line into it is this straight
GREEN_STRAIGHT_RESID = 0.6
GREEN_ANGLE_TOL = 25        # v19: green turns end between 90-25 and 90+25 deg (U-turn 180 +- 25)
GREEN_PATH_CENTERED = 0.20  # ...as soon as the traced line starts within this of the centre
# ---------------------------------------------------------------- v20: loop tiles
# A loop's exit turn always has the same direction as its entry turn (enter turning left -> the square is on
# the robot's right -> the exit stub points out to the left). Loops are recognised at the entry junction:
# both ends of the crossbar (the loop's side) bend away within ~110 mm; a plain T's arms run straight out.
LOOP_END_MIN_MM = 75        # crossbar pixels this far sideways from the junction count as its 'ends'
LOOP_END_MAX_MM = 175
LOOP_BENT_MM = 25           # an end pixel this far beyond the crossbar line = bent away
LOOP_BENT_FRACTION = 0.45   # share of end pixels bent away for that end to count as a loop corner
LOOP_STRAIGHT_FRACTION = 0.2
LOOP_MIN_END_PIXELS = 25
LOOP_AHEAD_MIN_MM = 35      # window straight ahead of the junction (beyond the crossbar) ...
LOOP_AHEAD_MAX_MM = 110     # ... that must be empty for a loop entry
LOOP_AHEAD_HALF_MM = 15
LOOP_VOTE_MIN_MM = 80       # vote only while the crossbar is at least this far ahead of the camera
LOOP_VOTES = 2              # frames during the advance that must see the loop shape
LOOP_SPEED = 0.10           # driving round the loop
LOOP_MAX_TRAVEL_MM = 1100
LOOP_MIN_EXIT_TRAVEL_MM = 0    # (v20 test: 220 blocked adjacent-side exits - disabled)
LOOP_EXIT_CHAIN_START = 0.25   # fraction of the expected turn after which a loop-exit turn remembers markers
PURSUIT_CORRIDOR = 6.0      # in a loop: pursuit target stays on the straight part of the line (px)

# ---------------------------------------------------------------- v20: floor tape memory
# Every traced line point is stored in floor coordinates and carried along with the robot's own motion
# (commanded wheel speeds - linear after deadband compensation). When the camera loses the line, the
# remembered tape near the robot tells where it went.
MEMORY_SECONDS = 2.5
MEMORY_RADIUS_MM = 350
MEMORY_AHEAD_MIN_MM = 25    # remembered tape ahead of the axle between these = follow it blind
MEMORY_AHEAD_MAX_MM = 170
MEMORY_SIDE_MIN_MM = 35     # remembered tape this far to one side (and not behind) = turn towards it
MEMORY_MIN_POINTS = 4
MEMORY_SPEED = 0.08

# ---------------------------------------------------------------- v20: green turns relative to the line
APPROACH_ANGLE_TOP_Y = 0.20 # use the traced line below this row (~185 mm) to measure its direction
TURN_LINE_MAX_CORR = 40     # deg: the turn target is 90 +- at most this
GRID_GAIN = 0.3            # smoothing of the grid estimate
GRID_MIN_SPAN_MM = 120     # the straight line must span this much floor (zig-zag legs are shorter)
GRID_OUTLIER_DEG = 12      # measurements this far from a fresh estimate are ignored
GRID_MAX_TURN_CMD = 0.03   # only while driving nearly straight (wheel command difference)
GRID_RESET_TRAVEL_MM = 400 # older than this: replace instead of smoothing
GRID_MAX_TRAVEL_MM = 1500  # odometry drift: forget the grid after this much motion without a straight line
APPROACH_MAX_ANGLE = 30     # larger measured angles are a branch, not the approach line

# ---------------------------------------------------------------- v20: finish
FINISH_RED_AT_LINE_END = 0.3   # share of red pixels just beyond the traced line's end
# v20 experiments that did NOT improve the randomized benchmark (80-run ablation vs. all-off baseline
# 10/80 finished, 45.3% mean route): loop mode 11/80, 42.6%; grid-aligned green turns 8/80, 44.8%.
# Floor memory alone: 13/80, 50.0% -> kept. The code stays for reference; switch on here to experiment.
LOOP_MODE = False
# v22: learned steering
NN_STEERING = True
NN_GAP_MAX_MM = 320         # v25: cross a gap straight for at most this far (longest course gap: 245 mm)
NN_GAP_STRAIGHT_DEG = 12
NN_GAP_REACQUIRE_FRAMES = 3 # ... and keep going straight until the line is back for this many frames    # ... only if the line ran straight ahead when it ended
NN_MEMORY = True            # v25: memory network (current + earlier frames); False = v22/v23 single-frame net
NN_WEIGHTS = "steer_seq_weights.npz" if NN_MEMORY else "steer_net_weights.npz"   # next to this file (or one folder up)
NN_AIM_MM = 120.0           # steer toward the predicted route point this far along (40/80/120/160/200)
NN_SPEED = 0.12
NN_TURN_GAIN = 1.0          # v22b: scales pure-pursuit curvature; raise if the robot runs wide in curves
SHARP_START_DEG = 20        # v22b: start blending in the counter-rotating turn at this angle ...
SHARP_FULL_DEG = 40         # ... and turn fully (inner wheel reversed) from this angle
NN_CMD_HOLD_MM = 300        # keep a marker's turn command this far past the last sighting
NN_CMD_DONE_DEG = 60        # ... or until the robot has turned this much
NN_JUNCTIONS = True         # True: the network also takes marked junctions (no rule-based green turns)
# v21: counter-rotating wheels for sharp turns while following the line
SHARP_TURN_DEG = 45         # aim point this far off the heading -> turn with the inner wheel reversed
SHARP_INNER_RATIO = 0.44    # v23: inner wheel = -ratio * outer -> about -75 mm/s, like v18's pivot (raw -0.09)
SHARP_OUTER_SPEED = 0.168   # v23: about 175 mm/s, like v18's TURN_SPEED (raw 0.15)
GRID_TURNS = False
# === PARAMETERS END ===


def clamp(value, low, high):
    return max(low, min(high, value))


def motor_command(c):
    """v19: linear speed units -> set_motors() value, compensating the motor deadband."""
    if abs(c) < MOTOR_MIN_COMMAND:
        return 0.0
    return float(np.copysign(MOTOR_DEADBAND + abs(c) * MOTOR_SCALE, c))

# -------------------- perception
Observation = namedtuple("Observation",
                         "positions direction junction_y zone_markers markers crossing finish "
                         "junctions marker_junction_y junction_lines mask red frame")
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

def detect_line(frame, gray, green_colour):
    height, width = frame.shape[:2]
    _, mask = cv2.threshold(gray, BLACK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    # dark green tape must never be mistaken for black tape
    mask[cv2.dilate(green_colour, np.ones((5, 5), np.uint8)) > 0] = 0
    overlay = frame.copy()
    positions, crossing = {}, set()
    for name, top, bottom in BANDS:
        y0, y1 = int(top * height), int(bottom * height)
        strip = mask[y0:y1, :]
        contours = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        positions[name] = None
        if contours:
            contour = max(contours, key=cv2.contourArea)
            fraction = cv2.contourArea(contour) / float(strip.size)
            m = cv2.moments(contour)
            if 0.005 < fraction < 0.80 and m["m00"] > 0:
                cx = m["m10"] / m["m00"]
                if cv2.boundingRect(contour)[2] > CROSS_BAND_WIDTH * width:   # junction in this band
                    sx = through_line_x(strip)
                    if sx is not None:
                        cx = sx
                        crossing.add(name)
                positions[name] = (cx - width / 2.0) / (width / 2.0)
                cv2.circle(overlay, (int(cx), (y0 + y1) // 2), 4, (0, 255, 0), -1)
        cv2.rectangle(overlay, (0, y0), (width - 1, y1), (255, 0, 0), 1)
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
        if y_at_marker < marker["y"]:
            above.append(y)
    if not above:
        return None
    nearest = max(above) / height
    return nearest if marker["y"] / height - nearest <= GREEN_JUNCTION_MAX_GAP else None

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
    Returns (red_y, silver_y, silver_low_y) as fractions of image height, each None if not seen."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    y0, y1 = int(height * FINISH_ROI_TOP), int(height * FINISH_ROI_BOTTOM)
    roi = hsv[y0:y1]
    red1 = cv2.inRange(roi, np.array([0, 75, 45], np.uint8), np.array([12, 255, 255], np.uint8))
    red2 = cv2.inRange(roi, np.array([168, 75, 45], np.uint8), np.array([180, 255, 255], np.uint8))
    red = cv2.bitwise_or(red1, red2)
    silver = cv2.inRange(roi, np.array([0, 0, 135], np.uint8), np.array([180, 75, 255], np.uint8))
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
    # (red band centre, silver band centre, lowest silver edge = how close the foil is to the robot)
    return (None if red_y is None else red_y[0],
            None if silver is None else silver[0],
            None if silver is None else silver[1])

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
    # v20: red tape is dark enough to pass as black line. It is never line: take it out of the tape mask, so
    # a traced line ENDS at the red band (used by the finish check).
    red = cv2.inRange(hsv, np.array([0, 75, 45], np.uint8), np.array([12, 255, 255], np.uint8))
    red |= cv2.inRange(hsv, np.array([168, 75, 45], np.uint8), np.array([180, 255, 255], np.uint8))
    red = cv2.dilate(red, np.ones((5, 5), np.uint8))
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(red))
    obs = Observation(positions, direction, junction_y, zone, markers, crossing, finish,
                      junctions, marker_junction_y, junction_lines, mask, red, frame)
    return obs, overlay, green_roi

# -------------------- black line
class BlackLineController:
    """Follow black tape, pivot on sharp bends, and search briefly when the tape is lost.

    One step() per frame:  line lost? -> search  |  else compute error -> manage pivot -> follow.
    """
    def __init__(self):
        self.stopped = False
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
            if near_and_middle_agree:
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

    def gap_commands(self):
        return (clamp(GAP_SPEED + self.saved_correction, 0.0, MAX_SPEED),
                clamp(GAP_SPEED - self.saved_correction, 0.0, MAX_SPEED),
                "GAP: forward, awaiting tape")

    def step(self, positions, now):
        if self.black_line.stopped:
            return 0.0, 0.0, "STOP: controller stopped"
        near, middle = positions.get("near"), positions.get("middle")
        values = [v for v in positions.values() if v is not None]

        if self.gap_started is not None:
            if now - self.gap_started >= GAP_TIMEOUT:
                return self.black_line.stop("gap crossing timed out")
            self.confirm_frames = self.confirm_frames + 1 if (near is not None and middle is not None) else 0
            if self.confirm_frames < GAP_CONFIRM_FRAMES:
                return self.gap_commands()
            self.gap_started = None
            self.confirm_frames = 0
            self.black_line.lost_started = None
            self.black_line.last_direction = 0

        if not values:
            recent = self.straight_seen is not None and now - self.straight_seen <= GAP_APPROACH_MAX_AGE
            if self.black_line.turn_started is None and recent and self.straight_frames >= GAP_APPROACH_FRAMES:
                self.gap_started = now
                self.straight_frames = 0
                self.straight_seen = None
                self.confirm_frames = 0
                return self.gap_commands()
            return self.black_line.step(positions, now)

        left, right, state = self.black_line.step(positions, now)
        aligned = max(abs(v) for v in values) <= GAP_ALIGNMENT
        straight = len(values) >= 2 and max(values) - min(values) <= GAP_STRAIGHT_SPREAD
        if state == "FOLLOW" and near is not None and aligned and straight:
            if self.straight_seen is None or now - self.straight_seen > GAP_APPROACH_MAX_AGE:
                self.straight_frames = 0
            self.straight_frames += 1
            self.straight_seen = now
            correction = clamp((left - right) / 2.0, -GAP_STEER_LIMIT, GAP_STEER_LIMIT)
            self.saved_correction = 0.5 * self.saved_correction + 0.5 * correction
        elif state != "FOLLOW" or not aligned or (len(values) >= 2 and not straight):
            self.straight_frames = 0
            self.straight_seen = None
        return left, right, state

# -------------------- green
GREEN_DIRECTIONS = ("LEFT", "RIGHT", "BOTH")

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
        self.cooldown_until = 0.0
        self.approach_command = (BASE_SPEED, BASE_SPEED)
        self.ramp_from = self.approach_command
        self.stopped = False
        self.reason = ""
        self.gate = ""                # why a visible marker is not acted on yet (shown in the log)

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
        allowed = getattr(self, "allowed", None)
        if allowed is not None and direction in GREEN_DIRECTIONS and direction not in allowed:
            # v20: in a loop only the exit direction (= entry direction) is possible
            self.gate = "loop: ignore %s" % direction
            direction = "NONE"
        if direction in GREEN_DIRECTIONS and now >= self.cooldown_until:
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
        self.maneuver_id = getattr(self, "maneuver_id", 0) + 1     # v20: lets the coordinator see new manoeuvres
        self.direction = decided
        self.votes.clear()
        self.both_votes = 0
        self.recheck_until = now + GREEN_RECHECK_TIME
        self.approach_command = tuple(last_command)
        if decided == "BOTH":
            self.begin_turn(now)          # dead end: turn around before the junction, no advance
        else:
            self.begin_advance(now, self.vote_junction_y, chained)   # keep rolling, no stop

    def confirmed(self, votes=None, needed=None):
        needed = GREEN_VOTES_NEEDED if needed is None else needed
        counts = {d: 0 for d in GREEN_DIRECTIONS}
        for _, d in (self.votes if votes is None else votes):
            counts[d] += 1
        if counts["BOTH"] >= needed:
            return "BOTH"
        left, right = counts["LEFT"], counts["RIGHT"]
        if max(left, right) >= needed and left != right:
            return "LEFT" if left > right else "RIGHT"
        return None

    # ------------------------------------------------------------ 2. advance until the axle is over the junction
    def begin_advance(self, now, crossbar_y=None, chained=False):
        self.turn_target = 90.0                     # v20: set from the approach line's angle by the coordinator
        self.junction_dist = None                   # v19: axle -> crossbar distance at its last sighting (mm)
        self.junction_travel = 0.0
        self.advance_last_t = now
        if crossbar_y is not None:
            self.junction_dist = row_to_ground(112.0, crossbar_y * 224.0)[0]
        self.junction_seen = crossbar_y is not None
        self.last_junction_y = crossbar_y           # v15: the crossbar the marker belongs to
        self.reacquire = chained                    # v17: robot just rotated, crossbar may have moved
        self.passed_frames = 0
        self.post_started = None
        self.enter("GREEN_ADVANCE", now)

    def advance_step(self, obs, now):
        """Returns a drive command, or None once the turn has been started."""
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
        self.junction_travel += (now - self.advance_last_t) * GREEN_ADVANCE_SPEED * SPEED_MM_PER_UNIT
        self.advance_last_t = now
        if self.post_started is None:
            jy = self.track_crossbar(obs)
            if jy is not None:
                self.junction_seen = True
                self.last_junction_y = jy
                d = row_to_ground(112.0, jy * 224.0)[0]
                if d >= GREEN_TRUST_MM or self.junction_dist is None:
                    # near the image bottom the chassis hides half the crossbar: its centre reads too far
                    self.junction_dist = d
                    self.junction_travel = 0.0
                under = jy >= JUNCTION_EXIT_Y
            elif self.junction_seen:
                under = self.last_junction_y >= JUNCTION_NEAR_Y
            else:
                under = elapsed >= GREEN_NO_JUNCTION_WAIT
            self.passed_frames = self.passed_frames + 1 if under else 0
            if self.passed_frames >= GREEN_PASS_FRAMES:
                self.post_started = now
        if self.post_started is not None:
            if self.junction_dist is not None:
                # v19: drive on until the axle is over the crossbar (distance from the camera table)
                lead = GREEN_PIVOT_LEAD_MM + 0.06 * GREEN_ADVANCE_SPEED * SPEED_MM_PER_UNIT
                if self.junction_travel >= self.junction_dist - lead:
                    return None
            elif now - self.post_started >= GREEN_POST_JUNCTION_TIME:
                return None
        label = "GREEN_ADVANCE_BLIND" if self.post_started is not None else "GREEN_ADVANCE"
        p = getattr(self, "path", None)
        if self.post_started is None and p is not None and len(p.points) >= 6:
            # v19: steer on the traced approach line (it runs straight through the junction)
            target_y = max(LOOKAHEAD_Y * 224.0, p.end_y)
            l, r, v, _ = pursuit(p, GREEN_ADVANCE_SPEED, target_y)
            return l, r, label
        speed = clamp(GREEN_ADVANCE_SPEED, 0.0, MAX_SPEED)
        return speed, speed, label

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
        return min(near, key=lambda y: abs(y - last)) if near else None

    # ------------------------------------------------------------ 3. ramp into the turn, rotate, reacquire
    def begin_turn(self, now):
        self.turned_deg = 0.0                # v19: integrated from the (linear) commanded rotation speed
        self.turn_last_t = now
        self.turn_last_speed = 0.0
        self.ramp_from = self.approach_command
        self.departed = False
        self.reacquire_frames = 0
        self.seen_ahead = False
        self.cross_frames = 0
        self.chain_votes = []
        self.enter("GREEN_TURN", now)

    def turn_command(self, positions, elapsed):
        target = 180.0 if self.direction == "BOTH" else getattr(self, "turn_target", 90.0)
        slow = getattr(self, "turned_deg", 0.0) >= target - GREEN_ANGLE_TOL
        speed = clamp(GREEN_TURN_SLOW_SPEED if slow else GREEN_TURN_SPEED, 0.0, MAX_SPEED)
        self.turn_last_speed = speed
        suffix = "_SLOW" if slow else ""
        if self.direction == "RIGHT":
            return speed, -speed, "GREEN_TURN_RIGHT" + suffix
        label = "GREEN_U_TURN" if self.direction == "BOTH" else "GREEN_TURN_LEFT"
        return -speed, speed, label + suffix

    def line_crossed(self, positions):
        """v18: has the new line swept across the centre of the view?
        ahead > 0: line is still on the side the robot is turning towards (it moves toward the centre).
        The old line moves away from the centre on the other side, so it never counts as 'ahead'."""
        values = [v for v in (positions.get("near"), positions.get("middle")) if v is not None]
        if not values:
            return False
        offset = sum(values) / len(values)
        ahead = offset if self.direction == "RIGHT" else -offset    # LEFT and U-turn rotate left
        if ahead > GREEN_AHEAD_MIN:
            self.seen_ahead = True
        elif ahead < -GREEN_AHEAD_MIN:
            self.seen_ahead = False      # a line well past the centre is some other stroke: start over
        return self.seen_ahead and ahead <= GREEN_CROSS_TOL

    def turn_step(self, obs, now):
        positions = obs.positions
        elapsed = now - self.state_started
        centered = line_centered(positions)
        if not centered:
            self.departed = True

        # Smooth blend from the last forward command to the in-place turn (smoothstep).
        if elapsed < GREEN_TURN_RAMP_TIME:
            a = clamp(elapsed / GREEN_TURN_RAMP_TIME, 0.0, 1.0)
            blend = a * a * (3.0 - 2.0 * a)
            target_left, target_right, _ = self.turn_command(positions, 0.0)
            start_left, start_right = self.ramp_from
            return (start_left + blend * (target_left - start_left),
                    start_right + blend * (target_right - start_right), "GREEN_TURN_RAMP")

        turn_elapsed = elapsed - GREEN_TURN_RAMP_TIME
        uturn = self.direction == "BOTH"
        # v19: rotation angle so far (motors are linear after deadband compensation)
        self.turned_deg += (now - self.turn_last_t) * (self.turn_last_speed / 0.15) * 360.0 / ROTATION_TIME_360
        self.turn_last_t = now
        target = 180.0 if uturn else getattr(self, "turn_target", 90.0)
        p = getattr(self, "path", None)
        x0 = None
        if p is not None and len(p.points) >= 4:
            x0 = (p.points[0][0] - 112.0) / 112.0
        near_target = self.turned_deg >= target - GREEN_ANGLE_TOL
        angle_done = ((near_target and x0 is not None and abs(x0) <= GREEN_PATH_CENTERED)
                      or self.turned_deg >= target + GREEN_ANGLE_TOL)
        if turn_elapsed >= (UTURN_TIMEOUT if uturn else GREEN_TURN_TIMEOUT):
            return self.stop("green turn timed out")
        minimum = UTURN_MIN_TIME if uturn else GREEN_TURN_MIN_TIME
        # v17: remember valid markers for the NEXT junction seen late in this turn
        expected = (2 if uturn else 1) * QUARTER_TURN_TIME
        if (getattr(self, "chain_enabled", True)
                and turn_elapsed >= getattr(self, "chain_start", GREEN_CHAIN_START) * expected
                and obs.direction in GREEN_DIRECTIONS):
            self.chain_votes.append((now, obs.direction))
            self.vote_junction_y = obs.marker_junction_y
        if self.chain_votes:
            self.gate = "chain %d/%d" % (len(self.chain_votes), GREEN_CHAIN_VOTES)
        if angle_done:
            self.reacquire_frames = GREEN_REACQUIRE_FRAMES     # done: fall through to the chain / finish code
            self.cross_frames = GREEN_CROSS_FRAMES
        elif not near_target:
            self.reacquire_frames = 0      # v19: band-based ending only near the expected angle
            self.cross_frames = 0
        else:
            if self.departed and centered:
                self.reacquire_frames += 1
            else:
                self.reacquire_frames = 0
            if self.departed and self.line_crossed(positions):
                self.cross_frames += 1
            else:
                self.cross_frames = 0
        if self.reacquire_frames < GREEN_REACQUIRE_FRAMES and self.cross_frames < GREEN_CROSS_FRAMES:
            return self.turn_command(positions, turn_elapsed)

        # v17: the next junction's marker was already confirmed during this turn: go straight into it.
        chained = self.confirmed(self.chain_votes, GREEN_CHAIN_VOTES)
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
        self.cooldown_until = now + GREEN_COOLDOWN
        self.votes.clear()
        return 0.0, 0.0, "GREEN_DONE"


# -------------------- v19b: path tracing
_GR = np.array(GROUND_ROWS, float)
_GC = np.array(GROUND_COLS, float)
_GX = np.array(GROUND_X, float)
_GY = np.array(GROUND_Y, float)


def _bilinear(table, r, c):
    i = int(np.clip(np.searchsorted(_GR, r) - 1, 0, len(_GR) - 2))
    j = int(np.clip(np.searchsorted(_GC, c) - 1, 0, len(_GC) - 2))
    fr = float(np.clip((r - _GR[i]) / (_GR[i + 1] - _GR[i]), 0, 1))
    fc = float(np.clip((c - _GC[j]) / (_GC[j + 1] - _GC[j]), 0, 1))
    top = table[i, j] * (1 - fc) + table[i, j + 1] * fc
    bot = table[i + 1, j] * (1 - fc) + table[i + 1, j + 1] * fc
    return top * (1 - fr) + bot * fr


def _full_ground_maps(size=224):
    rows = (np.arange(size) + 0.5) / size
    cols = np.arange(size) * 224.0 / size
    def expand(table):
        tmp = np.array([np.interp(cols, _GC, table[i]) for i in range(len(_GR))])     # (len rows, size)
        return np.array([np.interp(rows, _GR, tmp[:, j]) for j in range(size)]).T    # (size, size)
    return expand(_GX), expand(_GY)


GROUND_FX, GROUND_FY = _full_ground_maps()     # floor point (forward, left mm) of every pixel


def row_to_ground(x_px, y_px, width=224, height=224):
    """(forward mm from the axle, left mm) of an image point, from the fitted camera table.
    The steering reference is IMAGE_CENTER_X (as v18): left is measured from that column."""
    r = y_px / float(height)
    c = x_px * 224.0 / width
    fwd = _bilinear(_GX, r, c)
    left = _bilinear(_GY, r, c) - _bilinear(_GY, r, IMAGE_CENTER_X)
    return float(fwd), float(left)


def black_runs(row):
    cols = np.flatnonzero(row)
    if cols.size == 0:
        return []
    parts = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    return [(int(p[0]), int(p[-1])) for p in parts]


Path = namedtuple("Path", "points widths end_y continues corner left_mass right_mass slope beyond corner_angle jog")


def path_x(path, y):
    """x of the traced line at image row y (clamped to the traced part)."""
    ys = np.array([p[1] for p in path.points], float)[::-1]
    xs = np.array([p[0] for p in path.points], float)[::-1]
    return float(np.interp(y, ys, xs))


def trace_path(mask, ref_x, ref_w=20.0):
    """v19: try the few tape pieces nearest ref_x at the bottom of the view as starting points and keep the
    one that gives the longest line (mild preference for staying near ref_x). A single nearest-start choice
    could latch onto a side branch, e.g. the line the robot has just turned off."""
    height, width = mask.shape
    black = mask > 0
    max_w = min(max(1.8 * ref_w, ref_w + 10.0), TRACE_START_MAX_WIDTH * width)
    starts = []
    for y in range(int(TRACE_START_Y * height), int(TRACE_START_MIN_Y * height), -TRACE_STEP):
        runs = [r for r in black_runs(black[y]) if 2 <= r[1] - r[0] + 1 <= max_w]
        if runs:
            runs.sort(key=lambda r: abs((r[0] + r[1]) / 2.0 - ref_x))
            starts = [(r[0] + r[1]) / 2.0 for r in runs[:TRACE_START_CANDIDATES]]
            break
    if len(starts) <= 1:
        return _trace_from(mask, ref_x, ref_w)
    best, best_score = None, None
    for sx in starts:
        p = _trace_from(mask, sx, ref_w)
        if p is None:
            continue
        score = (len(p.points) + (TRACE_CONTINUE_BONUS if p.continues else 0)
                 - TRACE_START_PENALTY * abs(p.points[0][0] - ref_x))
        if best is None or score > best_score:
            best, best_score = p, score
    return best if best is not None else _trace_from(mask, ref_x, ref_w)


def _trace_from(mask, ref_x, ref_w=20.0):
    """Follow the tape the robot is on, row by row up the image, through CONNECTED tape only.
    At a junction the continuation closest to straight on is preferred, so side branches never pull the
    robot. Returns a Path (or None if no tape near the bottom of the view):
      points/widths : traced centre line (x, y) and tape width, bottom -> top
      continues     : the line reaches TRACE_TOP_Y
      end_y         : last row of the line
      corner        : if the line ends: -1 tape leaves the end to the left, +1 right, 2 both (T), 0 none
      beyond        : if the line ends straight with nothing beside it: (x, y) of tape further on the same
                      line (other side of a gap), else None"""
    height, width = mask.shape
    black = mask > 0
    y_top = int(TRACE_TOP_Y * height)
    start = None
    max_w = min(max(1.8 * ref_w, ref_w + 10.0), TRACE_START_MAX_WIDTH * width)
    for y in range(int(TRACE_START_Y * height), int(TRACE_START_MIN_Y * height), -TRACE_STEP):
        runs = black_runs(black[y])
        covering = [r for r in runs if r[0] - 3 <= ref_x <= r[1] + 3]
        if covering and covering[0][1] - covering[0][0] + 1 > max_w:
            continue          # a crossbar lies across the start row right where the line was: look higher
        runs = [r for r in runs if 2 <= r[1] - r[0] + 1 <= max_w]
        if runs:
            start = (y, min(runs, key=lambda r: abs((r[0] + r[1]) / 2.0 - ref_x)))
            break
    if start is None:
        # e.g. a tight curve crossing the bottom rows almost horizontally: accept a wider run near ref_x
        for y in range(int(TRACE_START_Y * height), int(TRACE_START_MIN_Y * height), -TRACE_STEP):
            runs = [r for r in black_runs(black[y]) if 2 <= r[1] - r[0] + 1 <= 0.6 * width]
            if runs:
                r = min(runs, key=lambda r: abs((r[0] + r[1]) / 2.0 - ref_x))
                c = float(np.clip(ref_x, r[0] + ref_w / 2.0, r[1] - ref_w / 2.0)) if r[1] - r[0] > ref_w else (r[0] + r[1]) / 2.0
                start = (y, (int(c - ref_w / 2.0), int(c + ref_w / 2.0)))
                break
    if start is None:
        return None
    y, run = start
    w = max(float(run[1] - run[0] + 1), 0.7 * ref_w)
    points, widths = [((run[0] + run[1]) / 2.0, y)], [w]
    prev, prev_wide, slope, misses = run, False, 0.0, 0
    end_y, continues = y, False
    yy = y - TRACE_STEP
    while True:
        if yy < y_top:
            continues = True
            break
        px, py = points[-1]
        pred = px + slope * (py - yy)
        link = TRACE_LINK * (misses + 1)
        cands = [r for r in black_runs(black[yy]) if r[1] >= prev[0] - link and r[0] <= prev[1] + link]
        narrow_lim = TRACE_WIDE * w + 3

        def dist(r):
            return 0.0 if r[0] <= pred <= r[1] else min(abs(pred - r[0]), abs(pred - r[1]))
        narrow = [r for r in cands if r[1] - r[0] + 1 <= narrow_lim]
        if prev_wide:   # leaving a crossbar: only tape close to straight-on continues the line
            narrow = [r for r in narrow if abs((r[0] + r[1]) / 2.0 - pred) <= 0.8 * w + 6]
            wide = [r for r in cands if r[1] - r[0] + 1 > narrow_lim]
        else:
            wide = [r for r in cands if r[1] - r[0] + 1 > narrow_lim]
        if narrow:
            r = min(narrow, key=dist)
            c, rw = (r[0] + r[1]) / 2.0, r[1] - r[0] + 1
            if rw > TRACE_MERGED * w:
                # a branch flares into the line: keep the edge that is where the line's edge should be
                left_err = abs(r[0] - (pred - w / 2.0))
                right_err = abs(r[1] - (pred + w / 2.0))
                c = r[0] + w / 2.0 if left_err <= right_err else r[1] - w / 2.0
                rw = w
            points.append((c, yy))
            widths.append(rw)
            w = 0.8 * w + 0.2 * rw
            prev, prev_wide, misses, end_y = r, False, 0, yy
            k = max(0, len(points) - 6)
            if len(points) - k >= 3 and points[k][1] != yy:
                slope = (c - points[k][0]) / float(points[k][1] - yy)
        elif wide:
            prev = min(wide, key=dist)
            prev_wide, misses, end_y = True, 0, yy
        else:
            misses += 1
            if misses > TRACE_MAX_MISSES:
                break
        yy -= TRACE_STEP

    corner, lm, rm, beyond, corner_angle, jog = 0, 0, 0, None, None, None
    lreach = rreach = 0.0
    if not continues and len(points) >= TRACE_CORNER_MIN_POINTS:
        # tape CONNECTED to the line, beside it (not the line itself): which side does the end turn to?
        n, labels = cv2.connectedComponents(mask, connectivity=8)
        sx, sy = int(points[0][0]), int(points[0][1])
        comp = labels == labels[sy, sx] if labels[sy, sx] else None
        if comp is not None:
            ys = np.arange(height)
            pys = np.array([p[1] for p in points], float)[::-1]
            pxs = np.array([p[0] for p in points], float)[::-1]
            pws = np.array(widths, float)[::-1]
            cx = np.interp(ys, pys, pxs)
            half = np.interp(ys, pys, pws) / 2.0 + 4.0
            cols = np.arange(width)[None, :]
            region = comp.copy()
            region[:max(0, end_y - 40)] = False            # only around and below the end
            region[int(TRACE_START_Y * height) + 1:] = False
            left_px = region & (cols < (cx - half)[:, None])
            right_px = region & (cols > (cx + half)[:, None])
            lm, rm = int(left_px.sum()), int(right_px.sum())
            # how far the tape reaches sideways from the line (a real leg goes well beyond the line)
            reach = np.abs(cols - cx[:, None]) - half[:, None]
            lreach = float(reach[left_px].max()) if lm else 0.0
            rreach = float(reach[right_px].max()) if rm else 0.0
            min_reach = CORNER_MIN_REACH * w
            if max(lm, rm) >= CORNER_MIN_MASS:
                if lm >= CORNER_SIDE_RATIO * max(rm, 1) and lreach >= min_reach:
                    corner = -1
                elif rm >= CORNER_SIDE_RATIO * max(lm, 1) and rreach >= min_reach:
                    corner = 1
                elif lreach >= min_reach and rreach >= min_reach:
                    corner = 2
            if corner in (-1, 1):
                # direction of the leg on the floor, seen from the vertex: the angle to turn at the vertex
                side = region & ((cols < (cx - half)[:, None]) if corner < 0 else (cols > (cx + half)[:, None]))
                vx, vy = points[-1]
                X0, Y0 = GROUND_FX[int(vy), int(vx)], GROUND_FY[int(vy), int(vx)]
                dX, dY = GROUND_FX[side] - X0, GROUND_FY[side] - Y0
                rr = np.hypot(dX, dY)
                sel = (rr > 15) & (rr < 130)
                if sel.sum() >= 10:
                    corner_angle = float(np.degrees(np.arctan2(dY[sel].mean(), dX[sel].mean())))
                    jog = analyse_jog(comp, cx, half, corner, X0, Y0, corner_angle, cols)
        if corner in (0, -1, 1) and end_y > y_top + 10:
            # the other side of a gap: tape further along the same straight line
            ex, ey = points[-1]
            hits = []
            for yy in range(end_y - 8, y_top, -TRACE_STEP):
                guess = ex + slope * (ey - yy)
                runs = [r for r in black_runs(black[yy]) if r[1] - r[0] + 1 <= narrow_lim]
                near = [((r[0] + r[1]) / 2.0) for r in runs if abs((r[0] + r[1]) / 2.0 - guess) <= 14 + 0.15 * (ey - yy)]
                if near:
                    hits.append((min(near, key=lambda c: abs(c - guess)), yy))
            if len(hits) >= 3:
                beyond = (float(np.mean([h[0] for h in hits])), float(np.mean([h[1] for h in hits])))
                if corner in (-1, 1) and max(lreach, rreach) < 4.0 * w:
                    corner, corner_angle = 0, None     # tape straight on beyond the end: a gap, not a corner
    return Path(points, widths, end_y, continues, corner, lm, rm, slope, beyond, corner_angle, jog)


def analyse_jog(comp, cx, half, corner, X0, Y0, angle_deg, cols):
    """Square wave / zig-zag: does the leg leaving the vertex turn again soon? From the floor position of
    every pixel of the connected tape beside the line. Returns (leg length mm, second turn deg, + = left) or None."""
    side = comp & ((cols < (cx - half)[:, None]) if corner < 0 else (cols > (cx + half)[:, None]))
    dX, dY = GROUND_FX[side] - X0, GROUND_FY[side] - Y0
    ok = np.hypot(dX, dY) < 400
    dX, dY = dX[ok], dY[ok]
    if dX.size < 20:
        return None
    a = np.radians(angle_deg)
    ux, uy = np.cos(a), np.sin(a)
    along = dX * ux + dY * uy
    across = -dX * uy + dY * ux                  # + = left of the leg direction
    on_leg = np.abs(across) < JOG_LEG_HALF_MM
    if on_leg.sum() < 10:
        return None
    leg = float(np.percentile(along[on_leg], 97))
    beyond = (along > leg - 25) & (np.abs(across) >= JOG_LEG_HALF_MM)
    if leg > JOG_MAX_LEG_MM or beyond.sum() < 15:
        return None
    turn = float(np.degrees(np.arctan2(across[beyond].mean(), along[beyond].mean() - (leg - 10))))
    if abs(turn) < 30:
        return None
    return leg, turn


def wheels(v_mm_s, omega):
    """(left, right) speed units for forward speed (mm/s) and turn rate (rad/s, + = left)."""
    vl = v_mm_s - omega * TRACK_MM / 2.0
    vr = v_mm_s + omega * TRACK_MM / 2.0
    return (clamp(vl / SPEED_MM_PER_UNIT, -MAX_WHEEL, MAX_WHEEL),
            clamp(vr / SPEED_MM_PER_UNIT, -MAX_WHEEL, MAX_WHEEL))


def straight_until(p):
    """v20: image row up to which the traced line stays within PURSUIT_CORRIDOR px of a straight chord from
    its start. In a loop, aiming beyond it would cut the rounded corner."""
    pts = p.points
    x0, y0 = pts[0]
    last = y0
    for k in range(3, len(pts), 2):
        xk, yk = pts[k]
        dx, dy = xk - x0, yk - y0
        norm = (dx * dx + dy * dy) ** 0.5 or 1.0
        dev = max(abs((px - x0) * dy - (py - y0) * dx) / norm for px, py in pts[1:k])
        if dev > PURSUIT_CORRIDOR:
            break
        last = yk
    return last


def pursuit(p, speed, target_y, height=224, width=224, corridor=False):
    """Pure pursuit on the traced line, blending a near point (keeps the robot on the line in tight curves)
    and the far target at image row target_y. Returns (left, right, v mm/s, left mm)."""
    def kappa(y):
        fwd, left = row_to_ground(path_x(p, y), y, width, height)
        return 2.0 * left / (fwd * fwd + left * left), left
    if corridor:
        target_y = max(target_y, straight_until(p))
    k_far, left = kappa(target_y)
    near_y = min(max(NEAR_AIM_Y * height, p.end_y), p.points[0][1])
    k_near, _ = kappa(near_y)
    curvature = PP_GAIN * ((1.0 - NEAR_WEIGHT) * k_far + NEAR_WEIGHT * k_near)
    ex = p.points[-1][0]
    if not p.continues and (ex < 10 or ex > width - 10):
        # the line runs out of the side of the view: turn towards where it leaves
        k_end, _ = kappa(p.end_y)
        if abs(k_end) > abs(curvature):
            curvature = k_end
    v = speed * SPEED_MM_PER_UNIT / (1.0 + CURVATURE_SLOWDOWN * abs(curvature))
    v = max(v, FOLLOW_MIN_SPEED * SPEED_MM_PER_UNIT)
    # v21: sharp turn -> the inner wheel runs backwards, so the robot turns about a point near its axle
    # instead of swinging wide on a stopped inner wheel (a small inner command falls in the motor deadband).
    fwd_t, left_t = row_to_ground(path_x(p, target_y), target_y, width, height)
    alpha = np.degrees(np.arctan2(left_t, max(fwd_t, 1.0)))
    if not p.continues and (ex < 10 or ex > width - 10):
        fwd_e, left_e = row_to_ground(path_x(p, p.end_y), p.end_y, width, height)
        a_end = np.degrees(np.arctan2(left_e, max(fwd_e, 1.0)))
        if abs(a_end) > abs(alpha):
            alpha = a_end
    if abs(alpha) >= SHARP_TURN_DEG:
        outer = SHARP_OUTER_SPEED
        inner = -SHARP_INNER_RATIO * outer
        l, r = (inner, outer) if alpha > 0 else (outer, inner)
        return l, r, (l + r) / 2.0 * SPEED_MM_PER_UNIT, left
    l, r = wheels(v, v * curvature)
    return l, r, v, left


def straight_run(p, max_slope=None, max_resid=None):
    """Is the traced line a straight run into its end, roughly along the robot's heading?
    Only then 'drive to the vertex and turn in place' is right; otherwise keep steering along the line."""
    max_slope = CORNER_STRAIGHT_SLOPE if max_slope is None else max_slope
    max_resid = CORNER_STRAIGHT_RESID if max_resid is None else max_resid
    pts = np.array(p.points, float)
    if len(pts) < 6:
        return False
    xs, ys = pts[:, 0], pts[:, 1]
    b, a = np.polyfit(ys, xs, 1)                      # x = a + b*y
    resid = np.abs(xs - (a + b * ys)).max()
    w = float(np.median(p.widths))
    return abs(b) <= max_slope and resid <= max(4.0, max_resid * w)


def rotation_time(degrees, speed):
    return abs(degrees) / 360.0 * ROTATION_TIME_360 * (0.15 / speed)


class NNSteer:
    """v22: runs the steering network and turns its prediction into wheel commands."""
    def __init__(self):
        import os
        import torch
        from collections import deque
        from notebooks.jetbot_v25_robot.steer_net import SteerNet, SteerSeqNet, LABEL_SCALE, LOOKAHEADS, IMG, COMMANDS, HISTORY_S
        torch.set_num_threads(1)
        here = os.path.dirname(os.path.abspath(__file__))
        path = next(p for p in (os.path.join(here, NN_WEIGHTS), os.path.join(os.path.dirname(here), NN_WEIGHTS))
                    if os.path.exists(p))
        self.torch = torch
        self.memory_net = NN_MEMORY
        self.history_s = HISTORY_S
        self.buffer = deque(maxlen=200)          # (time, 112x112 frame, odometry x, y, th)
        self.net = SteerSeqNet() if NN_MEMORY else SteerNet()
        # weights as plain numpy arrays: loads on any PyTorch version (the JetBot image has an old one)
        w = np.load(path)
        self.net.load_state_dict({k: torch.from_numpy(np.array(w[k])) for k in w.files})
        self.net.eval()
        self.device = "cpu"
        if torch.cuda.is_available():        # on the Jetson Nano
            self.device = "cuda"
            self.net = self.net.to("cuda").half()
        self.scale, self.lookaheads, self.img, self.commands = LABEL_SCALE, LOOKAHEADS, IMG, COMMANDS
        self.points = None

    def predict(self, frame, command="NONE", now=0.0, pose=(0.0, 0.0, 0.0)):
        torch = self.torch
        c = torch.tensor([self.commands.index(command)], device=self.device)
        small = cv2.resize(frame, (self.img, self.img), interpolation=cv2.INTER_AREA)
        if self.memory_net:
            self.buffer.append((now, small, pose[0], pose[1], pose[2]))
            stack, rel = [small], []
            px, py, pth = pose
            cth, sth = np.cos(pth), np.sin(pth)
            for h in self.history_s:
                # the stored frame closest to h seconds ago (the oldest one at the start of a run)
                old = min(self.buffer, key=lambda e: abs((now - e[0]) - h))
                stack.append(old[1])
                dx, dy = old[2] - px, old[3] - py
                rel += [(cth * dx + sth * dy) / 100.0, (-sth * dx + cth * dy) / 100.0,
                        float((old[4] - pth + np.pi) % (2 * np.pi) - np.pi)]
            x = torch.from_numpy(np.concatenate(stack, axis=2)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            pz = torch.tensor([rel], dtype=torch.float32)
        else:
            x = torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        with torch.no_grad():
            if self.device == "cuda":
                x = x.to("cuda").half()
            if self.memory_net:
                pz = pz.to(self.device)
                if self.device == "cuda":
                    pz = pz.half()
                y = self.net(x, pz, c).float().cpu().numpy()[0] * self.scale
            else:
                y = self.net(x, c).float().cpu().numpy()[0] * self.scale
        self.points = y.reshape(-1, 2)          # (forward, left) mm from the axle, per lookahead
        return self.points

    def command(self, frame, turn="NONE", now=0.0, pose=(0.0, 0.0, 0.0)):
        pts = self.predict(frame, turn, now, pose)
        f, l = np.array([np.interp(NN_AIM_MM, self.lookaheads, pts[:, i]) for i in (0, 1)])
        alpha = float(np.degrees(np.arctan2(l, f)))          # + = the route goes to the left
        # normal curve following: pure pursuit, curvature scaled by NN_TURN_GAIN (real robot turns less)
        k = NN_TURN_GAIN * 2.0 * l / max(f * f + l * l, 1.0)
        v = NN_SPEED * SPEED_MM_PER_UNIT / (1.0 + CURVATURE_SLOWDOWN * abs(k))
        v = max(v, FOLLOW_MIN_SPEED * SPEED_MM_PER_UNIT)
        l_cmd, r_cmd = wheels(v, v * k)
        # sharp turn: blend toward "outer wheel forward, inner wheel backward" from SHARP_START_DEG
        # (blend 0) to SHARP_FULL_DEG (blend 1). Halfway the inner wheel is stopped.
        blend = float(np.clip((abs(alpha) - SHARP_START_DEG) / max(SHARP_FULL_DEG - SHARP_START_DEG, 1e-3), 0, 1))
        label = "NN_FOLLOW"
        if blend > 0:
            outer = SHARP_OUTER_SPEED
            inner = -SHARP_INNER_RATIO * outer
            sl, sr = (inner, outer) if alpha > 0 else (outer, inner)
            l_cmd = (1 - blend) * l_cmd + blend * sl
            r_cmd = (1 - blend) * r_cmd + blend * sr
            label = "NN_SHARP_LEFT" if alpha > 0 else "NN_SHARP_RIGHT"
        self.last_alpha = alpha
        return l_cmd, r_cmd, "%s a=%+.0f" % (label, alpha)


class PathFollower:
    """Line following on the traced path: pure pursuit, corner manoeuvre (drive to the vertex, turn in place),
    gap crossing, and a search if the line is lost without warning.  Modes: FOLLOW, APPROACH, PIVOT, GAP, SEARCH."""
    def __init__(self):
        self.mode = "FOLLOW"
        self.mode_started = 0.0
        self.ref_x = IMAGE_CENTER_X
        self.ref_w = 20.0
        self.path = None
        self.observed = None
        self.loop_interior = None      # v20: in a loop, side of the square's inside (-1 left, +1 right)
        self.memory = None             # v20: FloorMemory, set by the coordinator
        self.stopped = False
        self.reason = ""
        self.corner_frames = 0
        self.corner_dir = 0
        self.corner_angle = None
        self.corner_seen = 0
        self.corner_seen_dir = 0
        self.jog = None
        self.jog_pending = None
        self.last_corner_angle = None
        self.last_corner = (0, -10.0)     # (direction, time) of the latest corner seen at a line end
        self.last_straight_end = -10.0    # time the line was last seen ending straight ahead (gap coming)
        self.last_beyond = None
        self.last_error = 0.0
        self.cooldown_until = 0.0
        self.last_t = None
        self.remaining = 0.0
        self.last_v = 0.0

    def stop(self, reason):
        self.stopped = True
        self.reason = reason
        return 0.0, 0.0, "STOP: " + reason

    def enter(self, mode, now):
        self.mode, self.mode_started = mode, now

    def usable(self, p):
        return p is not None and len(p.points) >= 4

    def observe(self, obs):
        # fill small holes (glare sparkles on the tape), then remove 1-2 px features (tile seams) so they cannot
        # connect pieces of tape
        clean = cv2.morphologyEx(obs.mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        self.clean = clean
        self.path = trace_path(clean, self.ref_x, self.ref_w)
        self.observed = obs

    def step(self, obs, now):
        if self.stopped:
            return self.stop(self.reason)
        dt = 0.0 if self.last_t is None else min(0.2, now - self.last_t)
        self.last_t = now
        height, width = obs.mask.shape
        if self.observed is not obs:
            self.observe(obs)
        p = self.path
        if self.usable(p) and self.mode != "PIVOT":
            self.ref_x = p.points[0][0]
            self.ref_w = 0.7 * self.ref_w + 0.3 * p.widths[0]
        if self.mode == "APPROACH":
            return self.approach(p, now, dt, height, width)
        if self.mode == "PIVOT":
            return self.pivot(p, now, height, width)
        if self.mode == "GAP":
            return self.gap(p, now, dt, height, width)
        if self.mode == "MEMORY":
            if self.usable(p):
                self.enter("FOLLOW", now)
                return self.follow(p, now, height, width)
            command = self.from_memory(now)
            if command is not None:
                return command
            self.enter("FOLLOW", now)
            return self.line_lost_fallback(now)
        if self.mode == "LEG":
            self.leg_left -= self.last_v * dt
            self.last_v = CORNER_SPEED * SPEED_MM_PER_UNIT
            if self.leg_left <= self.last_v * 0.06:
                d = 1 if self.leg_turn < 0 else -1          # + angle = left turn = pivot_dir -1
                self.start_pivot(d, now, target=abs(self.leg_turn))
                return self.pivot(p, now, height, width)
            return CORNER_SPEED, CORNER_SPEED, "JOG_LEG"
        if self.mode == "SEARCH":
            return self.search(p, now, width)
        return self.follow(p, now, height, width)

    # ------------------------------------------------------------ following
    def follow(self, p, now, height, width):
        if not self.usable(p):
            return self.line_lost(now)
        if p.continues or p.corner not in (-1, 1):
            self.corner_seen = 0
        if not p.continues:
            if p.corner in (-1, 1):
                self.corner_seen = self.corner_seen + 1 if p.corner == self.corner_seen_dir else 1
                self.corner_seen_dir = p.corner
                if self.corner_seen >= 2:                 # remembered only once seen twice in a row
                    self.last_corner = (p.corner, now)
                    self.last_corner_angle = p.corner_angle
            elif p.corner == 0:
                self.last_straight_end = now
                if p.beyond is not None:
                    self.last_beyond = (p.beyond, now)
        # corner ahead? (a sharp end of the line with tape leaving to one side)
        in_loop = self.loop_interior is not None
        if (now >= self.cooldown_until and not p.continues and p.corner in (-1, 1)
                and (p.corner == self.loop_interior if in_loop else True)
                and (straight_run(p, 1.0, 0.8) if in_loop else straight_run(p))):
            vx = path_x(p, p.end_y)
            dist, _ = row_to_ground(vx, p.end_y, width, height)
            if dist <= CORNER_ARM_MM:
                self.corner_frames = self.corner_frames + 1 if p.corner == self.corner_dir else 1
                self.corner_dir = p.corner
                if p.corner_angle is not None:
                    self.corner_angle = p.corner_angle
                    self.jog = p.jog
                if self.corner_frames >= CORNER_CONFIRM:
                    self.remaining = dist - CORNER_PIVOT_LEAD_MM
                    self.approach_dist0, self.approach_travel = dist, 0.0
                    self.continue_frames = 0
                    self.enter("APPROACH", now)
                    return self.approach(p, now, 0.0, height, width)
            else:
                self.corner_frames = 0
        else:
            self.corner_frames = 0
        target_y = max(LOOKAHEAD_Y * height, p.end_y)
        return self.drive_to(p, FOLLOW_SPEED, height, width, target_y, "FOLLOW")

    def drive_to(self, p, speed, height, width, target_y, label):
        if self.loop_interior is not None:          # v20: in a loop: slower, never aim past a bend
            speed = min(speed, LOOP_SPEED)
            label = "LOOP_" + label
        l, r, v, left = pursuit(p, speed, target_y, height, width, corridor=self.loop_interior is not None)
        self.last_v = v
        self.last_error = left
        return l, r, label

    # ------------------------------------------------------------ corner: drive to the vertex, then turn in place
    def approach(self, p, now, dt, height, width):
        self.remaining -= self.last_v * dt
        self.approach_travel += self.last_v * dt
        blind = self.remaining <= CORNER_BLIND_MM - CORNER_PIVOT_LEAD_MM
        if not blind and self.usable(p) and p.continues:
            self.continue_frames += 1
            if self.continue_frames >= 2:       # the line goes on after all (it was a curve): just follow
                self.enter("FOLLOW", now)
                return self.follow(p, now, height, width)
        else:
            self.continue_frames = 0
        if not blind and self.usable(p) and not p.continues and p.corner == self.corner_dir:
            vx = path_x(p, p.end_y)
            dist, _ = row_to_ground(vx, p.end_y, width, height)
            if dist > self.approach_dist0 - self.approach_travel + CORNER_RECEDE_MM:
                # the end moved away: we steered round a rounded corner and are looking at the next one
                self.enter("FOLLOW", now)
                self.corner_frames = 0
                return self.follow(p, now, height, width)
            if dist > CORNER_BLIND_MM:          # close to the image bottom the estimate is poor: dead-reckon
                self.remaining = dist - CORNER_PIVOT_LEAD_MM
                if p.corner_angle is not None:
                    self.corner_angle = p.corner_angle
                    self.jog = p.jog
        if self.remaining <= self.last_v * 0.06:      # ~ one frame of latency
            target = abs(self.corner_angle) if self.corner_angle is not None else None
            self.jog_pending = self.jog if target is not None else None
            self.start_pivot(self.corner_dir, now, target=target)
            return self.pivot(p, now, height, width)
        if now - self.mode_started > 4.0:
            return self.stop("corner approach timed out")
        if not blind and self.usable(p) and p.points[0][1] >= CORNER_AIM_Y * height:
            target_y = max(p.end_y, CORNER_AIM_Y * height)
            return self.drive_to(p, CORNER_SPEED, height, width, target_y, "CORNER_APPROACH")
        self.last_v = CORNER_SPEED * SPEED_MM_PER_UNIT
        return CORNER_SPEED, CORNER_SPEED, "CORNER_APPROACH_BLIND"

    def start_pivot(self, direction, now, max_deg=PIVOT_MAX_DEG, target=None):
        if self.memory is not None:
            self.memory.clear()             # v20: the old line would look like a side branch after the turn
        self.ref_x = IMAGE_CENTER_X         # after the turn, look for the line straight ahead
        self.pivot_dir = direction
        self.pivot_max = max_deg
        self.pivot_target = target          # measured corner angle (deg), None = unknown
        self.seen_ahead = False
        self.done_frames = 0
        self.last_v = 0.0
        self.enter("PIVOT", now)

    def pivot(self, p, now, height, width):
        elapsed = now - self.mode_started
        turned = elapsed / rotation_time(360, PIVOT_SPEED) * 360.0     # rough, for limits only
        if self.jog_pending is not None and self.pivot_target is not None:
            # jog: the next corner is too close to see after this turn - turn the measured angle open-loop,
            # drive the measured leg, then turn the second measured angle
            if turned >= self.pivot_target - 3:
                leg, turn2 = self.jog_pending
                self.jog_pending = None
                self.leg_left = leg - JOG_LEAD_MM
                self.leg_turn = turn2
                self.enter("LEG", now)
                self.last_v = 0.0
                return CORNER_SPEED, CORNER_SPEED, "JOG_LEG"
            label = "JOG_PIVOT_RIGHT" if self.pivot_dir > 0 else "JOG_PIVOT_LEFT"
            sp = PIVOT_SPEED if turned < self.pivot_target - 20 else PIVOT_SLOW_SPEED
            return (sp, -sp, label) if self.pivot_dir > 0 else (-sp, sp, label)
        x0 = None
        if self.usable(p):
            x0 = (p.points[0][0] - width / 2.0) / (width / 2.0)
            ahead = x0 * self.pivot_dir
            if ahead > PIVOT_AHEAD:
                self.seen_ahead = True
            done = turned >= PIVOT_MIN_DEG and (abs(x0) <= PIVOT_DONE_TOL or (self.seen_ahead and ahead <= 0.05))
            if self.pivot_target is not None:
                # known angle: only accept a line near the expected heading (not the line we came from)
                done = done and turned >= self.pivot_target - PIVOT_ANGLE_TOL
            self.done_frames = self.done_frames + 1 if done else 0
            if self.done_frames >= 1:
                self.enter("FOLLOW", now)
                self.cooldown_until = now + CORNER_COOLDOWN
                self.corner_frames = 0
                return self.follow(p, now, height, width)
        if self.pivot_target is not None and turned >= self.pivot_target + PIVOT_ANGLE_TOL:
            self.enter("FOLLOW", now)       # turned the measured angle: carry on and let following correct
            self.cooldown_until = now + CORNER_COOLDOWN
            self.corner_frames = 0
            if self.usable(p):
                return self.follow(p, now, height, width)
            return FOLLOW_MIN_SPEED, FOLLOW_MIN_SPEED, "PIVOT_DONE_BLIND"
        if turned >= self.pivot_max:
            self.search_dir = -self.pivot_dir
            self.enter("SEARCH", now)
            self.search_base = turned
            return self.search(p, now, width)
        slow = x0 is not None and abs(x0) < 0.6 and turned >= PIVOT_MIN_DEG
        if self.pivot_target is not None:
            slow = turned >= self.pivot_target - 25
        sp = PIVOT_SLOW_SPEED if slow else PIVOT_SPEED
        label = "PIVOT_RIGHT" if self.pivot_dir > 0 else "PIVOT_LEFT"
        return (sp, -sp, label) if self.pivot_dir > 0 else (-sp, sp, label)

    # ------------------------------------------------------------ line lost
    def line_lost(self, now):
        command = self.from_memory(now)
        if command is not None:
            return command
        return self.line_lost_fallback(now)

    def line_lost_fallback(self, now):
        if self.loop_interior is not None:
            # v20: in a loop the line can only bend towards the inside of the square
            self.start_pivot(self.loop_interior, now, target=90.0)
            return self.pivot(None, now, 224, 224)
        d, t = self.last_corner
        if now - t <= 1.2 and d in (-1, 1):
            # overshot a corner: turn towards it, by about its measured angle (never back onto our own line)
            target = abs(self.last_corner_angle) if self.last_corner_angle is not None else 90.0
            self.jog_pending = None
            self.start_pivot(d, now, target=target)
            return self.pivot(None, now, 224, 224)
        if now - self.last_straight_end <= GAP_RECENT:
            self.enter("GAP", now)
            self.gap_travel = 0.0
            return FOLLOW_SPEED, FOLLOW_SPEED, "GAP"
        self.search_dir = 1 if self.last_error < 0 else -1
        self.search_base = 0.0
        self.enter("SEARCH", now)
        return self.search(None, now, 224)

    def from_memory(self, now):
        """v20: the camera lost the line - use the tape remembered on the floor around the robot."""
        if self.memory is None:
            return None
        pts = self.memory.local(now)
        if len(pts) < MEMORY_MIN_POINTS:
            return None
        X, Y = pts[:, 0], pts[:, 1]
        ahead = (X >= MEMORY_AHEAD_MIN_MM) & (X <= MEMORY_AHEAD_MAX_MM) & (np.abs(Y) < 0.8 * X + 40)
        if ahead.sum() >= MEMORY_MIN_POINTS:
            i = int(np.argmax(np.where(ahead, X, -1e9)))
            fx, ly = X[i], Y[i]
            curvature = 2.0 * ly / (fx * fx + ly * ly)
            v = MEMORY_SPEED * SPEED_MM_PER_UNIT
            self.last_v = v
            self.enter("MEMORY", now)
            l, r = wheels(v, v * curvature)
            return l, r, "MEMORY_FOLLOW"
        side = (X > -40) & (X < 90) & (np.abs(Y) >= MEMORY_SIDE_MIN_MM)
        if side.sum() >= MEMORY_MIN_POINTS:
            ys = Y[side]
            left_n, right_n = int((ys > 0).sum()), int((ys < 0).sum())
            if max(left_n, right_n) >= 3 * max(min(left_n, right_n), 1):
                d = -1 if left_n > right_n else 1
                ang = abs(np.degrees(np.arctan2(np.abs(ys).mean(), max(X[side].mean(), 1.0))))
                self.start_pivot(d, now, target=float(np.clip(ang, 45.0, 150.0)))
                return self.pivot(None, now, 224, 224)
        return None

    def gap(self, p, now, dt, height, width):
        self.gap_travel += FOLLOW_SPEED * SPEED_MM_PER_UNIT * dt
        if self.gap_travel < GAP_CORNER_CHECK_MM and self.observed is not None:
            # a broad stroke across the bottom of the view, mostly to one side, early in a "gap" means
            # the line did not stop: it turned (a rounded corner that was not recognised). Turn that way.
            band = self.observed.mask[int(0.60 * height):int(0.90 * height)] > 0
            cols = np.flatnonzero(band.sum(axis=0) >= 3)
            if cols.size >= 0.45 * width:
                left_part = int((cols < width * 0.4).sum())
                right_part = int((cols > width * 0.6).sum())
                if max(left_part, right_part) >= 3 * max(min(left_part, right_part), 1):
                    d = -1 if left_part > right_part else 1
                    self.start_pivot(d, now, target=90.0)
                    return self.pivot(p, now, height, width)
        if self.usable(p):
            x0 = (p.points[0][0] - width / 2.0) / (width / 2.0)
            if abs(x0) <= GAP_REACQUIRE_X:
                self.enter("FOLLOW", now)
                return self.follow(p, now, height, width)
        if self.gap_travel > GAP_MAX_MM:
            self.search_dir = 1 if self.last_error < 0 else -1
            self.search_base = 0.0
            self.enter("SEARCH", now)
            return self.search(p, now, width)
        self.last_v = FOLLOW_SPEED * SPEED_MM_PER_UNIT
        return FOLLOW_SPEED, FOLLOW_SPEED, "GAP"

    def search(self, p, now, width):
        elapsed = now - self.mode_started
        turned = elapsed / rotation_time(360, PIVOT_SPEED) * 360.0
        if self.usable(p) and turned > 5:
            x0 = (p.points[0][0] - width / 2.0) / (width / 2.0)
            if abs(x0) <= 0.3:
                self.enter("FOLLOW", now)
                return self.follow(p, now, 224, 224)
        if turned >= SEARCH_TOTAL_DEG:
            return self.stop("line not found")
        first = SEARCH_FIRST_DEG
        direction = self.search_dir if turned < first else -self.search_dir
        sp = PIVOT_SPEED
        self.last_v = 0.0
        return (sp, -sp, "SEARCH") if direction > 0 else (-sp, sp, "SEARCH")

# -------------------- coordinator
class FloorMemory:
    """v20: traced tape points kept in floor coordinates, carried along by the robot's own (commanded) motion."""
    def __init__(self):
        self.x = self.y = self.th = 0.0
        self.pts = []          # (x, y, time) in the odometry frame

    def clear(self):
        self.pts = []

    def move(self, left, right, dt):
        vl, vr = left * SPEED_MM_PER_UNIT, right * SPEED_MM_PER_UNIT
        v, w = (vl + vr) / 2.0, (vr - vl) / TRACK_MM
        mid = self.th + w * dt / 2.0
        self.x += v * np.cos(mid) * dt
        self.y += v * np.sin(mid) * dt
        self.th += w * dt

    def add(self, path, now):
        c, s_ = np.cos(self.th), np.sin(self.th)
        for px, py in path.points[::3]:
            X, Y = GROUND_FX[int(py), int(px)], GROUND_FY[int(py), int(px)]
            self.pts.append((self.x + c * X - s_ * Y, self.y + s_ * X + c * Y, now))
        self.pts = [q for q in self.pts if now - q[2] <= MEMORY_SECONDS]

    def local(self, now):
        """Remembered points in the robot frame (forward mm, left mm)."""
        if not self.pts:
            return np.zeros((0, 2))
        a = np.array([(q[0], q[1]) for q in self.pts if now - q[2] <= MEMORY_SECONDS])
        if a.size == 0:
            return np.zeros((0, 2))
        dx, dy = a[:, 0] - self.x, a[:, 1] - self.y
        c, s_ = np.cos(self.th), np.sin(self.th)
        X, Y = c * dx + s_ * dy, -s_ * dx + c * dy
        keep = np.hypot(X, Y) <= MEMORY_RADIUS_MM
        return np.stack([X[keep], Y[keep]], 1)


def approach_angle(path, below_y=0.0, min_span=30.0):
    """v20: direction of the traced line near the robot, on the floor, relative to the robot's heading
    (deg, + = the line runs to the left). Only points below image row below_y. None if too short."""
    if path is None or len(path.points) < 8:
        return None
    pts = [p for p in path.points if p[1] >= max(APPROACH_ANGLE_TOP_Y * 224.0, below_y)]
    if len(pts) < 6:
        return None
    X = np.array([GROUND_FX[int(y), int(x)] for x, y in pts])
    Y = np.array([GROUND_FY[int(y), int(x)] for x, y in pts])
    if X.max() - X.min() < min_span:
        return None
    b = np.polyfit(X, Y, 1)[0]
    return float(np.degrees(np.arctan(b)))


def loop_shape(mask, junction_y, path):
    """v20: does the crossbar at junction_y (fraction of height) look like the side of a loop square?
    Returns True (both ends bend away / one bends and none runs straight), False, or None (cannot tell)."""
    if junction_y is None or path is None or len(path.points) < 4:
        return None
    height, width = mask.shape
    jy = int(np.clip(junction_y * height, 0, height - 1))
    jx = int(np.clip(path_x(path, jy), 0, width - 1))
    X0, Y0 = GROUND_FX[jy, jx], GROUND_FY[jy, jx]
    rows = slice(int(TRACE_TOP_Y * height), int(TRACE_START_Y * height))
    m = mask[rows] > 0
    dX = GROUND_FX[rows][m] - X0
    dY = GROUND_FY[rows][m] - Y0
    # straight ahead past the crossbar is the loop's empty interior; a line continuing there is a crossroads
    ahead = (dX > LOOP_AHEAD_MIN_MM) & (dX < LOOP_AHEAD_MAX_MM) & (np.abs(dY) < LOOP_AHEAD_HALF_MM)
    if int(ahead.sum()) >= LOOP_MIN_END_PIXELS:
        return False
    bent, straight = 0, 0
    for side in (1, -1):
        sel = (side * dY > LOOP_END_MIN_MM) & (side * dY < LOOP_END_MAX_MM) & (np.abs(dX) < 260)
        n = int(sel.sum())
        if n < LOOP_MIN_END_PIXELS:
            continue
        frac = float((dX[sel] > LOOP_BENT_MM).mean())
        if frac >= LOOP_BENT_FRACTION:
            bent += 1
        elif frac <= LOOP_STRAIGHT_FRACTION:
            straight += 1
    if bent == 0 and straight == 0:
        return None
    return bent >= 1 and straight == 0


class NavigationCoordinator:
    """Single decision point, highest priority first: finish > green maneuver > gap crossing > black line."""
    def __init__(self):
        self.green_turn = GreenMarkerTurnController()
        self.follower = PathFollower()
        self.stopped = False
        self.reason = ""
        self.active_controller = "BLACK_LINE"
        self.finish_red_seen_at = None
        self.finish_reached_at = None     # foil reached the near band; optional short roll before stopping
        self.last_command = (BASE_SPEED, BASE_SPEED)   # used to blend smoothly into a green turn
        self.memory = FloorMemory()        # v20
        self.last_now = None
        self.loop = None                   # v20: {"dir": "LEFT"/"RIGHT", "phase": ENTRY/ON/EXIT, "travel": mm}
        self.loop_votes = []
        self.seen_maneuver = 0
        self.green_state = "FOLLOW"
        self.grid = None              # v20: tile-grid orientation (deg mod 90) in the odometry frame
        self.grid_travel = 0.0

    def stop(self, reason):
        self.stopped = True
        self.reason = reason
        self.active_controller = "STOPPED"
        return 0.0, 0.0, "STOP: " + reason

    def step(self, obs, now):
        command = self.decide(obs, now)
        self.last_command = command[:2]
        return motor_command(command[0]), motor_command(command[1]), command[2]

    def finish_detected(self, obs, now):
        """Finish = red band, then silver foil within FINISH_SEQUENCE_TIMEOUT, and the foil has reached the
        near band (v15: before, seeing it anywhere in the lower half of the image stopped the robot)."""
        red_y, silver_y, silver_low_y = obs.finish
        if red_y is not None and self.line_runs_into_red(obs):
            # v20: only a red band that the robot's own line runs into (not a finish tile seen from the side)
            self.finish_red_seen_at = now
        if self.finish_red_seen_at is None:
            return False
        if now - self.finish_red_seen_at > FINISH_SEQUENCE_TIMEOUT:
            self.finish_red_seen_at = None
            return False
        return (silver_y is not None and (red_y is None or silver_y >= red_y - 0.05)
                and silver_low_y >= FINISH_STOP_Y)

    def line_runs_into_red(self, obs):
        p = self.follower.path
        if p is None or len(p.points) < 4 or p.continues:
            return False
        ex, ey = int(p.points[-1][0]), int(p.end_y)
        window = obs.red[max(0, ey - 16):ey + 1, max(0, ex - 14):ex + 15]
        return window.size > 0 and float((window > 0).mean()) >= FINISH_RED_AT_LINE_END

    def update_turn_command(self, obs, dt):
        """v22: latch the turn a green marker asks for. The marker disappears under the camera ~100 mm
        before the junction, so the network is told LEFT/RIGHT until the turn is done or the robot has
        driven NN_CMD_HOLD_MM past the last sighting."""
        if not hasattr(self, "turn_cmd"):
            self.turn_cmd, self.turn_cmd_travel, self.turn_cmd_th0 = "NONE", 0.0, 0.0
        l, r = self.last_command
        self.turn_cmd_travel += max(0.0, (l + r) / 2.0) * SPEED_MM_PER_UNIT * dt
        if obs.direction in ("LEFT", "RIGHT"):
            if obs.direction != self.turn_cmd:
                self.turn_cmd_th0 = self.memory.th
            self.turn_cmd, self.turn_cmd_travel = obs.direction, 0.0
        elif self.turn_cmd != "NONE":
            turned = abs((np.degrees(self.memory.th - self.turn_cmd_th0) + 180.0) % 360.0 - 180.0)
            if self.turn_cmd_travel > NN_CMD_HOLD_MM or turned > NN_CMD_DONE_DEG:
                self.turn_cmd = "NONE"
        return self.turn_cmd

    def update_grid(self, dt):
        """v20: estimate the tile grid's orientation (deg, modulo 90) in the odometry frame from straight
        stretches of line: heading + the line's measured angle on the floor."""
        if self.grid is not None:
            self.grid_travel += abs(self.last_command[0] + self.last_command[1]) / 2.0 * SPEED_MM_PER_UNIT * dt
            self.grid_travel += abs(self.last_command[0] - self.last_command[1]) * 0.5 * dt * SPEED_MM_PER_UNIT
            if self.grid_travel > GRID_MAX_TRAVEL_MM:
                self.grid = None
        p = self.follower.path
        l, r = self.last_command
        if (self.follower.mode != "FOLLOW" or self.green_turn.state != "FOLLOW" or self.loop is not None
                or p is None or len(p.points) < 12 or abs(l - r) > GRID_MAX_TURN_CMD or l + r <= 0
                or not straight_run(p, GREEN_STRAIGHT_SLOPE, GREEN_STRAIGHT_RESID)):
            return
        a = approach_angle(p, min_span=GRID_MIN_SPAN_MM)
        if a is None or abs(a) > APPROACH_MAX_ANGLE:
            return
        g = (np.degrees(self.memory.th) + a) % 90.0
        if self.grid is None or self.grid_travel > GRID_RESET_TRAVEL_MM:
            self.grid = g
            self.grid_travel = 0.0
            return
        d = (g - self.grid + 45.0) % 90.0 - 45.0
        if abs(d) > GRID_OUTLIER_DEG:
            return                  # a diagonal segment (zig-zag, saw-tooth) is not a grid line
        self.grid = (self.grid + GRID_GAIN * d) % 90.0
        self.grid_travel = 0.0

    def update_loop(self, obs, now, dt):
        """v20: recognise loop entries during the green advance; track entry -> on the loop -> exit."""
        g = self.green_turn
        mid = getattr(g, "maneuver_id", 0)
        if mid != self.seen_maneuver:                    # a new green manoeuvre started
            self.seen_maneuver = mid
            if self.loop is not None and self.loop["phase"] == "ON" and g.direction == self.loop["dir"]:
                self.loop["phase"] = "EXIT"
            else:
                self.loop = None
                self.loop_votes = [] if g.direction in ("LEFT", "RIGHT") else None
        if g.state == "GREEN_ADVANCE" and self.loop_votes is not None and self.loop is None:
            jy = g.last_junction_y if g.last_junction_y is not None else obs.junction_y
            # near the image bottom the chassis hides the crossbar's ends: only vote while it is well ahead
            vote = None
            if jy is not None and row_to_ground(112.0, jy * 224.0)[0] >= LOOP_VOTE_MIN_MM:
                vote = loop_shape(self.follower.clean, jy, self.follower.path)
            if vote is not None:
                self.loop_votes.append(vote)
        if g.state == "GREEN_TURN" and self.green_state == "GREEN_ADVANCE":
            # v20: end the turn on a tile-grid axis. The robot is often still yawed (loop corners, curves),
            # so "turn 90 deg" from wherever it points would leave it heading diagonally across the tile.
            g.turn_target = 90.0
            if GRID_TURNS and self.grid is not None and g.direction in ("LEFT", "RIGHT"):
                th = np.degrees(self.memory.th)
                want = th + (90.0 if g.direction == "LEFT" else -90.0)
                final = self.grid + 90.0 * round((want - self.grid) / 90.0)
                amount = (final - th) if g.direction == "LEFT" else (th - final)
                g.turn_target = float(np.clip(amount, 90.0 - TURN_LINE_MAX_CORR, 90.0 + TURN_LINE_MAX_CORR))
        if g.state == "GREEN_TURN" and self.green_state == "GREEN_ADVANCE" and self.loop is None \
                and self.loop_votes is not None:
            yes = sum(self.loop_votes)
            if LOOP_MODE and yes >= LOOP_VOTES and yes >= 2 * (len(self.loop_votes) - yes):
                self.loop = {"dir": g.direction, "phase": "ENTRY", "travel": 0.0}
            self.loop_votes = None
        self.green_state = g.state
        if self.loop is not None:
            # the exit is at least one corner away: no chaining during the entry turn; only exit markers
            g.chain_enabled = self.loop["phase"] != "ENTRY"
            # leaving a loop: the next junction can be right outside it, so listen from early in the turn
            g.chain_start = LOOP_EXIT_CHAIN_START if self.loop["phase"] == "EXIT" else GREEN_CHAIN_START
            g.allowed = None
            if self.loop["phase"] == "ON":
                # the exit is on the far side of the loop (about half its perimeter away), but its marker is
                # visible across the loop right after the entry turn: ignore markers until far enough round.
                g.allowed = {self.loop["dir"]} if self.loop["travel"] >= LOOP_MIN_EXIT_TRAVEL_MM else set()
            if self.loop["phase"] == "ON":
                self.loop["travel"] += abs(self.last_command[0] + self.last_command[1]) / 2.0 * SPEED_MM_PER_UNIT * dt
                if self.loop["travel"] > LOOP_MAX_TRAVEL_MM:
                    self.loop = None
                    self.follower.loop_interior = None
        else:
            g.chain_enabled = True
            g.chain_start = GREEN_CHAIN_START
            g.allowed = None

    def decide(self, obs, now):
        if self.stopped:
            return self.stop(self.reason)
        dt = 0.0 if self.last_now is None else min(0.2, now - self.last_now)
        self.last_now = now
        self.memory.move(self.last_command[0], self.last_command[1], dt)    # v20: carry the floor memory
        self.follower.memory = self.memory
        self.follower.observe(obs)               # v19: trace the line once per frame, shared below
        self.green_turn.path = self.follower.path
        if self.follower.usable(self.follower.path):
            self.memory.add(self.follower.path, now)
        self.update_grid(dt)
        self.update_loop(obs, now, dt)

        if self.finish_reached_at is None and self.finish_detected(obs, now):
            self.finish_reached_at = now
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
        # a corner (tape leaving to ONE side only) is never a marked junction: finish the corner first, then
        # read markers from the new heading. Gaps are never interrupted either.
        mode = self.follower.mode
        can_start_green = mode not in ("GAP", "APPROACH", "PIVOT", "LEG") and (mode != "SEARCH" or obs.junction_y is not None)
        p = self.follower.path
        if can_start_green and p is not None and len(p.points) >= 6 and not straight_run(
                p, GREEN_STRAIGHT_SLOPE, GREEN_STRAIGHT_RESID):
            # on a curve / rounded corner: the marker belongs to a junction round the bend. Act once lined up.
            can_start_green = False
        if NN_STEERING and NN_JUNCTIONS:
            # the network takes ordinary junctions; a double marker (U-turn) is rare in its training data,
            # so that one stays with the rule-based green controller
            self.green_turn.allowed = {"BOTH"}
        command = self.green_turn.step(obs, now, can_start=can_start_green, last_command=self.last_command)

        if command is not None:
            self.active_controller = "GREEN_TURN"
            if self.green_turn.stopped:
                return self.stop(self.green_turn.reason)
            if command[2] != "GREEN_DONE":
                return command
            # Turn finished: fresh line follower, and drive on in this same frame instead of sending (0, 0).
            path, clean = self.follower.path, self.follower.clean
            self.follower = PathFollower()
            self.follower.memory = self.memory
            self.follower.path, self.follower.clean, self.follower.observed = path, clean, obs
            self.memory.clear()
            if self.loop is not None and self.loop["phase"] == "ENTRY":
                self.loop["phase"] = "ON"            # v20: now driving round the loop
                self.follower.loop_interior = 1 if self.loop["dir"] == "LEFT" else -1
            elif self.loop is not None and self.loop["phase"] == "EXIT":
                self.loop = None

        if NN_STEERING:
            if getattr(self, "nn", None) is None:
                self.nn = NNSteer()
            self.follower.mode = "FOLLOW"     # the rule-based corner modes are not used
            turn = self.update_turn_command(obs, dt)
            visible = self.follower.usable(self.follower.path)
            l_cmd_, r_cmd_ = self.last_command
            self.nn_gap_travel = getattr(self, "nn_gap_travel", 0.0)
            self.nn_seen_frames = getattr(self, "nn_seen_frames", 0) + 1 if visible else 0
            in_gap = 0.0 < self.nn_gap_travel < NN_GAP_MAX_MM and self.nn_seen_frames < NN_GAP_REACQUIRE_FRAMES
            if visible and not in_gap:
                self.nn_gap_travel = 0.0
            elif (in_gap or (not visible and getattr(self, "nn_was_straight", False))) and turn == "NONE" \
                    and self.nn_gap_travel < NN_GAP_MAX_MM:
                # v25: gap in the tape while the line ran straight ahead: keep going straight, like v18
                self.nn_gap_travel += max(1e-3, (l_cmd_ + r_cmd_) / 2.0 * SPEED_MM_PER_UNIT * dt)
                self.active_controller = "NN_GAP"
                return NN_SPEED, NN_SPEED, "NN_GAP_STRAIGHT"
            command = self.nn.command(obs.frame, turn, now, (self.memory.x, self.memory.y, self.memory.th))
            aim = self.nn.points[2]
            if aim[0] < 0 and self.green_turn.state == "FOLLOW":
                # the route seems to go back: only a double green marker (rule-based U-turn) may turn us round
                command = (NN_SPEED, NN_SPEED, "NN_NO_UTURN")
            if visible:
                far = self.nn.points[-1]
                self.nn_was_straight = abs(np.degrees(np.arctan2(far[1], far[0]))) < NN_GAP_STRAIGHT_DEG
            self.active_controller = "NN" if turn == "NONE" else "NN_" + turn
            return command
        command = self.follower.step(obs, now)
        self.active_controller = "PATH_" + self.follower.mode
        if self.follower.stopped:
            return self.stop(command[2])
        return command

