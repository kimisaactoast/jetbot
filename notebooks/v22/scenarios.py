"""Hand-built courses that target known trouble spots. Add your own the same way.

A course = the route as a list of (row, col) cells, start first and finish last (row 0 = top row,
col 0 = left column, as in the photo of the course). Neighbouring cells must touch. Per-cell options:
  styles      straight, gap, gap_long, zigzag, square_wave, sawtooth, wiggle      (route goes straight on)
              curve, corner, acute, chamfer                                      (route turns, no marker)
              junction  (T or cross; green markers are added automatically where the route turns)
              loop      (rounded square with stubs, markers at entry and exit: two junctions very close)
              deadend   (route enters and comes back out: double markers, U-turn)
  extra_arms  decoy tape arms from a junction to other edges, e.g. {(4, 5): "ES"}
  loop_dirs   which way round a loop: "cw" or "ccw"
To visit a dead end, list the junction cell, the dead-end cell, then the junction cell again.
"""
from sim.course import CourseSpec

SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


@scenario
def tight_turns():
    """Acute and 90-degree corners, chamfers, zig-zags, saw-teeth, square waves back to back."""
    route = [(5, 0), (4, 0), (3, 0), (3, 1), (4, 1), (4, 2), (3, 2), (2, 2), (2, 3), (3, 3), (3, 4),
             (2, 4), (1, 4), (1, 5), (0, 5)]
    styles = {(4, 0): "zigzag", (3, 0): "acute", (3, 1): "corner", (4, 1): "acute", (4, 2): "corner",
              (3, 2): "sawtooth", (2, 2): "acute", (2, 3): "corner", (3, 3): "acute", (3, 4): "chamfer",
              (2, 4): "square_wave", (1, 4): "acute", (1, 5): "corner"}
    return CourseSpec(route, styles, name="tight_turns", seed=101)


@scenario
def back_to_back():
    """Five marker junctions in a row, one tile (300 mm) apart, alternating right/left."""
    route = [(5, 0), (4, 0), (3, 0), (3, 1), (2, 1), (2, 2), (1, 2), (0, 2), (0, 3), (0, 4)]
    styles = {(3, 0): "junction", (3, 1): "junction", (2, 1): "junction", (2, 2): "junction",
              (1, 2): "junction", (0, 2): "junction"}
    extra = {(3, 0): "N", (3, 1): "E", (2, 1): "N", (2, 2): "E", (1, 2): "EW", (0, 2): "W"}
    return CourseSpec(route, styles, extra, name="back_to_back", seed=102)


@scenario
def loop_chain():
    """Loop tiles side by side, like the four squares on the real course: markers ~150 mm apart."""
    route = [(5, 1), (4, 1), (3, 1), (3, 2), (3, 3), (3, 4), (2, 4), (1, 4), (1, 3), (1, 2), (0, 2)]
    styles = {(4, 1): "straight", (3, 1): "junction", (3, 2): "loop", (3, 3): "loop", (3, 4): "loop",
              (2, 4): "zigzag", (1, 4): "loop", (1, 3): "loop", (1, 2): "junction"}
    extra = {(3, 1): "W", (1, 2): "W"}
    loops = {(3, 2): "ccw", (3, 3): "cw", (3, 4): "ccw", (1, 4): "cw", (1, 3): "ccw"}
    return CourseSpec(route, styles, extra, loops, name="loop_chain", seed=103)


@scenario
def dead_end():
    """Go straight through a T, hit a dead end (two markers), turn round, then take the T."""
    route = [(5, 2), (4, 2), (3, 2), (2, 2), (3, 2), (3, 3), (3, 4), (3, 5)]
    styles = {(3, 2): "junction", (2, 2): "deadend"}
    return CourseSpec(route, styles, name="dead_end", seed=104)


@scenario
def gaps():
    """Dashed lines and one long gap, including a gap right after a curve."""
    route = [(5, 0), (4, 0), (3, 0), (2, 0), (1, 0), (1, 1), (1, 2), (1, 3), (2, 3), (3, 3), (3, 4)]
    styles = {(4, 0): "gap", (3, 0): "gap_long", (2, 0): "gap", (1, 0): "curve", (1, 1): "gap",
              (1, 2): "gap_long", (1, 3): "curve", (2, 3): "gap"}
    return CourseSpec(route, styles, name="gaps", seed=105)


@scenario
def lab_like():
    """Approximation of the lab course in the photo (same tile types, simplified so the route never
    crosses itself). Transcribe the real course the same way for a closer match."""
    route = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5),
             (4, 5), (4, 4), (4, 3), (4, 2), (3, 2), (2, 2), (1, 2), (1, 1), (1, 0), (2, 0), (3, 0),
             (4, 0), (5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5)]
    styles = {(0, 1): "straight", (0, 2): "square_wave", (0, 3): "corner", (1, 3): "curve", (1, 4): "curve",
              (0, 4): "curve", (0, 5): "curve", (1, 5): "gap", (2, 5): "gap", (3, 5): "gap",
              (4, 5): "junction", (4, 4): "loop", (4, 3): "loop", (4, 2): "junction", (3, 2): "straight",
              (2, 2): "straight", (1, 2): "junction", (1, 1): "sawtooth", (1, 0): "junction",
              (2, 0): "straight", (3, 0): "straight", (4, 0): "straight", (5, 0): "corner",
              (5, 1): "straight", (5, 2): "junction", (5, 3): "gap_long", (5, 4): "straight"}
    extra = {(4, 5): "ES", (4, 2): "WS", (1, 2): "N", (1, 0): "N", (5, 2): "S"}
    loops = {(4, 4): "cw", (4, 3): "ccw"}
    return CourseSpec(route, styles, extra, loops, name="lab_like", seed=106)


def get(name):
    if name not in SCENARIOS:
        raise SystemExit("unknown scenario %r; choose from %s" % (name, ", ".join(SCENARIOS)))
    return SCENARIOS[name]()


# ------------------------------------------------------------------ replica of the real lab course
def _dashes(spans, axis="NS"):
    """Pieces of a straight dashed line through the tile centre. spans: [(from, to)] in mm along the line,
    measured from the tile centre (north / east positive)."""
    out = []
    for a, b in spans:
        out.append([(0.0, a), (0.0, b)] if axis == "NS" else [(a, 0.0), (b, 0.0)])
    return out


def _custom(pieces, route, name="custom"):
    return dict(pieces=pieces, route=route, name=name)


@scenario
def lab_replica():
    """The course in the photo (IMG_0135), tile by tile. Route reconstructed from the green markers:
    top row -> U-bend -> dotted/dashed right column -> long gap -> cross (turn W) -> lower-right loop the long
    way round -> zig-zag -> upper-right loop -> link -> upper-left loop the long way round -> double step ->
    lower-left loop -> W along row 4 -> N up the dashed column -> dead end (two markers), U-turn -> back S ->
    E -> N up column 2 -> W through the saw-tooth -> S down column 0 -> E along the bottom row -> finish.
    Coordinates in the custom tiles are mm from the tile centre, x east, y north (measured on the photo)."""
    NS = [(0.0, -150.0), (0.0, 150.0)]
    EW = [(-150.0, 0.0), (150.0, 0.0)]
    styles = {
        # top row: notch, corner, U-bend
        (0, 2): _custom([[(-150, 0), (-77, 0), (-77, -52), (68, -52), (68, 0), (150, 0)]],
                        [(-150, 0), (-77, 0), (-77, -52), (68, -52), (68, 0), (150, 0)], name="notch"),
        (0, 3): "corner", (1, 3): "curve", (1, 4): "curve", (0, 4): "curve", (0, 5): "curve",
        # right column: dots, dashes, then a ~245 mm gap before the cross
        (1, 5): _custom(_dashes([(150, 107), (74, 66), (57, 49), (39, 31), (22, 14), (4, -4), (-26, -150)]), NS, name="dots"),
        (2, 5): _custom(_dashes([(150, 70), (32, -6), (-64, -150)]), NS, name="dashes"),
        (3, 5): _custom(_dashes([(150, 129), (-115, -150)]), NS, name="long_gap"),
        (4, 5): "junction",
        (4, 4): "loop", (2, 4): "loop", (2, 3): "loop", (4, 3): "loop",
        (3, 4): _custom([[(0, -150), (19, -80), (104, 3), (-39, 83), (0, 150)]],
                        [(0, -150), (19, -80), (104, 3), (-39, 83), (0, 150)], name="zigzag_real"),
        (3, 3): _custom([[(0, 150), (0, 75), (-50, 75), (-50, -25), (55, -25), (55, -95), (0, -95), (0, -150)]],
                        [(0, 150), (0, 75), (-50, 75), (-50, -25), (55, -25), (55, -95), (0, -95), (0, -150)], name="double_step"),
        (4, 2): "junction", (4, 1): "junction",
        (3, 1): _custom(_dashes([(150, 95), (60, 15), (-25, -70), (-105, -150)]), NS, name="dashes"),
        (2, 1): "deadend",
        (3, 2): "straight", (2, 2): "straight", (1, 2): "junction",
        (1, 1): _custom([[(-150, 0), (-84, 0), (-66, -34), (-19, 32), (28, -50), (84, 0), (150, 0)]],
                        [(-150, 0), (-84, 0), (-66, -34), (-19, 32), (28, -50), (84, 0), (150, 0)], name="sawtooth_real"),
        (1, 0): "junction", (2, 0): "straight", (3, 0): "straight", (4, 0): "straight", (5, 0): "corner",
        (5, 1): "straight", (5, 2): "junction",
        # bottom row: the line jogs up, breaks, and comes back from below
        (5, 3): _custom([[(-150, 0), (-30, 0), (-12, 6), (-4, 13)], [(14, -26), (40, -10), (80, -2), (150, 0)]], EW, name="jog_gap"),
        (5, 4): "straight",
    }
    route = [(0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5),
             (4, 4), (3, 4), (2, 4), (2, 3), (3, 3), (4, 3), (4, 2), (4, 1), (3, 1), (2, 1), (3, 1), (4, 1),
             (4, 2), (3, 2), (2, 2), (1, 2), (1, 1), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2),
             (5, 3), (5, 4), (5, 5)]
    extra = {(4, 5): "ES", (4, 4): "WS", (2, 4): "NE", (2, 3): "NW", (4, 3): "SE", (4, 2): "S", (4, 1): "W",
             (2, 1): "N", (1, 2): "N", (1, 0): "N", (5, 2): "S"}
    loops = {(4, 4): "cw", (2, 4): "cw", (2, 3): "ccw", (4, 3): "ccw"}
    decor = {(0, 0): _custom([[(0, -150), (0, 15)], [(0, 0), (150, 0)]], None)}
    return CourseSpec(route, styles, extra, loops, name="lab_replica", seed=107, decor=decor, start_bar=False)


@scenario
def obstacle_run():
    """Long straights (3 tiles = 900 mm) between a corner, a marked junction and another corner: room to put a
    block on the line and go round it (rule 1.4.6). Used by run_obstacle_batch.py --detour."""
    route = [(5, 0), (4, 0), (3, 0), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4),
             (3, 4), (4, 4), (4, 5)]
    styles = {(0, 0): "corner", (0, 4): "junction", (4, 4): "corner"}
    extra = {(0, 4): "E"}
    return CourseSpec(route, styles, extra, name="obstacle_run", seed=107)
