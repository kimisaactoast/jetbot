"""Course model: a 6x6 grid of 300 mm tiles, drawn from a ROUTE through the grid.

A course is described by the route the robot must drive (a list of grid cells) plus a style per cell.
Everything else is derived, the way a course designer would build it:
  * a cell's tape arms come from the edges the route uses (plus optional decoy arms),
  * green markers are placed wherever the route TURNS at a junction (rule: just before the junction,
    on the side of the turn; two markers = dead end, turn around),
  * the reference route (centre line the robot should follow) is produced at the same time, so a run
    can be graded: wrong turns show up as leaving the route.

Grid: row 0 is the top (north) row, column 0 the left (west) column, like your photo of the course.
World coordinates are millimetres, x east, y north, origin at the south-west corner of the grid.
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

TILE = 300.0
GRID = 6
TAPE_W = 17.5         # fitted from the real camera frame (photo: ~16-18 mm)
MARKER = 25.0
MARGIN = 300.0
PPM = 1.5             # texture pixels per mm

DIRS = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
ANGLE = {"E": 0, "N": 90, "W": 180, "S": 270}
STEP = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}   # (drow, dcol)

STRAIGHT_STYLES = ("straight", "gap", "gap_long", "zigzag", "square_wave", "sawtooth", "wiggle", "junction", "loop")
TURN_STYLES = ("curve", "corner", "acute", "chamfer", "junction", "loop")


# ------------------------------------------------------------------ small geometry helpers
def edge_between(a, b):
    dr, dc = b[0] - a[0], b[1] - a[1]
    for e, s in STEP.items():
        if s == (dr, dc):
            return e
    raise ValueError("cells %s and %s are not neighbours" % (a, b))


def cell_center(rc):
    r, c = rc
    return np.array([c * TILE + TILE / 2, (GRID - 1 - r) * TILE + TILE / 2])


def rot(points, degrees):
    a = math.radians(degrees)
    m = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.asarray(points, float) @ m.T


def turn_of(entry, exit_):
    """'S'traight, 'L'eft, 'R'ight or 'U'-turn for a robot entering through edge `entry` and leaving via `exit_`."""
    if exit_ == entry:
        return "U"
    if exit_ == OPP[entry]:
        return "S"
    d_in = -np.array(DIRS[entry])
    d_out = np.array(DIRS[exit_])
    return "L" if d_in[0] * d_out[1] - d_in[1] * d_out[0] > 0 else "R"


def canonical_rotation(entry):
    """Rotation (deg) that maps the canonical tile (entering from S, heading north) onto `entry`."""
    return ANGLE[entry] - ANGLE["S"]


def resample(points, step=5.0):
    pts = np.asarray(points, float)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.linalg.norm(b - a)
        n = max(1, int(math.ceil(L / step)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * i / n)
    return np.array(out)


def arc(center, radius, a0, a1, n=24):
    t = np.linspace(math.radians(a0), math.radians(a1), n)
    return np.stack([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)], axis=1)


# ------------------------------------------------------------------ tile content (canonical frame)
# Canonical frame: tile centre at (0, 0), the robot enters at (0, -150) heading north (+y).
# Each style returns (tape polylines, route polyline, gaps) where gaps are (start, end) arc lengths along
# the tape that are left blank.

def style_points(style, turn, rng):
    """Centre line of a two-arm tile. turn: 'S', 'L' or 'R'."""
    h = TILE / 2
    if turn == "S":
        if style in ("straight", "gap", "gap_long"):
            return [(0, -h), (0, h)]
        if style == "zigzag":
            a = rng.uniform(60, 105) * rng.choice([-1, 1])
            y1 = rng.uniform(-90, -50)
            y2 = rng.uniform(-20, 20)
            y3 = rng.uniform(60, 100)
            return [(0, -h), (0, y1), (a, y2), (-0.5 * a, y3), (0, h)]
        if style == "square_wave":
            s = rng.uniform(35, 70) * rng.choice([-1, 1])
            y1 = rng.uniform(-80, -30)
            y2 = y1 + rng.uniform(50, 100)
            return [(0, -h), (0, y1), (s, y1), (s, y2), (0, y2), (0, h)]
        if style == "sawtooth":
            amp, period, n = rng.uniform(18, 30), rng.uniform(30, 45), int(rng.integers(3, 5))
            y = -n * period / 2
            pts = [(0, -h), (0, y)]
            for i in range(n):
                pts.append(((amp if i % 2 == 0 else -amp), y + period * (i + 0.5)))
            pts.append((0, y + n * period))
            pts.append((0, h))
            return pts
        if style == "wiggle":
            amp = rng.uniform(20, 40)
            ys = np.linspace(-h, h, 60)
            return [(amp * math.sin(math.pi * (y + h) / h), y) for y in ys]
    else:
        if style == "curve":
            pts = arc((-h, -h), h, 0, 90)
        elif style == "corner":
            pts = [(0, -h), (0, 0), (-h, 0)]
        elif style == "acute":       # overshoot then cut back: a turn sharper than 90 degrees
            d = rng.uniform(40, 70)
            pts = [(0, -h), (0, d), (-d, 0), (-h, 0)]
        elif style == "chamfer":
            d = rng.uniform(30, 60)
            pts = [(0, -h), (0, -d), (-d, 0), (-h, 0)]
        else:
            raise ValueError(style)
        pts = np.asarray(pts, float)
        if turn == "R":
            pts[:, 0] *= -1
        return pts
    raise ValueError("style %s cannot go %s" % (style, turn))


def gap_intervals(style, length, rng):
    if style == "gap":
        out, s = [], rng.uniform(30, 70)
        while s < length - 40:
            g = rng.uniform(20, 50)
            out.append((s, s + g))
            s += g + rng.uniform(35, 80)
        return out
    if style == "gap_long":
        g = rng.uniform(90, 150)
        s = (length - g) / 2 + rng.uniform(-30, 30)
        return [(s, s + g)]
    return []


def split_gaps(points, gaps):
    """Split a polyline into drawn pieces, removing arc-length intervals."""
    pts = resample(points, 2.0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    keep = np.ones(len(pts), bool)
    for a, b in gaps:
        keep &= ~((s > a) & (s < b))
    pieces, cur = [], []
    for p, k in zip(pts, keep):
        if k:
            cur.append(p)
        elif cur:
            pieces.append(np.array(cur)); cur = []
    if cur:
        pieces.append(np.array(cur))
    return [p for p in pieces if len(p) >= 2]


def loop_perimeter(half=105.0, corner=18.0, bulge=8.0):
    """Closed counter-clockwise perimeter of the rounded, slightly bulging square used by loop tiles.
    Returns (points, index of the S, E, N, W side midpoints)."""
    pts, mids = [], {}
    # each side: from one corner to the next, bulging outward; then a corner arc
    sides = [("S", (0, -1)), ("E", (1, 0)), ("N", (0, 1)), ("W", (-1, 0))]
    for name, (nx, ny) in sides:
        tx, ty = -ny, nx                      # travel direction along this side (counter-clockwise)
        for i, t in enumerate(np.linspace(-1, 1, 21)):
            along = t * (half - corner)
            out = half + bulge * (1 - t * t)
            if i == 10:
                mids[name] = len(pts)
            pts.append((nx * out + tx * along, ny * out + ty * along))
        # corner arc to the next side
        cxy = np.array([nx + tx, ny + ty]) * (half - corner)
        a0 = math.degrees(math.atan2(ny, nx))
        for a in np.linspace(a0, a0 + 90, 7)[1:-1]:
            pts.append((cxy[0] + corner * math.cos(math.radians(a)), cxy[1] + corner * math.sin(math.radians(a))))
    return np.array(pts), mids


# ------------------------------------------------------------------ course description
@dataclass
class CourseSpec:
    route: list                                   # [(row, col), ...] start cell first, finish cell last
    styles: dict = field(default_factory=dict)    # {(row, col): style}
    extra_arms: dict = field(default_factory=dict)  # {(row, col): "NE"} decoy tape arms to those edges
    loop_dirs: dict = field(default_factory=dict)   # {(row, col): "cw"/"ccw"} for loop tiles
    name: str = "course"
    seed: int = 0
    decor: dict = field(default_factory=dict)       # {(row, col): custom tile} tape on cells the route never uses
    start_bar: bool = True                          # False: start tile line runs right through (no start bar)


@dataclass
class Course:
    spec: CourseSpec
    texture: np.ndarray
    specular: np.ndarray
    route: np.ndarray            # reference centre line, Nx2 mm, 5 mm spacing
    route_s: np.ndarray          # arc length of each route point
    route_cell: list             # route cell index of each route point
    start_pose: tuple            # (x, y, heading)
    finish_s: float              # arc length where the red band starts
    background: tuple = (196, 200, 200)   # light stone floor around the course (bright in the real frame)
    markers: list = field(default_factory=list)

    def world_to_pixel(self, wx, wy):
        return ((wx + MARGIN) * PPM - 0.5).astype(np.float32), ((GRID * TILE + MARGIN - wy) * PPM - 0.5).astype(np.float32)

    def cell_at(self, x, y):
        c, r = int(x // TILE), GRID - 1 - int(y // TILE)
        return (r, c) if 0 <= r < GRID and 0 <= c < GRID else None


def build_course(spec: CourseSpec, rng=None, jitter=True):
    rng = rng or np.random.default_rng(spec.seed)
    route = [tuple(c) for c in spec.route]
    n = len(route)
    if n < 2:
        raise ValueError("route needs at least a start and a finish cell")
    for a, b in zip(route[:-1], route[1:]):
        edge_between(a, b)

    # traversals: (cell, entry edge, exit edge, route index)
    trav = []
    for i, cell in enumerate(route):
        exit_ = edge_between(cell, route[i + 1]) if i < n - 1 else None
        entry = edge_between(cell, route[i - 1]) if i > 0 else None
        if entry is None:
            entry = OPP[exit_]
        if exit_ is None:
            exit_ = OPP[entry]
        trav.append((cell, entry, exit_, i))

    by_cell = {}
    for t in trav:
        by_cell.setdefault(t[0], []).append(t)

    tiles = {}          # cell -> dict(tape=[polylines], markers=[(x,y)], red=..., silver=...) in tile-local coords
    route_parts = {}    # route index -> local polyline
    for cell, ts in by_cell.items():
        tiles[cell], parts = draw_cell(cell, ts, spec, route, rng)
        route_parts.update(parts)
    for cell, custom in spec.decor.items():
        if cell in tiles:
            raise ValueError("decor cell %s is on the route" % (cell,))
        tiles[cell] = dict(tape=[np.asarray(p, float) for p in custom["pieces"]], markers=[], red=None, silver=None)

    # assemble the reference route in world coordinates
    pts, cells = [], []
    finish_s = None
    for i in range(n):
        local = np.asarray(route_parts[i], float)
        world = local + cell_center(route[i])
        world = resample(world, 5.0)
        if pts:
            world = world[1:]
        pts.extend(world)
        cells.extend([i] * len(world))
    pts = np.array(pts)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    finish_s = s[-1] - tiles[route[-1]]["finish_back"]   # arc length where the red band starts

    texture, specular = render_texture(tiles, rng, jitter)

    # start: axle 90 mm into the start tile, on the line, facing the exit
    c0, entry0, exit0, _ = trav[0]
    d = np.array(DIRS[exit0], float)
    p0 = cell_center(c0) - d * (TILE / 2 - 90.0)
    heading = math.atan2(d[1], d[0])
    markers = []
    for cell, t in tiles.items():
        for m in t["markers"]:
            markers.append(tuple(np.array(m) + cell_center(cell)))
    return Course(spec, texture, specular, pts, s, cells, (p0[0], p0[1], heading), finish_s, markers=markers)


def draw_cell(cell, ts, spec, route, rng):
    """Tape, markers and route pieces for one cell (tile-local coords, centre origin, y north)."""
    h = TILE / 2
    style = spec.styles.get(cell)
    tile = dict(tape=[], markers=[], red=None, silver=None)
    parts = {}
    first, last = ts[0][3] == 0, ts[-1][3] == len(route) - 1
    arms = set()
    for _, e, x, _ in ts:
        arms.update([e, x])
    arms.update(spec.extra_arms.get(cell, ""))
    turns = [turn_of(e, x) for _, e, x, _ in ts]

    if first and len(ts) == 1:                         # ---------------- start tile
        _, e, x, i = ts[0]
        a = canonical_rotation(e)
        if spec.start_bar:
            tile["tape"] += [rot([(0, -h + 40), (0, h)], a), rot([(-40, -h + 40), (40, -h + 40)], a)]
        else:
            tile["tape"].append(rot([(0, -h), (0, h)], a))
        parts[i] = rot([(0, -h + 90), (0, h)], a)
        return tile, parts

    if last and len(ts) == 1:                          # ---------------- finish tile
        _, e, x, i = ts[0]
        a = canonical_rotation(e)
        red0, red1 = -30.0, 45.0
        tile["tape"].append(rot([(0, -h), (0, red0)], a))
        tile["red"] = rot([(-h, red0), (h, red0), (h, red1), (-h, red1)], a)
        tile["silver"] = rot([(-h, red1), (h, red1), (h, h), (-h, h)], a)
        parts[i] = rot([(0, -h), (0, red1 + 40.0)], a)
        tile["finish_back"] = (red1 + 40.0) - red0     # route end -> start of the red band
        return tile, parts

    if style == "loop":
        return draw_loop(cell, ts, spec, tile, parts, arms, rng)

    if isinstance(style, dict):                          # ---------------- custom tile (world-local coords)
        tile["tape"] += [np.asarray(p, float) for p in style["pieces"]]
        tile["markers"] += [tuple(m) for m in style.get("markers", [])]
        path = np.asarray(style["route"], float)
        for _, e, x, i in ts:
            entry_pt = np.array(DIRS[e], float) * h
            p = path if np.linalg.norm(path[0] - entry_pt) < np.linalg.norm(path[-1] - entry_pt) else path[::-1]
            parts[i] = p
        return tile, parts

    pair = {ts[0][1], ts[0][2]}
    repeated = (len(ts) > 1 and len(arms) == 2 and all({e, x} == pair and e != x for _, e, x, _ in ts)
                and style not in ("junction", "deadend"))
    if repeated:                                        # same two-arm tile driven again (e.g. back from a dead end)
        _, e0, x0, _ = ts[0]
        t0 = turn_of(e0, x0)
        if style is None or (t0 == "S" and style not in STRAIGHT_STYLES) or (t0 != "S" and style not in TURN_STYLES):
            style = "straight" if t0 == "S" else "curve"
        pts = np.asarray(style_points(style, t0, rng), float)
        a = canonical_rotation(e0)
        gaps = gap_intervals(style, float(np.sum(np.linalg.norm(np.diff(resample(pts, 2), axis=0), axis=1))), rng)
        for piece in split_gaps(pts, gaps):
            tile["tape"].append(rot(piece, a))
        fwd = rot(pts, a)
        for _, e, x, i in ts:
            parts[i] = fwd if e == e0 else fwd[::-1]
        return tile, parts

    simple = len(ts) == 1 and len(arms) == 2 and turns[0] != "U" and style not in ("junction", "deadend")
    if simple:                                          # ---------------- two-arm tile
        _, e, x, i = ts[0]
        t = turns[0]
        if style is None or (t == "S" and style not in STRAIGHT_STYLES) or (t != "S" and style not in TURN_STYLES):
            style = "straight" if t == "S" else "curve"
        pts = np.asarray(style_points(style, t, rng), float)
        a = canonical_rotation(e)
        gaps = gap_intervals(style, float(np.sum(np.linalg.norm(np.diff(resample(pts, 2), axis=0), axis=1))), rng)
        for piece in split_gaps(pts, gaps):
            tile["tape"].append(rot(piece, a))
        parts[i] = rot(pts, a)
        return tile, parts

    # ---------------------------------------------------------------- junction (T / cross / dead end)
    if "U" in turns:   # a dead end needs a crossbar to turn around at
        for _, e, x, _ in ts:
            if x == e:
                for side in DIRS:
                    if side not in (e, OPP[e]):
                        arms.add(side)
    if len(arms) < 3:    # junction style on a plain turn/straight: add a decoy arm
        free = [d for d in DIRS if d not in arms]
        arms.add(free[int(rng.integers(len(free)))])
    for arm in sorted(arms):
        d = np.array(DIRS[arm], float)
        tile["tape"].append(np.array([d * h, (0.0, 0.0)]))
    for (_, e, x, i), t in zip(ts, turns):
        ein = np.array(DIRS[e], float) * h
        xout = np.array(DIRS[x], float) * h
        parts[i] = np.array([ein, (0.0, 0.0), xout])
        d_in = -np.array(DIRS[e], float)
        left = np.array([-d_in[1], d_in[0]])
        back = TAPE_W / 2 + 1.0 + MARKER / 2
        side = TAPE_W / 2 + 1.0 + MARKER / 2
        if t in ("L", "U"):
            tile["markers"].append(-d_in * back + left * side)
        if t in ("R", "U"):
            tile["markers"].append(-d_in * back - left * side)
    return tile, parts


def draw_loop(cell, ts, spec, tile, parts, arms, rng):
    h = TILE / 2
    per, mids = loop_perimeter()
    half_out = np.linalg.norm(per[mids["N"]])
    for arm in sorted(arms):
        d = np.array(DIRS[arm], float)
        tile["tape"].append(np.array([d * h, d * (half_out - 2)]))
    tile["tape"].append(np.vstack([per, per[:1]]))
    m = len(per)
    for _, e, x, i in ts:
        if x == e:
            raise ValueError("loop tile cannot be a dead end")
        order = ["S", "E", "N", "W"]
        ccw_steps = (order.index(x) - order.index(e)) % 4
        default = "ccw" if ccw_steps in (1,) else "cw" if ccw_steps == 3 else ("ccw" if rng.random() < 0.5 else "cw")
        direction = spec.loop_dirs.get(cell, default)
        i0, i1 = mids[e], mids[x]
        if direction == "ccw":
            idx = [(i0 + k) % m for k in range(((i1 - i0) % m) + 1)]
        else:
            idx = [(i0 - k) % m for k in range(((i0 - i1) % m) + 1)]
        path = per[idx]
        de, dx = np.array(DIRS[e], float), np.array(DIRS[x], float)
        parts[i] = np.vstack([de * h, path, dx * h])
        # entry marker: on the stub, just before the side, on the turn side
        d_in = -de
        left = np.array([-d_in[1], d_in[0]])
        turn_left = direction == "cw"
        back = TAPE_W / 2 + 1.0 + MARKER / 2
        side = TAPE_W / 2 + 1.0 + MARKER / 2
        jx = de * half_out
        tile["markers"].append(jx - d_in * back + (left if turn_left else -left) * side)
        # exit marker: on the perimeter just before the exit stub, outside the square
        p_exit = per[i1]
        before = path[-2] - path[-1]
        before /= np.linalg.norm(before)
        tile["markers"].append(p_exit + before * back + dx * side)
    return tile, parts


# ------------------------------------------------------------------ texture
def render_texture(tiles, rng, jitter=True):
    size = int(round((GRID * TILE + 2 * MARGIN) * PPM))
    tex = np.empty((size, size, 3), np.uint8)
    tex[:] = (196, 200, 200)
    noise = rng.normal(0, 12, (size // 8, size // 8)).astype(np.float32)
    noise = cv2.resize(noise, (size, size), interpolation=cv2.INTER_LINEAR)
    tex = np.clip(tex.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    spec = np.zeros((size, size), np.uint8)
    seam = (120, 120, 122)
    g0 = int(round(MARGIN * PPM))
    g1 = int(round((MARGIN + GRID * TILE) * PPM))
    tex[g0:g1, g0:g1] = seam
    tp = int(round(TILE * PPM))
    for r in range(GRID):
        for c in range(GRID):
            t = tiles.get((r, c), dict(tape=[], markers=[], red=None, silver=None))
            canvas, scanvas = draw_tile_canvas(t, rng)
            if jitter:
                ang = rng.uniform(-0.8, 0.8)
                dx, dy = rng.uniform(-2.5, 2.5, 2) * PPM
            else:
                ang, dx, dy = 0.0, 0.0, 0.0
            M = cv2.getRotationMatrix2D((tp / 2, tp / 2), ang, 1.0)
            M[:, 2] += (dx, dy)
            warped = cv2.warpAffine(canvas, M, (tp, tp), flags=cv2.INTER_LINEAR, borderValue=seam)
            swarped = cv2.warpAffine(scanvas, M, (tp, tp), flags=cv2.INTER_LINEAR, borderValue=0)
            y0, x0 = g0 + r * tp, g0 + c * tp
            b = 1   # 1 px (0.7 mm) seam
            tex[y0 + b:y0 + tp - b, x0 + b:x0 + tp - b] = warped[b:tp - b, b:tp - b]
            spec[y0 + b:y0 + tp - b, x0 + b:x0 + tp - b] = swarped[b:tp - b, b:tp - b]
    return tex, spec


def draw_tile_canvas(t, rng):
    tp = int(round(TILE * PPM))
    shade = rng.uniform(215, 240)
    canvas = np.empty((tp, tp, 3), np.float32)
    canvas[:] = (shade, shade, shade * rng.uniform(0.98, 1.02))
    small = rng.normal(0, 2.5, (tp // 6, tp // 6)).astype(np.float32)
    canvas += cv2.resize(small, (tp, tp))[..., None]
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    spec = np.zeros((tp, tp), np.uint8)
    shift = 4
    k = float(1 << shift)

    def P(pts):
        pts = np.asarray(pts, float)
        px = (pts[:, 0] + TILE / 2) * PPM
        py = (TILE / 2 - pts[:, 1]) * PPM
        return (np.stack([px, py], 1) * k).round().astype(np.int32)

    if t.get("red") is not None:
        cv2.fillPoly(canvas, [P(t["red"])], (45, 40, 205), cv2.LINE_AA, shift)
    if t.get("silver") is not None:
        mask = np.zeros((tp, tp), np.uint8)
        cv2.fillPoly(mask, [P(t["silver"])], 255, cv2.LINE_AA, shift)
        crinkle = cv2.resize(rng.uniform(150, 255, (tp // 5, tp // 5)).astype(np.float32), (tp, tp),
                             interpolation=cv2.INTER_NEAREST)
        crinkle = cv2.GaussianBlur(crinkle, (3, 3), 0)
        sel = mask > 127
        canvas[sel] = np.stack([crinkle[sel]] * 3, 1).astype(np.uint8)
        sp = cv2.resize(rng.uniform(0, 1, (tp // 4, tp // 4)).astype(np.float32), (tp, tp))
        spec[sel] = np.clip(sp[sel] * 180, 0, 255).astype(np.uint8)

    tape_shade = int(rng.uniform(20, 40))
    thick = int(round(TAPE_W * PPM))
    for poly in t["tape"]:
        cv2.polylines(canvas, [P(poly)], False, (tape_shade,) * 3, thick, cv2.LINE_AA, shift)
    for (mx, my) in t["markers"]:
        sq = [(mx - MARKER / 2, my - MARKER / 2), (mx + MARKER / 2, my - MARKER / 2),
              (mx + MARKER / 2, my + MARKER / 2), (mx - MARKER / 2, my + MARKER / 2)]
        g = rng.uniform(0.85, 1.15)
        cv2.fillPoly(canvas, [P(sq)], (int(70 * g), int(150 * g), int(45 * g)), cv2.LINE_AA, shift)
    # sparkles: scratches and dust on the glossy surface catch the light
    nsp = int(rng.integers(15, 40))
    for _ in range(nsp):
        x, y = rng.uniform(0, tp, 2)
        cv2.circle(spec, (int(x), int(y)), int(rng.integers(1, 3)), int(rng.uniform(120, 255)), -1)
    return canvas, spec


# ------------------------------------------------------------------ random courses
def random_spec(seed, min_len=14, max_len=26, weights=None):
    """A random course: self-avoiding route through the 6x6 grid, random tile styles, decoy arms,
    loops (close-together markers) and dead-end detours."""
    rng = np.random.default_rng(seed)
    w = dict(straight=3, gap=1.5, gap_long=0.7, zigzag=2, square_wave=1.5, sawtooth=1, wiggle=0.6,
             junction=2.2, loop=2.0, curve=2, corner=2.5, acute=1.2, chamfer=0.8, deadend=0.25)
    if weights:
        w.update(weights)
    for _ in range(500):
        path = _random_walk(rng, int(rng.integers(min_len, max_len + 1)))
        if path is not None:
            break
    else:
        raise RuntimeError("could not generate a route")

    styles, extra, loop_dirs = {}, {}, {}
    used = set(path)
    final_route = list(path)
    detours = []
    for i in range(1, len(path) - 1):
        cell = path[i]
        e, x = edge_between(cell, path[i - 1]), edge_between(cell, path[i + 1])
        t = turn_of(e, x)
        names = STRAIGHT_STYLES if t == "S" else TURN_STYLES
        p = np.array([w[s] for s in names], float)
        style = names[int(rng.choice(len(names), p=p / p.sum()))]
        if i == 1:      # the tile after the start is a plain one (as on real courses)
            style = "straight" if t == "S" else ("curve" if rng.random() < 0.5 else "corner")
        styles[cell] = style
        if style == "junction":
            free = [d for d in DIRS if d not in (e, x)]
            k = int(rng.integers(1, len(free) + 1))
            extra[cell] = "".join(rng.choice(free, size=k, replace=False))
            # dead-end detour: go straight on into a dead end first, turn around, then take the turn
            if t in ("L", "R") and rng.random() < w["deadend"]:
                ahead = OPP[e]
                dr, dc = STEP[ahead]
                d_cell = (cell[0] + dr, cell[1] + dc)
                if 0 <= d_cell[0] < GRID and 0 <= d_cell[1] < GRID and d_cell not in used:
                    used.add(d_cell)
                    detours.append((cell, d_cell))
                    styles[d_cell] = "deadend"
        if style == "loop":
            loop_dirs[cell] = "ccw" if rng.random() < 0.5 else "cw"
    for cell, d_cell in detours:
        k = final_route.index(cell)
        final_route[k + 1:k + 1] = [d_cell, cell]
    return CourseSpec(route=final_route, styles=styles, extra_arms=extra, loop_dirs=loop_dirs,
                      name="random_%d" % seed, seed=seed)


def _random_walk(rng, length):
    start = (int(rng.integers(GRID)), int(rng.integers(GRID)))
    path = [start]
    seen = {start}

    def dfs(depth):
        if len(path) >= length:
            return True
        r, c = path[-1]
        options = [(r + dr, c + dc) for dr, dc in STEP.values()]
        options = [o for o in options if 0 <= o[0] < GRID and 0 <= o[1] < GRID and o not in seen]
        rng.shuffle(options)
        for o in options:
            path.append(o); seen.add(o)
            if dfs(depth + 1):
                return True
            path.pop(); seen.discard(o)
            if depth > 60:
                return False
        return False

    return path if dfs(0) else None
