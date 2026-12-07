"""Synthetic perception self-test (from the v18 notebook): draws simple line / marker images and checks
what perception reports. Run it after any change to perception: in the notebook (cell 3) or on a laptop with
    python selftest.py
"""
import cv2
import numpy as np
import jetbot_core_v18 as core


def synth(lines=(), markers=(), thickness=10):
    img = np.full((224, 224, 3), 235, np.uint8)
    for x0, y0, x1, y1 in lines:
        cv2.line(img, (x0, y0), (x1, y1), (20, 20, 20), thickness)
    for x, y in markers:
        cv2.rectangle(img, (x - 7, y - 7), (x + 7, y + 7), (40, 170, 40), -1)
    return img

def rotate(img, degrees):
    """Same drawing seen with the robot turned by `degrees` (positive = counter-clockwise in the image)."""
    M = cv2.getRotationMatrix2D((img.shape[1] / 2.0, img.shape[0] / 2.0), degrees, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST, borderValue=(235, 235, 235))

def self_test(verbose=True):
    V = (112, 0, 112, 223)
    cases = [
        ("straight line", synth([V]), lambda o: abs(o.positions["middle"]) < 0.05 and o.junction_y is None),
        ("4-way: middle band not pulled sideways", synth([V, (0, 140, 223, 140)]),
         lambda o: abs(o.positions["middle"]) < 0.05 and o.junction_y is not None),
        ("T with left branch: keep through-line", synth([V, (0, 140, 112, 140)]),
         lambda o: abs(o.positions["middle"]) < 0.05),
        ("unmarked left corner: still steer left", synth([(112, 223, 112, 140), (112, 140, 0, 140)]),
         lambda o: o.positions["middle"] is not None and o.positions["middle"] < -0.2),
        ("left marker before junction", synth([V, (0, 140, 223, 140)], [(94, 156)]),
         lambda o: o.direction == "LEFT"),
        ("right marker before junction", synth([V, (0, 140, 223, 140)], [(130, 156)]),
         lambda o: o.direction == "RIGHT"),
        ("dead end (both markers)", synth([V, (0, 140, 223, 140)], [(94, 156), (130, 156)]),
         lambda o: o.direction == "BOTH"),
        ("marker beyond the crossbar is ignored", synth([V, (0, 175, 223, 175)], [(94, 157)]),
         lambda o: o.direction not in ("LEFT", "RIGHT", "BOTH")),
        ("marker with no junction is ignored", synth([V], [(94, 170)]),
         lambda o: o.direction not in ("LEFT", "RIGHT", "BOTH")),
        # v15: right after a turn the line just left lies across the bottom of the image
        ("old line across bottom + left marker", synth([V, (0, 120, 223, 120), (0, 205, 223, 205)], [(94, 150)]),
         lambda o: o.direction == "LEFT" and abs(o.marker_junction_y - 0.54) < 0.05),
        ("sharp corner, then right marker", synth([(223, 205, 112, 205), (112, 205, 112, 0), (0, 120, 223, 120)], [(130, 150)]),
         lambda o: o.direction == "RIGHT"),
        ("beyond crossbar, far junction: ignored", synth([V, (0, 175, 223, 175), (0, 60, 223, 60)], [(94, 157)]),
         lambda o: o.direction not in ("LEFT", "RIGHT", "BOTH")),
    ]
    # v16: junction seen at an angle (robot arriving off a zig-zag or not square to the line)
    cases += [
        ("diagonal crossbar, left marker", synth([(112, 223, 112, 130), (10, 190, 200, 80)], [(92, 160)]),
         lambda o: o.direction == "LEFT"),
        ("T seen at +25 deg, left marker", rotate(synth([V, (0, 120, 223, 120)], [(94, 150)]), 25),
         lambda o: o.direction == "LEFT"),
        ("T seen at -25 deg, right marker", rotate(synth([V, (0, 120, 223, 120)], [(130, 150)]), -25),
         lambda o: o.direction == "RIGHT"),
        ("dead end seen at +20 deg", rotate(synth([V, (0, 120, 223, 120)], [(94, 150), (130, 150)]), 20),
         lambda o: o.direction == "BOTH"),
        ("tilted line, no junction: no crossbar", rotate(synth([V]), 30),
         lambda o: o.junction_y is None),
        ("tilted line + marker, no junction: ignored", rotate(synth([V], [(94, 150)]), 30),
         lambda o: o.direction not in ("LEFT", "RIGHT", "BOTH")),
    ]
    passed = 0
    for name, img, check in cases:
        obs = core.perceive(img)[0]
        ok = bool(check(obs))
        passed += ok
        if verbose:
            pos = {k: (None if v is None else round(v, 2)) for k, v in obs.positions.items()}
            jy = None if obs.junction_y is None else round(obs.junction_y, 2)
            print("%-42s %s  dir=%-7s junction=%s %s" % (name, "PASS" if ok else "FAIL", obs.direction, jy, pos))
    print("%d/%d passed" % (passed, len(cases)))
    return passed == len(cases)



if __name__ == "__main__":
    self_test()
