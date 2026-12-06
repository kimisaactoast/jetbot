"""v22 learned steering network. The SAME file goes on the robot (next to jetbot_core_v22.py).

Input : the 224x224 BGR camera frame, resized to 112x112 (cv2.INTER_AREA), values 0..1.
Command: NONE / LEFT / RIGHT - the turn a green marker asked for, latched by the rule-based marker detector
        until the junction is passed (the marker itself disappears under the camera before the junction).
Output: where the route goes next, as 5 points along it (40, 80, 120, 160, 200 mm further along the route),
        each (forward, left) in mm from the wheel axle. The controller steers toward these points.
"""
import torch
import torch.nn as nn

IMG = 112
LOOKAHEADS = (40.0, 80.0, 120.0, 160.0, 200.0)
LABEL_SCALE = 100.0          # network outputs are in units of 100 mm
COMMANDS = ("NONE", "LEFT", "RIGHT")


def block(cin, cout, k, s):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SteerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(3, 24, 5, 2),      # 56
            block(24, 32, 3, 2),     # 28
            block(32, 48, 3, 2),     # 14
            block(48, 64, 3, 2),     # 7
            block(64, 64, 3, 1),     # 7
        )
        self.flat = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True))
        self.cmd = nn.Embedding(len(COMMANDS), 32)
        self.head = nn.Sequential(nn.Linear(128 + 32, 128), nn.ReLU(inplace=True), nn.Linear(128, 2 * len(LOOKAHEADS)))

    def forward(self, x, cmd):
        return self.head(torch.cat([self.flat(self.features(x)), self.cmd(cmd)], dim=1))


# ---------------------------------------------------------------- v25: memory network
HISTORY_S = (0.2, 0.4, 0.8)   # earlier frames fed in with the current one (seconds back)


class SteerSeqNet(nn.Module):
    """Current frame + frames 0.2/0.4/0.8 s ago (stacked as channels, newest first), the robot's motion since
    each of those frames (x/100 mm, y/100 mm, heading rad in the current robot frame), and the turn command."""
    def __init__(self, n_hist=len(HISTORY_S)):
        super().__init__()
        self.features = nn.Sequential(
            block(3 * (1 + n_hist), 32, 5, 2),   # 56
            block(32, 40, 3, 2),                 # 28
            block(40, 56, 3, 2),                 # 14
            block(56, 64, 3, 2),                 # 7
            block(64, 64, 3, 1),                 # 7
        )
        self.flat = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True))
        self.pose = nn.Sequential(nn.Linear(3 * n_hist, 32), nn.ReLU(inplace=True))
        self.cmd = nn.Embedding(len(COMMANDS), 32)
        self.head = nn.Sequential(nn.Linear(128 + 32 + 32, 128), nn.ReLU(inplace=True),
                                  nn.Linear(128, 2 * len(LOOKAHEADS)))

    def forward(self, x, pose, cmd):
        return self.head(torch.cat([self.flat(self.features(x)), self.pose(pose), self.cmd(cmd)], dim=1))
