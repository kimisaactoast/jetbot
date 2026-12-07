"""Camera obstacle detector for the JetBot (runs next to v18, in its own thread).

A ResNet-18 trained on the v18 runs plus real and synthetic obstacles looks at the whole 224x224 frame and
gives the probability that something lies in the stop zone (about 60-220 mm ahead of the wheels, 70 mm
either side of the robot's centre line). It runs in a background thread on the newest camera frame, so the
line-following loop keeps its own speed; the loop only reads the latest result.

    import obstacle_net
    det = obstacle_net.ObstacleDetector(get_sample=lambda: runner._latest["sample"])
    det.start()
    ...  det.blocked  /  det.probability  /  det.rate_hz
    det.stop()

It produces a result every PERIOD seconds (not as fast as it can: that slowed the line follower down).
BLOCKED after STOP_VOTES results in a row at or above the threshold; CLEAR again after CLEAR_VOTES results in
a row below it (so the robot does not start, stop, start while an object is being removed).
Python 3.6 / the JetBot's older PyTorch compatible; the weights are plain numpy arrays (obstacle_net.npz).
"""
import os
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "obstacle_net.npz")
THRESHOLD = 0.35        # from training: lowest value with no false stops on 8 obstacle-free runs, + margin
STOP_VOTES = 3          # results in a row at/above the threshold -> blocked
CLEAR_VOTES = 4         # results in a row below the threshold -> clear again
PERIOD = 0.15           # s between results (~6-7 per second). Running flat out (~20/s) slowed the line-following
                        # loop from ~37 to ~51 ms per frame on the Jetson (runs 16:50, 16:54) and it lost the line.
MAX_AGE = 1.0           # s: a result older than this is not trusted (thread stalled) -> treated as blocked
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ObstacleDetector(object):
    def __init__(self, get_sample, weights=WEIGHTS, threshold=THRESHOLD, use_gpu=True):
        import torch
        import torchvision
        torch.set_num_threads(1)              # leave the CPU cores to the camera and the line-following loop
        self.torch = torch
        self.get_sample = get_sample          # () -> (frame BGR 224x224, capture time) or None
        self.threshold = threshold
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        data = np.load(weights)
        model.load_state_dict({k: torch.from_numpy(np.array(data[k])) for k in data.files})
        model.eval().to(self.device)
        self.half = self.device.type == "cuda"
        if self.half:
            model.half()
        self.model = model
        self.mean = torch.from_numpy(MEAN).view(1, 3, 1, 1).to(self.device)
        self.std = torch.from_numpy(STD).view(1, 3, 1, 1).to(self.device)
        self.probability = None
        self.result_time = None
        self.infer_ms = None
        self.rate_hz = None
        self.blocked = False
        self._above = 0
        self._below = 0
        self._running = False
        self._thread = None
        self._last_stamp = None
        # warm-up: the first CUDA call takes seconds; do it now, not during a run
        t = time.time()
        self.predict(np.zeros((224, 224, 3), np.uint8))
        print("obstacle detector on %s, warm-up %.1f s" % (self.device, time.time() - t))

    def predict(self, frame):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1])).to(self.device)
            x = x.permute(2, 0, 1).unsqueeze(0).float().div(255.0)
            x = (x - self.mean) / self.std
            if self.half:
                x = x.half()
            return float(torch.sigmoid(self.model(x).float()).item())

    def _update(self, p):
        if p >= self.threshold:
            self._above += 1
            self._below = 0
        else:
            self._below += 1
            self._above = 0
        if not self.blocked and self._above >= STOP_VOTES:
            self.blocked = True
        elif self.blocked and self._below >= CLEAR_VOTES:
            self.blocked = False

    def _loop(self):
        times = []
        next_time = 0.0
        while self._running:
            wait = next_time - time.time()
            if wait > 0:
                time.sleep(wait)
            sample = self.get_sample()
            if sample is None or sample[1] == self._last_stamp:
                time.sleep(0.005)
                continue
            frame, stamp = sample
            self._last_stamp = stamp
            t0 = time.time()
            next_time = t0 + PERIOD
            try:
                p = self.predict(frame)
            except Exception as e:          # never take the robot down with the detector
                print("obstacle detector error:", e)
                time.sleep(0.2)
                continue
            now = time.time()
            self.infer_ms = 1000.0 * (now - t0)
            times.append(now)
            times = times[-20:]
            if len(times) > 1:
                self.rate_hz = (len(times) - 1) / (times[-1] - times[0])
            self.probability = p
            self.result_time = time.monotonic()
            self._update(p)

    def is_blocked(self):
        """True if the latest decision is BLOCKED, or the detector has stopped producing results."""
        if self.result_time is None:
            return False                    # not running yet: do not block line following
        if time.monotonic() - self.result_time > MAX_AGE:
            return True
        return self.blocked

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None
