"""Train the steering network (v22) on frames from tools/gen_nn_data.py.

    python tools/train_nn.py --train /tmp/nn/train.npz --val /tmp/nn/val.npz --out robot/steer_net.pth

The model class lives in steer_net.py (also copied to the robot), so the robot and the simulator load
exactly the same network.
"""
import argparse, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from steer_net import SteerNet, LABEL_SCALE        # noqa: E402


def augment(x):
    """x: float tensor N,3,H,W in 0..1. Lighting changes the simulator's Look may not cover."""
    n = x.shape[0]
    gain = torch.empty(n, 3, 1, 1).uniform_(0.85, 1.15) * torch.empty(n, 1, 1, 1).uniform_(0.7, 1.3)
    bias = torch.empty(n, 1, 1, 1).uniform_(-0.08, 0.08)
    x = x * gain + bias
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1).uniform_(0.0, 0.04)
    return x.clamp(0, 1)


def to_input(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div_(255.0)


def evaluate(net, X, Y, C, bs=512):
    net.eval()
    errs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            p = net(to_input(X[i:i + bs]), torch.from_numpy(C[i:i + bs])) * LABEL_SCALE
            errs.append((p - torch.from_numpy(Y[i:i + bs])).abs().numpy())
    e = np.concatenate(errs)
    # mean error per aim point (mm, forward and left combined) and of the 120 mm point's direction (deg)
    per_point = np.hypot(e[:, 0::2], e[:, 1::2]).mean(axis=0)
    return per_point


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None, help="continue from these weights")
    a = ap.parse_args()
    torch.manual_seed(0)
    tr, va = np.load(a.train), np.load(a.val)
    X, Y, C = tr["X"], tr["Y"], tr["C"]
    Xv, Yv, Cv = va["X"], va["Y"], va["C"]
    Ct = torch.from_numpy(C)
    print("train", X.shape, "val", Xv.shape)
    net = SteerNet()
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(X) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    Yt = torch.from_numpy(Y) / LABEL_SCALE
    best = None
    for ep in range(a.epochs):
        net.train()
        perm = np.random.permutation(len(X))
        t0, tot = time.time(), 0.0
        for k in range(len(X) // a.bs):
            idx = perm[k * a.bs:(k + 1) * a.bs]
            x = augment(to_input(X[idx]))
            loss = F.smooth_l1_loss(net(x, Ct[idx]), Yt[idx], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        err = evaluate(net, Xv, Yv, Cv)
        jn = Cv > 0
        errj = evaluate(net, Xv[jn], Yv[jn], Cv[jn])
        print("epoch %d  loss %.4f  val error per aim point (mm): %s | with a turn command: %s  %.0f s"
              % (ep + 1, tot / (len(X) // a.bs), " ".join("%.0f" % v for v in err),
                 " ".join("%.0f" % v for v in errj), time.time() - t0), flush=True)
        if best is None or err.mean() < best:
            best = err.mean()
            torch.save(net.state_dict(), a.out)
    print("saved", a.out, "best mean val error %.1f mm" % best)


if __name__ == "__main__":
    main()
