"""What wants would a life draw from its own long-run spread? On recorded steps, at 25k, 50k and 100k acts. No learning.

x: an act's pay and 17 changes, each over its own one-act size (pay's sd, a change's rms: the critic's units). S: an episode's sum of x, T its acts.
  whole    w ~ N(0, sum S S' / sum T) over pay and changes. Longest stretch there is against the shortest; no length chosen
  800/100  w ~ N(0, C(800) / 8) in units where C(100) has diagonal 1
  own      as whole, with units in which all of one act's spread C1 (not only its diagonal) is 1: w ~ N(0, C1^-1 (sum S S' / sum T) C1^-1), the same in any basis
  beside   w = (1, m), m ~ N(0, whole of the changes alone): pay is always wanted, how much a lasting change is wanted besides is drawn
  beside*  the same, m from own of the changes alone
  apart*   that m as a bare want, no pay
w and -w are equally likely in the first three; the sign is turned so that pay is not unwanted. Shares: angle of w to the axis named, in the critic's units.
rolls: draws under which rolling (0.3 rad an act, earning nothing) is worth more than what the last five episodes earned: forward, backward.
"""
import glob

import numpy as np
import torch

N = 200000
rng = np.random.default_rng(1)


def summed(E, m):
    o, n = np.zeros((18, 18)), 0
    for e in E:
        c = np.concatenate([np.zeros((1, 18)), e.cumsum(0)])
        d = c[m:] - c[:-m]
        o, n = o + d.T @ d, n + len(d)
    return o / max(n, 1)


def draw(G):
    val, vec = np.linalg.eigh(G)
    return rng.standard_normal((N, len(G))) @ (vec * np.sqrt(val.clip(0))).T


def own(C1, CT):
    """Covariance of w in x's coordinates when both are measured in units of C1."""
    inv = np.linalg.inv(C1)
    return inv @ CT @ inv


def say(name, w, turn, run):
    w = w * np.where(w[:, :1] < 0, -1, 1)
    u = w / np.linalg.norm(w, axis=1, keepdims=True)
    m = u[:, 1:] / np.linalg.norm(u[:, 1:], axis=1, keepdims=True)
    near = lambda c, deg: (c > np.cos(np.radians(deg))).mean()
    drive = w[:, 2:3] * turn
    rolls = [(sign * drive[:, 0] > w[:, 0] * run).mean() for sign in (1, -1)]
    print(f"    {name:8} rolls {rolls[0]:.2f} {rolls[1]:.2f} | pay<22 {near(u[:, 0], 22.5):.2f} pay<45 {near(u[:, 0], 45):.2f} | +pitch<45 {near(u[:, 2], 45):.2f} <22 {near(u[:, 2], 22.5):.2f} | "
          f"-pitch<45 {near(-u[:, 2], 45):.2f} <22 {near(-u[:, 2], 22.5):.2f} | movement part within 22 of an end of pitch {near(np.abs(m[:, 1]), 22.5):.2f}")


def life(name, y, episode, at=(25000, 50000, 100000)):
    print(name)
    for n in at:
        x, e = y[:n], episode[:n]
        size = np.r_[x[:, 0].std(), np.sqrt((x[:, 1:] ** 2).mean(0))]
        E = [part / size for part in np.split(x, np.flatnonzero(np.diff(e)) + 1)]
        S = np.stack([part.sum(0) for part in E])
        G = S.T @ S / len(x)
        d = np.sqrt(np.diag(G))
        order = np.argsort(-d[1:])[:3]
        C1 = x.T @ x / len(x) / np.outer(size, size)
        turn, run = 0.3 / size[2], x[-5000:, 0].mean() / size[0]
        print(f"  condition of C1 {np.linalg.cond(C1[1:, 1:]):.0f}, a rolling act {turn:.2f}, a running act {run:.2f}")
        print(f"  {n // 1000}k acts, {len(E)} episodes; size of a draw: pay {d[0]:.1f}, " + ", ".join(f"change {j} {d[1 + j]:.2f}" for j in order))
        say("whole", draw(G), turn, run)
        say("own", draw(own(C1, G)), turn, run)
        long = [part[100:] for part in E if len(part) == 1000]
        A, B = summed(long, 800), summed(long, 100)
        unit = np.sqrt(np.diag(B))
        w = draw(A / 8 / np.outer(unit, unit))
        say("800/100", w, turn, run)
        say("beside", np.c_[np.ones(N), draw(G[1:, 1:])], turn, run)
        M = own(C1[1:, 1:], G[1:, 1:])
        m = draw(M)
        print(f"    own of the changes, size of a draw: pitch {M[1, 1] ** .5:.2f}, all {np.trace(M) ** .5:.2f}, spread {np.linalg.eigvals(np.linalg.solve(C1[1:, 1:], G[1:, 1:])).real[np.argsort(-np.linalg.eigvals(np.linalg.solve(C1[1:, 1:], G[1:, 1:])).real)][:3].round(3)}")
        say("beside*", np.c_[np.ones(N), m], turn, run)
        say("apart*", np.c_[np.zeros(N), m], turn, run)


for f in sorted(glob.glob("runs/HalfCheetah-v4__whole_life_rec_v1_*__1__1798243425")):
    name = f.split("rec_v1_")[1][:12]
    if name[:3] in ("con", "pra") and "302" not in name:
        s = np.load(f + "/steps.npy", mmap_mode="r")[:100000]
        life(name, np.c_[s["pay"], s["change"]].astype(np.float64), np.asarray(s["episode"]), (25000, 50000, 100000) if "301" in name or "practice" in name else (100000,))
b1 = torch.load("/var/tmp/infogain/pay/start_b1.full", map_location="cpu", weights_only=False)
b1 = b1["storage"] if isinstance(b1, dict) else b1
b1 = b1[:100000].double().numpy()
done = np.zeros(len(b1), int)
start = 0
for i in range(len(b1)):  # episodes of 1000 acts unless broken
    done[i] = start
    if i - start == 999 or b1[i, -1] == 0:
        start = i + 1
life("b1, v11's own practice", np.c_[b1[:, -2], b1[:, -19:-2]], done)
