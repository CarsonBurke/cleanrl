"""What eight selves of saved networks really do, what their critics claim, and signs of trouble in the networks. See RESULTS.md.

usage (repo root): python benchmarks/practice_updates/measure.py FILE.pt ... -> FILE.npz
"""

import multiprocessing as mp
import os
import sys

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [".", "benchmarks/practice_critic"]
from claims import GAMMA, Selves, trainer  # noqa: E402

torch.set_num_threads(1)
LIFE = "/var/tmp/infogain/own/"
NAMES = ("pay", "+1", "-1", "+0", "-0", "+8", "+4", "+1@45")
COORD, SIGN = np.array([0, 1, 1, 0, 0, 8, 4, 1]), np.array([0, 1, -1, 1, -1, 1, 1, 1])
SELF = np.zeros((len(NAMES), 18), np.float32)
SELF[0, 0] = 1
for row, (c, s) in enumerate(zip(COORD, SIGN)):
    SELF[row, 1 + c] = s
SELF[7] = np.sqrt(0.5) * (np.eye(18)[0] + np.eye(18)[2])
EPISODES, AFTER, RESETS = 24, 400, 8


def run(selves, seeds, switch, steps, stop_breaks):
    """All selves on the same resets: the pay self until ``switch``, then the self for ``steps``. Per (self, episode) pay and change, discounted and plain; states and actions after the switch."""
    n, m = len(NAMES) * len(seeds), len(seeds)
    self_of, episode = np.repeat(np.arange(len(NAMES)), m), np.tile(np.arange(m), len(NAMES))
    envs = [gym.make("HalfCheetah-v4").unwrapped for _ in range(n)]
    breaks = [trainer.Breaks(env) for env in envs]
    raw = np.stack([env.reset(seed=int(seeds[e]))[0] for env, e in zip(envs, episode)])
    [watch.reset() for watch in breaks]
    felt, net, alive, start, broke = np.zeros((n, 18)), np.zeros((n, 18)), np.ones(n, bool), raw.copy(), np.zeros(n, bool)
    seen = []
    for t in range(int(max(switch)) + steps):
        after = t - switch[episode]
        going = np.flatnonzero(alive & (after < steps))
        start[after == 0] = raw[after == 0]
        want = SELF[np.where(after >= 0, self_of, 0)]
        action, _ = selves.act(selves.sense(raw[going]), want[going])
        for i, a in zip(going, action):
            new, reward, *_ = envs[i].step(a)
            if breaks[i].step(a):
                broke[i] = True
                if stop_breaks:
                    alive[i] = False
                    continue
            if after[i] >= 0:
                step = np.r_[reward, new - raw[i]]
                felt[i] += GAMMA ** after[i] * step
                net[i] += step
                if after[i] % 40 == 20:
                    seen.append(np.r_[self_of[i], raw[i], a])
            raw[i] = new
    shape = (len(NAMES), m)
    return felt.reshape(*shape, 18), net.reshape(*shape, 18), broke.reshape(shape), start[:m], np.array(seen, np.float32)


def layers(selves, raw, want):
    """Outputs of every hidden layer, by name, for the self ``want`` in the states ``raw``."""
    out, e, a, c = {}, selves.encoder, selves.actor, selves.critic
    s, w = torch.from_numpy(selves.sense(raw)), torch.from_numpy(np.repeat(want[None], len(raw), 0))
    zs, n = e.zs(s), len(raw)
    h = torch.cat([trainer.avg_l1_norm(a.l0(torch.cat([s, w], 1))), zs, w], 1)
    out["actor 1"] = F.relu(a.l1(h))
    out["actor 2"] = F.relu(a.l2(out["actor 1"]))
    act = torch.tanh(a.l3(out["actor 2"]))
    h = trainer.avg_l1_norm(c.q0(torch.cat([s, act, w], 1)).view(n, 2, 256)).transpose(0, 1)
    h = F.elu(c.q1(torch.cat([h, torch.cat([e.zsa(zs, act), zs, w], 1).expand(2, n, -1)], 2)))
    out["critic 1"] = h
    out["critic 2"] = F.elu(c.q2(h))
    return {k: (v if v.dim() == 3 else v[None]) for k, v in out.items()}


def dormant(h):
    """Share of units whose output varies less than 2.5% of the layer's average unit."""
    sd = h.std(1)
    return (sd < 0.025 * sd.mean(1, keepdim=True)).float().mean().item()


def rank(h):
    """How many directions hold 99% of the singular values (mean over the twins)."""
    s = torch.linalg.svdvals(h - h.mean(1, keepdim=True))
    return ((s.cumsum(1) / s.sum(1, keepdim=True)) < 0.99).sum(1).float().add(1).mean().item()


class Lived:
    """Distance of states and actions to what the learner had lived."""

    def __init__(self, rows, episode):
        self.mean, self.sd = rows[:, :25].mean(0), rows[:, :25].std(0) + 1e-6
        self.s, self.a, self.episode = torch.from_numpy((rows[:, :25] - self.mean) / self.sd), torch.from_numpy(rows[:, 25:31]), torch.from_numpy(episode)

    def __call__(self, state, action, own=None):
        d = torch.cdist(torch.from_numpy((state - self.mean) / self.sd), self.s)
        if own is not None:
            d[torch.from_numpy(own)[:, None] == self.episode[None]] = torch.inf
        near, at = d.topk(10, largest=False)
        gap = (self.a[at] - torch.from_numpy(action)[:, None]).square().mean(2).sqrt()
        return near.mean(1).numpy(), gap.min(1).values.numpy()


def data_of(path):
    """What was in the replay of the learner behind ``path``, with the episode of each row."""
    from learn import KEEP, recorded, without

    rows = torch.load(LIFE + "fork.pt", map_location="cpu", weights_only=False, mmap=True)["storage"].numpy()
    arm, seed, _ = os.path.basename(path)[:-3].split("_")
    if "turns" in arm or "other" in arm:
        from turns import kept_by

        return rows[kept_by(rows, arm)], np.flatnonzero(kept_by(rows, arm)) // 1000
    kept = np.arange(len(rows)) < {"50k": 50000, "75k": 75000}.get(arm, len(rows))
    if KEEP.get(arm, 1.0) < 1:
        wants, stretch, _ = recorded()
        kept &= ~without(wants, stretch, KEEP[arm], int(seed))
    return rows[kept], np.flatnonzero(kept) // 1000


@torch.no_grad()
def measure(path):
    selves, reach = Selves(path), np.load(LIFE + "reach.npy")
    switch = np.random.default_rng(777000).integers(50, 501, EPISODES)
    felt, net, broke, start, seen = run(selves, 777001 + np.arange(EPISODES), switch, AFTER, True)
    n_felt, n_net, n_broke, *_ = run(selves, 9000 + np.arange(RESETS), np.zeros(RESETS, int), 1000, False)
    scale = np.r_[1, selves.scale]
    psi = np.stack([selves.psi(start.astype(np.float64), w) for w in SELF]) / scale  # self, episode, twin, feature
    rows, episode = data_of(path)
    lived = Lived(rows, episode)
    pick = np.random.default_rng(1).permutation(np.flatnonzero(episode >= episode.max() - 9))[:400]
    normal = lived(rows[pick, :25], rows[pick, 25:31], episode[pick])
    apart = [lived(selves.sense(x[:, 1:18].astype(np.float64)), x[:, 18:24]) for x in (seen[seen[:, 0] == k] for k in range(len(NAMES)))]
    full = torch.load(LIFE + "fork.pt", map_location="cpu", weights_only=False, mmap=True)["storage"].numpy()
    fixed = full[np.random.default_rng(2).permutation(50000)[:2000], :25].astype(np.float64)
    fixed = np.concatenate([np.arctan2(fixed[:, :8], fixed[:, 8:16]), fixed[:, 16:]], 1)
    signs = {f"{name} | {layer}": (dormant(h), rank(h)) for name in ("pay", "+1") for layer, h in layers(selves, fixed, SELF[NAMES.index(name)]).items()}
    np.savez(path[:-3] + ".npz", names=NAMES, reach=reach, scale=scale, felt=felt, net=net, broke=broke, n_felt=n_felt, n_net=n_net, n_broke=n_broke, psi=psi,
             state_far=[a[0].mean() / normal[0].mean() for a in apart], action_far=[a[1].mean() / normal[1].mean() for a in apart],
             sign_names=list(signs), signs=list(signs.values()))
    print(os.path.basename(path), "forward pitch M %.2f N %.1f, pay self %.0f" % (net[1, :, 2].mean() / reach[1], n_net[1, :, 2].mean() / reach[1], n_net[0, :, 0].mean()), flush=True)


if __name__ == "__main__":
    todo = [item for item in sys.argv[1:] if not os.path.exists(item[:-3] + ".npz")]
    with mp.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:  # a fresh process per file: the simulators of the last one are not returned
        pool.map(measure, todo, chunksize=1)
