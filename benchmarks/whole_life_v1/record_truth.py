"""What the movements of record_law.movements() really pay: 10 noiseless episodes from normal resets at the standard step. A LABELLED MEASUREMENT IN THE SIMULATOR, seen by no law.
usage (repo root): record_truth.py -> /var/tmp/record_knows/truth.npz: s (movement, episode, 1001, 17), act, pay, feet and other parts touching the ground after each step"""

import multiprocessing as mp
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # bodies and small policies on the host, as in pay_measure.py; no learning here
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
E = 10


def policy(file, want):
    """The arithmetic of the trainers' HostPolicy, for both layouts."""
    f = torch.load(file, map_location="cpu", weights_only=False)
    z = [(f["fixed_encoder"][f"zs{i}.weight"].numpy().T, f["fixed_encoder"][f"zs{i}.bias"].numpy()) for i in (1, 2, 3)]
    a = [(f["actor"][f"l{i}.weight"].numpy().T, f["actor"][f"l{i}.bias"].numpy()) for i in range(4)]
    angles, elu, scale = z[0][0].shape[0] == 25, lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0))), lambda x: x / np.maximum(np.abs(x).mean(-1, keepdims=True), 1e-8)
    want = np.zeros((E, 0), np.float32) if a[0][0].shape[0] == z[0][0].shape[0] else np.repeat(np.asarray(want, np.float32)[None], E, 0)

    def act(o):
        x = np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]] if angles else [o[:, :1], o[:, 2:], np.sin(o[:, 1:2]), np.cos(o[:, 1:2])], 1).astype(np.float32)
        c = elu(elu(x @ z[0][0] + z[0][1]) @ z[1][0] + z[1][1]) @ z[2][0] + z[2][1]
        c, h = scale(c), scale(np.concatenate([x, want], 1) @ a[0][0] + a[0][1])
        h = np.maximum(np.concatenate([h, c, want], 1) @ a[1][0] + a[1][1], 0)
        return np.tanh(np.maximum(h @ a[2][0] + a[2][1], 0) @ a[3][0] + a[3][1])

    return act


ENVS = []


def measure(job):
    torch.set_num_threads(1)
    name, (_, file, want) = job
    if not os.path.exists(file):
        return name, None
    if not ENVS:
        ENVS.extend(gym.make("HalfCheetah-v4") for _ in range(E))
    act, o = policy(file, want), np.stack([e.reset(seed=9000 + i)[0] for i, e in enumerate(ENVS)])
    model = ENVS[0].unwrapped.model
    foot = np.array([model.geom(g).name in ("bfoot", "ffoot") for g in range(model.ngeom)])
    s, acts, pay, touch = [o.copy()], [], [], []
    for _ in range(1000):
        a = act(o)
        down = np.zeros((E, 2), np.int8)
        r = np.zeros(E)
        for i, e in enumerate(ENVS):
            o[i], r[i], *_ = e.step(a[i])
            d = e.unwrapped.data
            parts = {g for c in d.contact[: d.ncon] for g in (c.geom1, c.geom2)} - {0}
            down[i] = sum(foot[g] for g in parts), sum(not foot[g] for g in parts)
        s.append(o.copy()), acts.append(a), pay.append(r), touch.append(down)
    return name, (np.stack(s, 1).astype(np.float32), np.stack(acts, 1).astype(np.float32), np.stack(pay, 1).astype(np.float32), np.stack(touch, 1))


def main():
    from record_law import OUT, movements

    jobs = [(n, m) for n, m in movements().items()]
    with mp.Pool(int(os.environ.get("WORKERS", 8))) as pool:
        got = [x for x in pool.imap(measure, jobs) if x[1] is not None or print("no file:", x[0])]
    names, parts = [n for n, _ in got], list(zip(*(x for _, x in got)))
    s, act, pay, touch = map(np.stack, parts)
    os.makedirs(OUT, exist_ok=True)
    np.savez(OUT + "truth.npz", names=names, family=[dict(jobs)[n][0] for n in names], s=s, act=act, pay=pay, touch=touch)
    turns = (s[:, :, -1, 1] - s[:, :, 0, 1]).mean(1) / (2 * np.pi)
    for k, n in enumerate(names):
        print(f"{n:16s} pay per step {pay[k].mean():6.2f} (first 300: {pay[k][:, :300].mean():6.2f}; sd over episodes {pay[k].mean(1).std():.2f})  turns {turns[k]:6.1f}  feet {touch[k][..., 0].mean():.2f} others {touch[k][..., 1].mean():.2f}")


if __name__ == "__main__":
    main()
