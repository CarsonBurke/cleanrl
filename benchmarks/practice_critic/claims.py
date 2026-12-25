"""What every want's critic claims it can reach, at each saved checkpoint of a practice life, next to what the want really reaches. See RESULTS.md.

usage (repo root): python benchmarks/practice_critic/claims.py OUT_DIR LIFE STEP [STEP ...]
       python benchmarks/practice_critic/claims.py OUT_DIR fit CHECKPOINT ...   (refit.py, or a relived life; states beside it)
"""

import glob
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, ".")
torch.set_num_threads(1)
from cleanrl.td7.selves import td7_practice_value_v7 as trainer  # noqa: E402

COORDS, WANTS, GAMMA = 17, 34, 0.99
POOL, EDGE, EPISODES, AFTER = 2000, 0.05, 24, 400
BARE = np.stack([np.eye(18, dtype=np.float32)[0]] + [(1 if k < COORDS else -1) * np.eye(18, dtype=np.float32)[1 + k % COORDS] for k in range(WANTS)])  # pay, then the wants


def random_phase(seed=1, episodes=26):
    """Lives the random phase again, which only the seed decides: each coordinate's range, and how free it looked."""
    env, belief = gym.make("HalfCheetah-v4"), trainer.PracticeBelief(COORDS, seed)
    env.action_space.seed(seed)
    env.reset(seed=seed)
    for _ in range(episodes):
        for _ in range(1000):
            raw, reward, *_ = env.step(env.action_space.sample())
            belief.random_step(raw, float(reward))
        belief.random_episode_end()
        env.reset()
    return belief.reach, belief.free


class Selves:
    """A saved agent: acts, and predicts discounted change (raw units) of all coordinates for any want."""

    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.sense = trainer.make_sense(saved.get("positions", range(8)))
        dim = saved["fixed_encoder"]["zs1.weight"].shape[1]
        self.encoder, self.actor = trainer.Encoder(dim, 6), trainer.Actor(dim, 6, 18, state_dependent=True)
        self.critic = trainer.TwinCritic(dim, 6, 18)
        self.encoder.load_state_dict(saved["fixed_encoder"])
        self.actor.load_state_dict(saved["actor"])
        self.critic.load_state_dict(saved["critic"])
        self.scale = saved["change_scale"].cpu().numpy()
        self.act = trainer.HostPolicy(self.encoder, self.actor)
        self.act.refresh()

    @torch.no_grad()
    def psi(self, raw, want):
        """(states, 2 critics, 18) under the self ``want`` from each state on, in the critic's units."""
        state, want = torch.from_numpy(self.sense(raw)), torch.from_numpy(np.repeat(want[None], len(raw), 0))
        zs = self.encoder.zs(state)
        action, _ = self.actor(state, zs, want)
        return self.critic(state, action, self.encoder.zsa(zs, action), zs, want).numpy()


def lived_states(selves, share, seed):
    """States of 25 fresh episodes of noisy acting with the life's mixture of wants."""
    rng, envs = np.random.default_rng(seed), [gym.make("HalfCheetah-v4").unwrapped for _ in range(25)]
    raw = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)])
    want, seen = np.stack([trainer.draw_want(rng, COORDS, True, share)[0] for _ in envs]), []
    for _ in range(1000):
        seen.append(raw.copy())
        for i in np.flatnonzero(rng.random(25) < 1 - GAMMA):
            want[i] = trainer.draw_want(rng, COORDS, True, share)[0]
        mean, log_std = selves.act(selves.sense(raw), want)
        action = np.clip(mean + np.exp(log_std) * rng.standard_normal(mean.shape), -1, 1)
        for i, env in enumerate(envs):
            raw[i] = env.step(action[i])[0]
    seen = np.concatenate(seen)
    seen = seen[np.isfinite(seen).all(1)]
    return seen[rng.permutation(len(seen))[:POOL]]


def predict(selves, raw, edge=False):
    """claims[want, critic, states] of the change along each want under its own self, and the same under the pay self, in raw units."""
    sign, coord = np.where(np.arange(WANTS) < COORDS, 1, -1), np.arange(WANTS) % COORDS
    pay = selves.psi(raw, BARE[0])[..., 1:] / selves.scale
    own = np.stack([selves.psi(raw, BARE[1 + k])[..., 1 + coord[k]] / selves.scale[coord[k]] * sign[k] for k in range(WANTS)])
    base = np.stack([pay[..., coord[k]] * sign[k] for k in range(WANTS)])
    out = dict(claim=own.mean(1), base=base.mean(1), twin=np.abs(own[:, :, 0] - own[:, :, 1]).mean(1))
    if edge:
        rows = [np.argsort(-sign[k] * raw[:, coord[k]])[: int(EDGE * len(raw))] for k in range(WANTS)]
        out["edge"] = np.stack([own[k][rows[k]].mean() for k in range(WANTS)])
    return out


def follow(selves, group, switch, envs, breaks, seed):
    """Lockstep episodes: the pay self until the drawn step, then self g of ``group`` without noise. Discounted and plain change of every coordinate."""
    n = len(group) * EPISODES
    self_of, episode = np.repeat(group, EPISODES), np.tile(np.arange(EPISODES), len(group))
    raw = np.stack([env.reset(seed=seed + 1 + int(e))[0] for env, e in zip(envs, episode)])
    for watch in breaks[:n]:
        watch.reset()
    felt, net, alive, start = np.zeros((n, COORDS)), np.zeros((n, COORDS)), np.ones(n, bool), np.zeros((n, COORDS))
    for t in range(500 + AFTER):
        after = t - switch[episode]
        going = np.flatnonzero(alive & (after < AFTER))
        if not len(going):
            break
        start[after == 0] = raw[after == 0]
        want = BARE[np.where(after >= 0, self_of, 0)]
        action, _ = selves.act(selves.sense(raw[going]), want[going])
        for i, a in zip(going, action):
            new = envs[i].step(a)[0]
            if breaks[i].step(a):
                alive[i] = False
                continue
            if after[i] >= 0:
                felt[i] += GAMMA ** after[i] * (new - raw[i])
                net[i] += new - raw[i]
            raw[i] = new
    shape = (len(group), EPISODES, COORDS)
    return felt.reshape(shape), net.reshape(shape), alive.reshape(shape[:2]), start[:EPISODES]


def truth(selves, seed, chunk=5):
    """What each want really reaches in fresh episodes, less what the pay self does in the same ones."""
    switch = np.random.default_rng(seed).integers(50, 501, EPISODES)
    envs = [gym.make("HalfCheetah-v4").unwrapped for _ in range(chunk * EPISODES)]
    breaks = [trainer.Breaks(env) for env in envs]
    parts = [follow(selves, np.arange(1 + WANTS)[c : c + chunk], switch, envs, breaks, seed) for c in range(0, 1 + WANTS, chunk)]
    felt, net, alive = (np.concatenate([p[j] for p in parts]) for j in range(3))
    sign, coord = np.where(np.arange(WANTS) < COORDS, 1, -1), np.arange(WANTS) % COORDS

    def along(x, less):
        return np.stack([sign[k] * (x[1 + k, :, coord[k]] - less * x[0, :, coord[k]]) for k in range(WANTS)])

    return dict(true_gap=along(felt, 1), true_claim=along(felt, 0), true_net=along(net, 1), true_net_own=along(net, 0), broke=1 - alive.mean(1)), parts[0][3]


def main():
    out, life, items = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    reach, free = random_phase()
    folder = None if life == "fit" else glob.glob(f"runs/HalfCheetah-v4__td7_{life}__1__*")[0]
    if folder:
        sweep = json.loads(open(f"{folder}/selves.jsonl").readline())
        i = sweep["names"].index("pay")
        ratios = [2 * np.pi * sweep["turns"][2 + 2 * k] / sweep["own_change"][k] for k in (1,) if abs(sweep["own_change"][k]) > 0.3]
        print(f"{life}: range of pitch in the random phase {reach[1]:.4f}, implied by the run's own log {ratios}, row of pay {i}", flush=True)
        plan = [json.loads(line) for line in open(f"{folder}/plan.jsonl")]
    for item in items:
        if folder:
            step = int(item)
            selves = Selves(f"{folder}/pay_{step}.cleanrl_model")
            before = [p["share"] for p in plan if p["step"] <= step]
            share = np.array(before[-1] if before else free, float)
            share /= share.sum()
            raw, name = lived_states(selves, share, 10 * step + 1), f"{life}_{step}"
        else:
            selves, share, name = Selves(item), np.full(WANTS, 1 / WANTS), Path(item).stem
            raw = np.load(Path(item).with_suffix(".states.npy"))
        measured, start = truth(selves, 777000)
        at_switch = predict(selves, start.astype(np.float64))
        r = reach[np.arange(WANTS) % COORDS]
        scale = selves.scale[np.arange(WANTS) % COORDS]
        pool = predict(selves, raw, edge=True)
        np.savez(out / f"{name}.npz", reach=r, scale=scale, free=free, share=share, start=start, **{f"pool_{k}": v for k, v in pool.items()},
                 **{f"switch_{k}": v for k, v in at_switch.items()}, **measured)
        gap = (pool["claim"] - pool["base"]).mean(1) / r
        print(f"{name}: saved, all finite {np.isfinite(gap).all()}, broken episodes {measured['broke'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
