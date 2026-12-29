"""A measurement: does the slope through the landing serve a life that already runs? Learner of one_life_landing_v1, started from saved lives.

A saved life is taken up at a checkpoint with its tape, critic, actor, average pay and norms; Adam starts anew. ``landing`` = 1: the actor climbs the worth of where the act
lands, 0: q's own slope, between: that share of each. Copies of one life differ in nothing else: same starts, act noise and batches. The body net is new in every copy and is
first taught the tape by ``body_updates`` steps. Told apart by this: a bad start (landing loses only from birth) and a bad climb (it loses here too).

Guesses fixed before running (lead, 28 Dec), 20 episodes from episode 39 of windows_v3 w1_g1_n0..3 and w8_g1_n0..3: landing earns more over episodes 5 to 19 than its twin
in 6 of the 8 lives (55%), and the stuck one (w8 n3) is not freed by it (75%).
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import one_life_landing_v1 as landing_v1
from cleanrl import one_life_neural_v5_lives as base


@dataclass
class Args(landing_v1.Args):
    exp_name: str = "one_life_landing_fork_v1"
    save_dir: str = "/var/tmp/oab/lead/one_life_landing_fork_v1"
    total_timesteps: int = 60000
    """length of the whole life, the saved part counted"""
    landing: float = 1.0
    origin: str = ""
    """folder of the saved life"""
    origin_ep: int = 39
    body_updates: int = 5000


class Agent(landing_v1.Agent):
    def __init__(self, variants, *rest, **kinds):
        self.share = torch.tensor([[v.landing] for v in variants], device="cuda")
        super().__init__(variants, *rest, **kinds)

    def actor_loss(self, s, e):
        x = self.norm(s)
        u = self.rule(x, e, learn=True)
        own = self.worth(torch.cat([x, u], -1))[..., 0]
        y = self.body(torch.cat([x, u], -1)) * self.y_std[:, None] + self.y_mean[:, None]
        landed = self.norm(s + y[..., :-1])
        e = e.roll(1, 1)
        later = sum(self.worth(torch.cat([landed, self.rule(landed, z)], -1))[..., 0] for z in (e, -e)) / 2
        return -(self.share * (y[..., -1] + self.hyper["gamma"] * later) + (1 - self.share) * own).mean(1)

    @torch.no_grad()
    def take_up(self, stats):
        """The saved lives as they stood. Returns the rows lived and the norms."""
        rows, steps = [], []
        for d, v in enumerate(self.variants):
            kept = torch.load(f"{v.origin}/ckpt_ep{v.origin_ep:02d}.pt", map_location="cpu", weights_only=False)
            life = torch.load(f"{v.origin}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
            n = kept["step"]
            S, A, R, Sn = (life[k][:n].float() for k in ("S", "A", "R", "Sn"))
            rows.append(torch.cat([S, A, Sn, Sn - S, R.view(-1, 1)], 1))
            steps.append(n)
            for net, name in zip(self.modules[d], ("worth", "actor")):
                net.load_state_dict(kept[name])
            self.rho[d] = kept["rho"]
        assert len({*steps}) == 1 and steps[0] % base.CHUNK == 0
        n, rows = steps[0], torch.stack(rows)
        self.life[:, :n] = rows.to(self.life.device)
        self.worth.sync(), self.actor.sync()
        O, A = self.columns[:2]
        seen = torch.cat([rows[..., :O], rows[..., -(O + 1) :]], -1).numpy()
        for t in range(n):
            norms = stats.update(seen[:, t])
        s_mean, s_std, y_mean, y_std = (x[:, None] for x in torch.from_numpy(norms.astype(np.float32)).to(self.life.device).split([O, O, O + 1, O + 1], 1))
        rng = torch.Generator(device=self.life.device).manual_seed(7)
        for _ in range(self.args.body_updates):
            at = torch.randint(n, (self.body.batch,), device=self.life.device, generator=rng)
            s, a, _, y = self.life[:, at].split(self.columns, -1)
            sa = torch.cat([((s - s_mean) / s_std).clamp(-10.0, 10.0), a], -1)
            with torch.enable_grad():
                dy = self.body_step(sa, (y - y_mean) / y_std)
            self.body.adam(dy, 0)
        self.turn_count = n
        return n, s_mean[:, 0], s_std[:, 0]

    @torch.no_grad()
    def first(self, obs, mean, std):
        s = torch.from_numpy(obs.astype(np.float32)).to(self.life.device)
        z = torch.randn(self.A, device=s.device, generator=torch.Generator(device=s.device).manual_seed(3))
        return torch.stack([(actor(s[d][None], mean[d], std[d])[0] + v.act_std * z).clamp(-1, 1) for d, (v, (_, actor)) in enumerate(zip(self.variants, self.modules))]).cpu().numpy()


def main():
    variants = base.expand(tyro.cli(Args))
    base.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    D, T, t0 = len(variants), variants[0].total_timesteps, time.perf_counter()
    env = base.make_mujoco_vector_env(variants[0].env_id, D, num_threads=D, copy=False)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    agent, stats, timer = Agent(variants, O, A, torch.device("cuda")), base.RunningStats(D, O), base.PhaseTimer()
    records = [base.Record(agent, d, t0, f"{v.exp_name} | ") for d, v in enumerate(variants)]
    n, mean, std = agent.take_up(stats)
    print(f"== {D} lives taken up at turn {n}, after {time.perf_counter() - t0:.1f}s ==", flush=True)
    obs = env.reset(seed=[v.seed + 1000 for v in variants])[0].copy()
    acts = agent.first(obs, mean, std)
    ret, length, at_limit = np.zeros(D), 0, np.zeros(D, dtype=int)
    for t in range(n + 1, T + 1):
        with timer.span("env", use_cuda=False):
            here, pay, _, ended, info = env.step(acts)
            done = bool(ended[0])
            after = np.stack(info["final_observation"]) if done else here
        y = np.concatenate([after - obs, pay[:, None]], 1).astype(np.float32)
        at_limit += np.count_nonzero(np.abs(acts) >= 0.999, axis=1)
        agent.learn(np.concatenate([obs, acts, after, y], 1), here, stats.update(np.concatenate([obs, y], 1)))
        obs = here.copy()
        with timer.span("update", use_cuda=False):
            acts = agent.act()
        ret += pay
        length += 1
        if done:
            sums, timing = agent.sums.cpu().numpy(), timer.summary()
            agent.sums.zero_()
            for d, record in enumerate(records):
                record.episode(t, float(ret[d]), length, sums[d], at_limit[d], timing)
            timer.reset()
            ret[:], length, at_limit[:] = 0.0, 0, 0
    for record in records:
        record.close()
    env.close()


if __name__ == "__main__":
    main()
