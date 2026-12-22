"""Does a V55 genome learn from its draws, or replay an inherited weight trajectory?

All interventions run as lanes of one batch on matched starts and noise streams.
flip/peer/hide change only the draw traces the writer reads, never the actions.
"""
from contextlib import closing
from pathlib import Path
import json

import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import TASKS, Lifetimes
from cleanrl.weight_belief.evolved_writer_mixed_v55 import ACTING, Args, GaussianPopulation, factory

N = 32
MODES = ("live", "erase", "donor", "carry_mean", "carry_sigma", "freeze_mean", "freeze_sigma",
         "hide", "flip", "peer", "zero_reward")


def lanes(*names):
    mask = torch.zeros(len(MODES)*N, dtype=torch.bool, device="cuda")
    for name in names:
        k = MODES.index(name)
        mask[k*N:(k+1)*N] = True
    return mask


class Probe(GaussianPopulation):
    def __init__(self, n, **kwargs):
        super().__init__(n, **kwargs)
        self.peers = (torch.arange(n, device="cuda").view(-1, N).roll(1, 1)).flatten()
        self.acting = torch.tensor(ACTING, device="cuda")
        self.sums = self.w.new_zeros(n, 8)
        m = {k: lanes(k) for k in MODES}
        self.m = m
        self.gain = (1. - m["hide"].float() - 2*m["flip"].float()).view(-1, 1, 1)
        self.hold_mean = m["freeze_mean"].view(-1, 1, 1)
        self.hold_rho = m["freeze_sigma"].view(-1, 1, 1)
        self.fields = ("w", "rho", "previous", "counter", "draw", "reward_state", "stats")

    def reset(self, genomes):
        super().reset(genomes)
        keys = np.random.default_rng(55).integers(2**62, size=N)
        self.counter.copy_(torch.as_tensor(keys, device="cuda").repeat(len(self.w)//N))
        self.sums.zero_()

    def boundary(self):
        super().boundary()
        if self.episode < 2:    # nothing has been acquired before the first episode
            return
        m = {k: v.view(-1, 1, 1) for k, v in self.m.items()}
        w, rho, state = self.w[self.peers], self.rho[self.peers], self.reward_state[self.peers]
        self.w.copy_(torch.where(m["donor"], w, torch.where(m["erase"] | m["carry_sigma"], self.initial, self.w)))
        self.rho.copy_(torch.where(m["donor"], rho, torch.where(m["erase"] | m["carry_mean"], self.initial_rho, self.rho)))
        self.reward_state.copy_(torch.where(m["donor"][:, 0], state,
                                torch.where(m["erase"][:, 0], 0., self.reward_state)))

    def step(self, x):
        x = x.clone()
        x[:, 17] = torch.where(self.m["zero_reward"], 0., x[:, 17])
        old = {k: getattr(self, k).clone() for k in self.fields}
        true = self.trace.clone()
        total, weight, valid = old["reward_state"].unbind(1)
        surprise = torch.where((valid > 0) & (weight > 0), x[:, 17]-total/weight.clamp_min(1e-12), 0.)
        # Counterfactual write from the same state without draw information.
        self.trace.zero_()
        super().step(x)
        mean0, rho0 = self.delta.flatten(1).clone(), self.rho.flatten(1).clone()
        for k, v in old.items():
            getattr(self, k).copy_(v)
        used = torch.where(self.m["peer"].view(-1, 1, 1), true[self.peers], true*self.gain)
        self.trace.copy_(used)
        out = super().step(x)
        on = self.enabled.view(-1, 1, 1)
        self.trace.add_(on*self.rates[:, :1, None]*(true-used))
        mean1, rho1 = self.delta.flatten(1), self.rho.flatten(1)
        for i, (total_write, part, score) in enumerate((
                (mean1, mean1-mean0, used[:, 0]), (rho1-old["rho"].flatten(1), rho1-rho0, used[:, 1]))):
            g = surprise[:, None]*score
            acting = total_write.view(-1, 44, 4).index_select(1, self.acting).flatten(1)
            stats = torch.stack((acting.square().sum(1), part.square().sum(1),
                                 (part*g).sum(1), g.square().sum(1)), 1)
            self.sums[:, 4*i:4*i+4].add_(on[:, 0]*stats)
        self.w.copy_(torch.where(self.hold_mean, old["w"], self.w))
        self.rho.copy_(torch.where(self.hold_rho, old["rho"], self.rho))
        return out


def paired(x):
    return round(float(x.mean()), 1), round(float(x.std(ddof=1)/len(x)**.5), 1)


def physics(runner, center, threads):
    p, out = runner.pop, {}
    bank = center.expand(len(p.w), -1)
    starts = np.random.default_rng(56).integers(2_000_000_000, 2_140_000_000, (5, N))
    for task in TASKS:
        for horizon in (148, 1000):
            with closing(make_mujoco_vector_env(task, len(p.w), num_threads=threads,
                                                max_episode_steps=1001, copy=False)) as env:
                scores, _ = runner.run(env, bank, np.tile(starts, len(MODES)), [horizon]*5)
            s = scores.reshape(5, len(MODES), N)
            move = (p.w-p.initial).flatten(1)[:N]
            a = p.sums[:N].sum(0).tolist()
            row = {"live": s[:, 0].mean(1).round(1).tolist(),
                   # Positive: the intervention costs return over episodes 2-5.
                   "live_minus": {k: paired((s[1:, 0]-s[1:, i]).mean(0)) for i, k in enumerate(MODES) if i},
                   "ep5": {k: round(float(s[-1, i].mean()), 1) for i, k in enumerate(MODES)},
                   "write_share_from_draws": a[1]/a[0], "write_vs_score_cos": a[2]/(a[1]*a[3])**.5,
                   "rho_share_from_draws": a[5]/a[4], "rho_vs_score_cos": a[6]/(a[5]*a[7])**.5,
                   "displacement_agreement": torch.cosine_similarity(move, move.roll(1, 0)).mean().item(),
                   "cos_birth": torch.cosine_similarity(p.w[:N].flatten(1), p.initial[:N].flatten(1)).mean().item(),
                   "sigma_ratio": (p.sigma()/torch.nn.functional.softplus(p.initial_rho[:, ACTING]).mean((1, 2)))[:N].mean().item()}
            out[f"{task}/{horizon}"] = row
            print(task, horizon, json.dumps(row), flush=True)
    return out


def bandit(center, options):
    """Reward one motor in a chosen direction, then read the retained mean policy."""
    reps, out = 64, {}
    n = 12*reps
    motor = torch.arange(6, device="cuda").repeat_interleave(reps).repeat(2)
    sign = torch.tensor([1., -1.], device="cuda").repeat_interleave(6*reps)
    rng = torch.Generator("cuda").manual_seed(7)
    probe = .3*torch.randn(64, 25, device="cuda", generator=rng)
    probe[:, 8:17] *= .3
    probe[:, 17:23], probe[:, 23], probe[:, 24] = 0, 1, 1
    for show in (True, False):
        p = GaussianPopulation(n, native=True, **options | {"show_draws": show})
        p.reset(center.expand(n, -1))
        rng.manual_seed(8)
        p.counter.copy_((torch.arange(6*reps, device="cuda") << 40).repeat(2))
        x = torch.zeros(n, 18, device="cuda")
        for _ in range(5):
            p.boundary()
            x[:, 17] = 0
            for t in range(149):
                x[:, :17] = .3*torch.randn(6*reps, 17, device="cuda", generator=rng).repeat(2, 1)
                a = p.step(x)["action"].gather(1, motor[:, None])[:, 0]
                x[:, 17] = 1+2*sign*a
        h = torch.einsum("bk,nkj->nbj", probe, p.w[:, :25]).tanh()
        mean = torch.einsum("nbk,njk->nbj", h, p.w[:, 32:38]).tanh().mean(1).gather(1, motor[:, None])[:, 0]
        gap = ((mean*sign).view(2, 6, reps).sum(0)/2).cpu().numpy()
        out["draws_shown" if show else "draws_hidden"] = {
            "toward_reward": [round(float(gap.mean()), 4), round(float(gap.mean(0).std(ddof=1)/reps**.5), 4)],
            "per_motor": gap.mean(1).round(3).tolist()}
    print("bandit", json.dumps(out), flush=True)
    return out


@torch.no_grad()
def main(run: Path, generation: int = 0, threads: int = 4):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    paths = {int(f.stem.split("_")[1]): f for f in run.glob("center_*.pt")}
    generation = generation or max(paths)
    saved = torch.load(paths[generation], weights_only=True)
    args = Args(**saved["args"])
    print(run.name, "generation", generation, flush=True)
    options = factory(args).keywords
    result = {"bandit": bandit(saved["center"], options)}
    runner = Lifetimes(len(MODES)*N, 1, native=True, population=lambda n, **kw: Probe(n, **options, **kw))
    result |= physics(runner, saved["center"], threads)
    (run/f"optimizer_probe_{generation}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    tyro.cli(main)
