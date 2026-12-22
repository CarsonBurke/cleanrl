"""Toy 5: learn the prior inside one lifetime so self-assessment is calibrated (DeepSea, conjugate per-cell beliefs).

Toy 3/diag showed the N(0,1) prior is misspecified (true rewards are ~0 except one treasure), which makes Phi wildly
optimistic. Each MDP here learns its own prior from its own data by empirical Bayes (marginal likelihood of per-cell
sample means, EM each episode):
  fixed      N(0, 1) per cell (toy 3)
  eb_gauss   N(0, tau^2), tau learned. Expected failure: tau -> ~0, unvisited cells look certain, exploration dies.
  eb_slab    spike-and-slab: w N(0, tau1^2) + (1-w) N(0, tau0^2), (w, tau0, tau1) learned. Can say "mostly nothing,
             occasionally big".
Practice: PSRL, or expected one-step improvement of Phi (toy 3's improvement agent) on the same beliefs, to see whether
miscalibration gets exploited by the improvement objective (it should prefer the noisiest, least-visited cells).
"""
import argparse
import json
import math
from pathlib import Path

import torch

import deepsea_final as ds

P = argparse.ArgumentParser()
P.add_argument("--L", type=int, default=12)
P.add_argument("--episodes", type=int, default=600)
P.add_argument("--checkpoints", type=int, nargs="+", default=[50, 100, 200, 400, 600])
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--trials", type=int, default=512)
P.add_argument("--candidates", type=int, default=8)
P.add_argument("--imagined", type=int, default=16)
P.add_argument("--priors", nargs="+", default=["fixed", "eb_gauss", "eb_slab"])
P.add_argument("--practices", nargs="+", default=["psrl", "improvement"])
P.add_argument("--commit-priors", nargs="+", default=["same"],
               help="prior used only for the commitment and Phi; 'same' = the practice prior (toy 5)")
P.add_argument("--repeats", type=int, nargs="+", default=[1],
               help="lookahead lengths m: score a candidate by (E[Phi after m imagined episodes of it] - Phi) / m")
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/deepsea_learned_prior.json")
ARGS, _ = P.parse_known_args()
DEV = "cuda"
LOG2PI = math.log(2 * math.pi)


class MixtureBeliefs:
    """Per-cell posterior under a two-component zero-mean Gaussian mixture prior (one component = plain Gaussian)."""

    def __init__(self, T, L, noise, kind):
        self.L = L
        self.kind, self.var_obs = kind, noise ** 2
        self.n = torch.zeros(T, L, L, 2, device=DEV)
        self.s = torch.zeros(T, L, L, 2, device=DEV)
        one = torch.ones(T, device=DEV)
        if kind == "fixed":
            self.w, self.v0, self.v1 = 0 * one, one, one
        elif kind in ("eb_gauss", "eb_gauss_em"):
            self.w, self.v0, self.v1 = 0 * one, one, one
        elif kind == "oracle_slab":  # the true family and scale: ~0 everywhere, one big cell in 2 L^2
            self.w, self.v0, self.v1 = one / (2 * L * L), 0.01 ** 2 * one, one
        else:  # eb_slab (moment M-step, biased under adaptive sampling) / eb_slab_em (likelihood EM)
            self.w, self.v0, self.v1 = 0.1 * one, 0.05 ** 2 * one, one

    def _prior(self):
        b = lambda x: x[:, None, None, None]
        return b(self.w), b(self.v0), b(self.v1)

    def components(self, n=None, s=None):
        n = self.n if n is None else n
        s = self.s if s is None else s
        w, v0, v1 = self._prior()
        xbar = s / n.clamp(min=1)
        out = []
        for weight, v in ((1 - w, v0), (w, v1)):
            marg = v + self.var_obs / n.clamp(min=1)
            loglik = torch.where(n > 0, -0.5 * (xbar ** 2 / marg + marg.log() + LOG2PI), torch.zeros_like(n))
            prec = 1.0 / v + n / self.var_obs
            out.append((torch.log(weight.clamp(min=1e-12)) + loglik, (s / self.var_obs) / prec, 1.0 / prec))
        logits = torch.stack([o[0] for o in out])
        resp = logits.softmax(0)
        return resp, torch.stack([o[1] for o in out]), torch.stack([o[2] for o in out])

    def mean_from(self, n, s):
        resp, m, _ = self.components(n, s)
        return (resp * m).sum(0)

    @property
    def mean(self):
        return self.mean_from(self.n, self.s)

    def sample(self, k, gen):
        resp, m, v = self.components()
        pick = (torch.rand((k,) + resp.shape[1:], device=DEV, generator=gen) < resp[1][None]).long()
        mm = torch.where(pick == 1, m[1][None], m[0][None])
        vv = torch.where(pick == 1, v[1][None], v[0][None])
        return (mm + vv.sqrt() * torch.randn_like(mm)).flatten(0, 1)

    def fit_prior(self, iters=5):
        if self.kind in ("fixed", "oracle_slab"):
            return
        if self.kind.endswith("_em"):
            return self._fit_em(iters)
        visited = self.n > 0
        T = self.n.shape[0]
        xbar2 = (self.s / self.n.clamp(min=1)) ** 2
        excess = (xbar2 - self.var_obs / self.n.clamp(min=1)).masked_fill(~visited, 0).view(T, -1)
        mask = visited.view(T, -1).float()
        count = mask.sum(1).clamp(min=1)
        if self.kind == "eb_gauss":
            self.v0 = (excess.sum(1) / count).clamp(min=1e-4)
            self.v1 = self.v0
            return
        for _ in range(iters):  # EM on (w, v0, v1); moment M-step on the de-noised second moment
            resp, _, _ = self.components()
            r1 = resp[1].view(T, -1) * mask
            r0 = resp[0].view(T, -1) * mask
            self.w = (r1.sum(1) / count).clamp(1e-3, 0.5)
            self.v0 = ((r0 * excess).sum(1) / r0.sum(1).clamp(min=1e-6)).clamp(1e-4, 0.25)
            self.v1 = ((r1 * excess).sum(1) / r1.sum(1).clamp(min=1e-6)).clamp(0.05, 4.0)


    def _fit_em(self, iters):
        """Likelihood EM over visited cells: M-step uses each component's posterior second moment of the cell mean.
        Valid under adaptive sampling (likelihood principle), unlike the moment M-step."""
        T = self.n.shape[0]
        mask = (self.n > 0).view(T, -1).float()
        count = mask.sum(1).clamp(min=1)
        for _ in range(iters):
            resp, m, v = self.components()
            second = (m ** 2 + v).view(2, T, -1)
            r = resp.view(2, T, -1) * mask
            if self.kind == "eb_gauss_em":
                self.v0 = ((r.sum(0) * second[0]).sum(1) / count).clamp(min=1e-6)
                self.v1 = self.v0
                continue
            self.w = (r[1].sum(1) / count).clamp(1e-4, 0.5)
            self.v0 = ((r[0] * second[0]).sum(1) / r[0].sum(1).clamp(min=1e-6)).clamp(1e-6, 1.0)
            self.v1 = ((r[1] * second[1]).sum(1) / r[1].sum(1).clamp(min=1e-6)).clamp(1e-3, 4.0)


def improvement_choice(env, b, policies, gen, S):
    """Expected improvement of Phi per episode for running each candidate for m consecutive imagined episodes
    (the imagined true world is fixed across the m episodes), maximized over m in ARGS.repeats; m = 1 is one-step."""
    T, L = env.T, env.L
    C = policies.shape[0] // T
    _, phi = env.plan(b.mean)
    R_true = b.sample(S * C, gen)
    pol = policies.repeat(S, 1, 1)
    B = pol.shape[0]
    rows = torch.arange(B, device=DEV)
    n = b.n.repeat(S * C, 1, 1, 1)
    s = b.s.repeat(S * C, 1, 1, 1)
    right_action = env.right_action.repeat(S * C, 1, 1)
    noise = b.var_obs ** 0.5
    rep = lambda x: x.repeat(S * C)
    best = torch.full((C, T), -float("inf"), device=DEV)
    done = 0
    for m in sorted(ARGS.repeats):
        for _ in range(m - done):
            col = torch.zeros(B, dtype=torch.long, device=DEV)
            for row in range(L):
                a = pol[rows, row, col]
                r = R_true[rows, row, col, a] + noise * torch.randn(B, device=DEV, generator=gen)
                n[rows, row, col, a] += 1
                s[rows, row, col, a] += r
                go_right = right_action[rows, row, col] == a
                col = torch.where(go_right, (col + 1).clamp(max=L - 1), (col - 1).clamp(min=0))
        done = m
        saved = (b.w, b.v0, b.v1)
        b.w, b.v0, b.v1 = rep(b.w), rep(b.v0), rep(b.v1)
        mean_after = b.mean_from(n, s)
        b.w, b.v0, b.v1 = saved
        _, phi_after = env.plan(mean_after)
        best = torch.maximum(best, (phi_after.view(S, C, T).mean(0) - phi[None]) / m)
    return best.argmax(0)


def run(prior, practice, gen, commit_prior="same"):
    T, L, noise = ARGS.trials, ARGS.L, ARGS.noise
    env = ds.DeepSea(T, L, gen)
    b = MixtureBeliefs(T, L, noise, prior)
    bc = b if commit_prior == "same" else MixtureBeliefs(T, L, noise, commit_prior)
    if bc is not b:
        bc.n, bc.s = b.n, b.s  # same data, different prior
    rows = torch.arange(T, device=DEV)
    found = torch.zeros(T, device=DEV)
    curve = {}
    for ep in range(1, ARGS.episodes + 1):
        if practice == "psrl":
            policy, _ = env.plan(b.sample(1, gen))
        else:
            commit, _ = env.plan(b.mean)
            samples, _ = env.plan(b.sample(ARGS.candidates - 1, gen))
            cands = torch.cat([commit, samples])
            pick = improvement_choice(env, b, cands, gen, ARGS.imagined)
            policy = cands.view(ARGS.candidates, T, L, L)[pick, rows]
        path = ds.rollout(env, policy, gen, noise)
        ds.observe(b, path)
        b.fit_prior()
        if bc is not b:
            bc.fit_prior()
        found = torch.maximum(found, ((path[-1][1] == L - 1) & (env.right_action[rows, L - 1, L - 1] == path[-1][2])).float())
        if ep in ARGS.checkpoints:
            commit, phi = env.plan(bc.mean)
            ret = env.true_return(commit)
            curve[ep] = {"solved": (ret > 0.5).float().mean().item(), "ever_found": found.mean().item(),
                         "E_phi": phi.mean().item(), "E_true": ret.mean().item(),
                         "w": bc.w.mean().item(), "sd0": bc.v0.sqrt().mean().item(), "sd1": bc.v1.sqrt().mean().item(),
                         "cells_visited": (b.n > 0).float().sum((1, 2, 3)).mean().item()}
            print(f"{prior:8s} {practice:11s} commit={commit_prior:8s} ep {ep:4d} " + " ".join(f"{k} {v:.3f}" for k, v in curve[ep].items()), flush=True)
    return curve


def main():
    out = {"args": vars(ARGS), "results": {}}
    for prior in ARGS.priors:
        for practice in ARGS.practices:
            for commit_prior in ARGS.commit_priors:
                gen = torch.Generator(device=DEV).manual_seed(1)
                out["results"][f"{prior}/{practice}/{commit_prior}"] = run(prior, practice, gen, commit_prior)
    Path(ARGS.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
