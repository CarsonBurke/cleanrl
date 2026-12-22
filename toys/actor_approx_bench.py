"""P2: which actor update stays near Bayes-optimal when an EXACT Bayes-adaptive critic drives a shared,
underparameterised actor?

C contexts, each an independent 2-arm Beta(1,1)-Bernoulli bandit, visited round-robin so every context gets
exactly H pulls. The per-context Bayes-optimal value bayes_optimal_value(H) is exact, so
gap = V*(H) - E[reward per context] is the distance to the BAMDP solution. The critic is exact per context
(Beta counts -> Q_BA / remaining pulls, per-step units). The actor is l(c) = w . phi(c), pi(arm1|c) = sigmoid(l),
with per-world fixed random unit-norm Gaussian features phi in R^d (d >= C is tabular-capable).

Worlds (bandits, features, reward noise) are common random numbers across learners. Each learner's
hyperparameters are batched as a grid axis G, selected on seed 1, and the winner is re-scored on a fresh
seed 2 so selection bias doesn't leak into the reported gap. Scoring uses E[r | arm] = p (Rao-Blackwellised).

Scenarios:
  base       as above.
  optimism   (control) the actor's initial w is a ridge fit, over a random 25% context subset S, of a +bias logit
             toward each context's truly worse arm; it spills to other contexts through phi.
  pessimism  (control) in S the critic prior on one arm is Beta(1,4) and the truth is swapped so that arm is the
             better one. The correct-prior V*(H) is still the reference: by arm symmetry it is unchanged.

Run from the repo root via mlq: python -m toys.actor_approx_bench --horizons 20 --dims 64,16,4 --scenario base
"""

import argparse
import math

import torch

from toys.bamdp_bench import DEV, argmax_ties, bayes_adaptive_q, bayes_optimal_value, posterior_means

F64 = torch.float64


def pow2(lo, hi, step=1):
    return [2.0**k for k in range(lo, hi + 1, step)]


def chol(A):
    """Batched Cholesky, column by column in plain tensor ops. rocSOLVER's batched potrf on this ROCm stack
    flags PD matrices (min eig 1e-3) as indefinite and has thrown a GPU memory-access fault, so it is avoided."""
    d = A.shape[-1]
    L = torch.zeros_like(A)
    for j in range(d):
        s = A[..., j:, j] - (L[..., j:, :j] @ L[..., j, :j, None])[..., 0]
        L[..., j:, j] = s / s[..., :1].clamp_min(1e-300).sqrt()
    return L


def chol_solve(b, L):
    """Solve L L^T x = b for b (..., d, k) by forward then back substitution."""
    d = L.shape[-1]
    y, x = torch.empty_like(b), torch.empty_like(b)
    for i in range(d):
        y[..., i, :] = (b[..., i, :] - (L[..., i, None, :i] @ y[..., :i, :])[..., 0, :]) / L[..., i, i, None]
    for i in reversed(range(d)):
        x[..., i, :] = (y[..., i, :] - (L[..., i + 1 :, i, None].transpose(-1, -2) @ x[..., i + 1 :, :])[..., 0, :]) / L[..., i, i, None]
    return x


def ridge_factor(phi, weight, lam):
    """Cholesky factor of Phi^T diag(weight) Phi / C + lam I. phi (N,C,d) f64, weight (N,C) or (C,)."""
    C, d = phi.shape[-2:]
    A = phi.transpose(-1, -2) @ (weight.expand(phi.shape[:2])[..., None] * phi) / C
    return chol(A + lam * torch.eye(d, device=DEV, dtype=F64))


def ridge_solve(phi, L, weight, y, lam, anchor):
    """argmin_w (1/C) sum_c weight_c (phi_c.w - y_c)^2 + lam ||w - anchor||^2. y (N,G,C) -> w (N,G,d)."""
    C = phi.shape[-2]
    rhs = phi.transpose(-1, -2) @ (weight.expand(phi.shape[:2])[..., None] * y.transpose(-1, -2).to(F64)) / C
    rhs = rhs + lam * anchor.expand(y.shape[0], y.shape[1], -1).transpose(-1, -2)
    return chol_solve(rhs, L).transpose(-1, -2)


class World:
    """Bandits, features, reward table (k-th pull of arm a in context c), control subset, critic prior, actor init."""

    def __init__(self, N, C, H, d, scenario, seed, frac, bias, lam):
        g = torch.Generator(device=DEV).manual_seed(seed)
        self.N, self.C, self.H, self.d, self.seed = N, C, H, d, seed
        self.p = torch.rand(N, C, 2, device=DEV, generator=g)
        self.U = torch.rand(N, C, 2, H, device=DEV, generator=g)
        rank = torch.rand(N, C, device=DEV, generator=g).argsort(-1).argsort(-1)
        self.subset = rank < round(frac * C)
        star = torch.randint(0, 2, (N, C), device=DEV, generator=g)
        phi = torch.randn(N, C, d, device=DEV, generator=g, dtype=F64)  # drawn last: bandits do not depend on d
        self.phi = phi / phi.norm(dim=-1, keepdim=True)
        self.prior = torch.zeros(N, C, 2, 2, device=DEV)
        self.w0 = torch.zeros(N, d, device=DEV, dtype=F64)
        if scenario == "pessimism":
            hi, lo = self.p.max(-1).values, self.p.min(-1).values
            swapped = torch.where(star[..., None] == 1, torch.stack([lo, hi], -1), torch.stack([hi, lo], -1))
            self.p = torch.where(self.subset[..., None], swapped, self.p)
            onehot = torch.nn.functional.one_hot(star, 2).float()
            self.prior[..., 1] = 3 * onehot * self.subset[..., None]  # Beta(1, 1 + 3) on the (truly better) arm
        elif scenario == "optimism":
            sign = torch.where(self.p[..., 1] < self.p[..., 0], 1.0, -1.0).to(F64)  # toward the worse arm
            mask = self.subset.to(F64)
            L = ridge_factor(self.phi, mask, lam)
            self.w0 = ridge_solve(self.phi, L, mask, (bias * sign * mask)[:, None], lam, self.w0[:, None])[:, 0]
            l0 = torch.einsum("ncd,nd->nc", self.phi, self.w0) * sign
            self.diag = (f"realised init bias toward worse arm: on S {l0[self.subset].mean():+.3f}, "
                         f"off S {l0[~self.subset].mean():+.3f} (|l0| off S {l0[~self.subset].abs().mean():.3f})")


class Sim:
    """Exact per-context critic shared by all learners: Beta counts and dq = (Q_BA1 - Q_BA0) / remaining pulls."""

    def __init__(self, world, G):
        self.world, self.G = world, G
        self.counts = world.prior[:, None].repeat(1, G, 1, 1, 1)
        self.dq = self.critic_gap(self.counts, 0)

    def critic_gap(self, counts, t):
        H = self.world.H
        q = bayes_adaptive_q(counts, t, H) / max(H - t, 1) if t < H else posterior_means(counts)
        return q[..., 1] - q[..., 0]


class Learner:
    name, grid = "base", {}

    def __init__(self, sim, hp):
        self.sim, self.w = sim, sim.world
        self.hp = {k: torch.tensor(v, device=DEV, dtype=F64) for k, v in hp.items()}

    def act(self, c, t):
        raise NotImplementedError

    def learn(self, c, t, arms, rewards, dq_old):
        pass


class Greedy(Learner):
    name = "greedy(post.mean)"

    def act(self, c, t):
        return argmax_ties(posterior_means(self.sim.counts[:, :, c]))


class OracleKG(Learner):
    name = "oracle_kg(tabular)"

    def act(self, c, t):
        return argmax_ties(bayes_adaptive_q(self.sim.counts[:, :, c], t, self.w.H))


class BayesDP(Learner):
    name = "bayes_optimal(DP)"
    Q = None

    def act(self, c, t):
        k = self.sim.counts[:, :, c].long()
        return argmax_ties(self.Q[:, k[..., 0, 0], k[..., 0, 1], k[..., 1, 0], k[..., 1, 1]].movedim(0, -1))


class ProjectionTabular(Learner):
    """No approximator: pi(c) = sigmoid(beta * dq(c)). The P1 reference projection."""

    name, grid = "projection(tabular)", {"beta": pow2(0, 12)}

    def act(self, c, t):
        l = self.hp["beta"] * self.sim.dq[:, :, c]
        return (torch.rand_like(l) < torch.sigmoid(l)).long()


class Actor(Learner):
    """Shared linear actor l(c) = w . phi(c), w initialised to the world's w0."""

    def __init__(self, sim, hp):
        super().__init__(sim, hp)
        self.wt = self.w.w0[:, None].repeat(1, sim.G, 1)

    def logits(self):
        return torch.einsum("ncd,ngd->ngc", self.w.phi, self.wt)

    def act(self, c, t):
        self.pi = torch.sigmoid((self.wt * self.w.phi[:, None, c]).sum(-1))
        return (torch.rand_like(self.pi) < self.pi).long()


class PG(Actor):
    """Score function on sampled reward with a running per-context reward baseline."""

    name, grid = "pg", {"lr": pow2(-3, 8)}

    def __init__(self, sim, hp):
        super().__init__(sim, hp)
        self.baseline = torch.full((self.w.N, sim.G, self.w.C), 0.5, device=DEV)

    def learn(self, c, t, arms, rewards, dq_old):
        b = self.baseline[:, :, c]
        coef = self.hp["lr"] * (rewards - b) * (arms - self.pi)
        self.wt += coef[..., None] * self.w.phi[:, None, c]
        self.baseline[:, :, c] += (rewards - b) / (t + 2)


class NPG(Actor):
    """w += step * F^-1 grad, F = sum_c pi(1-pi) phi phi^T + reg I at the current policy over all contexts
    (round-robin visits every context, so this is the Fisher over visited contexts), grad = pi_c(1-pi_c) phi_c s.
    In the tabular limit this is dl_c = step * s exactly; without the pi(1-pi) factor in grad it would blow up
    as 1/(pi(1-pi)) at saturation."""

    reg = 1e-3

    def natural_step(self, c, signal):
        pi = torch.sigmoid(self.logits()).float()
        phi = self.w.phi.float()
        F = ((phi[:, None] * (pi * (1 - pi))[..., None]).transpose(-1, -2) @ phi[:, None]).to(F64)
        F = F + self.reg * torch.eye(self.w.d, device=DEV, dtype=F64)
        g = self.pi * (1 - self.pi) * signal.to(F64)
        F = (F + F.transpose(-1, -2)) / 2
        rhs = (g[..., None] * self.w.phi[:, None, c])[..., None]
        step = chol_solve(rhs, chol(F))
        self.wt += step[..., 0]


class LevelNPG(NPG):
    name, grid = "level_npg", {"lr": pow2(-3, 10)}

    def learn(self, c, t, arms, rewards, dq_old):
        self.natural_step(c, self.hp["lr"].float() * self.sim.dq[:, :, c])


class InnovationNPG(NPG):
    """Starts at w0 + the ridge projection of beta * dq_0 (the critic's prior gap, nonzero under the pessimism
    control), so the telescoped sum is beta * dq_t + init rather than beta * (dq_t - dq_0) + init."""

    name, grid = "innovation_npg", {"beta": pow2(0, 12)}

    def __init__(self, sim, hp):
        super().__init__(sim, hp)
        lam, ones = ProjectionLS.lam, torch.ones(self.w.C, device=DEV, dtype=F64)
        L = ridge_factor(self.w.phi, ones, lam)
        zero = torch.zeros(self.w.N, 1, self.w.d, device=DEV, dtype=F64)
        self.wt = self.wt + ridge_solve(self.w.phi, L, ones, self.hp["beta"].float()[:, None] * sim.dq, lam, zero)

    def learn(self, c, t, arms, rewards, dq_old):
        self.natural_step(c, self.hp["beta"].float() * (self.sim.dq[:, :, c] - dq_old))


class ProjectionLS(Actor):
    """Memoryless refit: w = argmin mean_c weight_c (l(c) - beta dq(c))^2 + lam ||w - w0||^2 (ridge anchored at the
    init, so with full-rank phi the init is forgotten). Uniform weights."""

    name, grid = "projection_ls", {"beta": pow2(0, 12)}
    lam = 1e-8

    def __init__(self, sim, hp):
        super().__init__(sim, hp)
        self.ones = torch.ones(self.w.C, device=DEV, dtype=F64)
        self.L = ridge_factor(self.w.phi, self.ones, self.lam)

    def target(self, c, t):
        return ridge_solve(self.w.phi, self.L, self.ones, self.hp["beta"].float()[:, None] * self.sim.dq, self.lam,
                           self.w.w0[:, None])

    def learn(self, c, t, arms, rewards, dq_old):
        self.wt = self.target(c, t)


class ProjectionRemaining(ProjectionLS):
    """Weights = remaining pulls H - t_c (normalised to mean 1): finished contexts stop consuming capacity."""

    name = "projection_wremain"

    def target(self, c, t):
        C, H = self.w.C, self.w.H
        done = torch.full((C,), t, device=DEV, dtype=F64)
        done[: c + 1] += 1
        weight = (H - done).clamp(min=0)
        weight = weight / weight.mean().clamp(min=1e-12)
        L = ridge_factor(self.w.phi, weight, self.lam)
        return ridge_solve(self.w.phi, L, weight, self.hp["beta"].float()[:, None] * self.sim.dq, self.lam, self.w.w0[:, None])


class TrustRegionProjection(ProjectionLS):
    """Move w toward the projection target along the segment, largest step with mean_c KL(pi_old || pi_new) <= eps.
    KL along a segment in logit space is convex and zero at the origin, so it is monotone and bisection is exact."""

    name = "trust_region_projection"
    grid = {}  # filled from projection_ls's best beta at run time

    def learn(self, c, t, arms, rewards, dq_old):
        target = self.target(c, t)
        l_old = self.logits()
        dl = torch.einsum("ncd,ngd->ngc", self.w.phi, target - self.wt)
        p_old, lp_old, lq_old = torch.sigmoid(l_old), torch.nn.functional.logsigmoid(l_old), torch.nn.functional.logsigmoid(-l_old)

        def kl(alpha):
            l = l_old + alpha[..., None] * dl
            lp, lq = torch.nn.functional.logsigmoid(l), torch.nn.functional.logsigmoid(-l)
            return (p_old * (lp_old - lp) + (1 - p_old) * (lq_old - lq)).mean(-1)

        eps = self.hp["eps"]
        lo, hi = torch.zeros_like(eps.expand(l_old.shape[:2])), torch.ones_like(eps.expand(l_old.shape[:2]))
        full = kl(hi) <= eps
        for _ in range(30):
            mid = (lo + hi) / 2
            ok = kl(mid) <= eps
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        alpha = torch.where(full, torch.ones_like(lo), lo)
        self.alpha_sum = getattr(self, "alpha_sum", 0) + alpha
        self.wt = self.wt + alpha[..., None] * (target - self.wt)


def run(cls, world, hps):
    """Run one learner with a batched hyperparameter grid hps: list of dicts. Returns per-hp (N,G) per-context scores."""
    G = len(hps)
    torch.manual_seed(world.seed)  # action noise: same stream for every learner on a world
    sim = Sim(world, G)
    learner = cls(sim, {k: [h[k] for h in hps] for k in hps[0]} if hps[0] else {})
    N, C, H = world.N, world.C, world.H
    rows = torch.arange(N, device=DEV)[:, None]
    total = torch.zeros(N, G, device=DEV, dtype=F64)
    total_s = torch.zeros_like(total)
    for s in range(C * H):
        c, t = s % C, s // C
        arms = learner.act(c, t).expand(N, G)
        pulls = (sim.counts[:, :, c] - world.prior[:, None, c]).sum(-1)
        k = pulls.gather(-1, arms[..., None])[..., 0].long()
        p_arm = world.p[:, c].gather(-1, arms)
        rewards = (world.U[rows, c, arms, k] < p_arm).float()
        total += p_arm
        total_s += p_arm * world.subset[:, c, None]
        onehot = torch.nn.functional.one_hot(arms, 2).float()
        sim.counts[:, :, c, :, 0] += onehot * rewards[..., None]
        sim.counts[:, :, c, :, 1] += onehot * (1 - rewards[..., None])
        dq_old = sim.dq[:, :, c].clone()
        sim.dq[:, :, c] = sim.critic_gap(sim.counts[:, :, c], t + 1)
        learner.learn(c, t, arms, rewards, dq_old)
    n_s = world.subset.sum(-1, keepdim=True)
    out = {"all": total / C, "S": total_s / n_s, "rest": (total - total_s) / (C - n_s)}
    if isinstance(learner, TrustRegionProjection):
        out["alpha"] = learner.alpha_sum / (C * H)
    return out


def stat(v_star, x):
    """Gap and SE across worlds for each grid column of x (N,G)."""
    return v_star - x.mean(0), x.std(0) / math.sqrt(x.shape[0])


def fmt_hp(hp):
    return ", ".join(f"{k}={v:g}" for k, v in hp.items()) or "-"


def evaluate(cls, hps, v_star, cache):
    """Tune on seed 1 (batched grid), re-score the winner on seed 2. Returns a result row."""
    tune = run(cls, cache(1), hps)
    gaps, _ = stat(v_star, tune["all"])
    i = int(gaps.argmin())
    best = hps[i]
    edge = len(hps) > 1 and any(
        len({h[k] for h in hps}) > 1 and best[k] in (min(h[k] for h in hps), max(h[k] for h in hps)) for k in best
    )
    test = run(cls, cache(2), [best])
    row = {"name": cls.name, "hp": best, "edge": edge, "tune_gap": gaps[i].item()}
    for part in ("all", "S", "rest"):
        g, se = stat(v_star, test[part])
        row[part] = (g.item(), se.item())
    if "alpha" in test:
        row["alpha"] = test["alpha"].mean().item()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", default="20")
    parser.add_argument("--dims", default="64,16,4")
    parser.add_argument("--contexts", type=int, default=64)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--scenario", default="base", choices=["base", "optimism", "pessimism"])
    parser.add_argument("--frac", type=float, default=0.25, help="control subset fraction")
    parser.add_argument("--bias", type=float, default=0.3, help="optimism control: init logit toward worse arm")
    parser.add_argument("--eps", default="1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1")
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    eps_grid = [float(x) for x in args.eps.split(",")]
    refs = [Greedy, OracleKG, ProjectionTabular] + ([BayesDP] if args.scenario != "pessimism" else [])
    actors = [PG, LevelNPG, InnovationNPG, ProjectionLS, ProjectionRemaining, TrustRegionProjection]
    if args.only:
        keep = set(args.only.split(","))
        refs, actors = [c for c in refs if c.name in keep], [c for c in actors if c.name in keep]

    def grid(cls):
        keys = list(cls.grid)
        if not keys:
            return [{}]
        return [dict(zip(keys, vals)) for vals in torch.cartesian_prod(*[torch.tensor(cls.grid[k]) for k in keys]).reshape(-1, len(keys)).tolist()]

    for H in [int(x) for x in args.horizons.split(",")]:
        v_star, Q = bayes_optimal_value(H)
        BayesDP.Q = Q
        ref_rows = None
        for d in [int(x) for x in args.dims.split(",")]:
            worlds = {}

            def cache(seed):
                if seed not in worlds:
                    worlds[seed] = World(args.n, args.contexts, H, d, args.scenario, seed, args.frac, args.bias,
                                         ProjectionLS.lam)
                return worlds[seed]

            print(f"\n[{args.scenario}] H={H} d={d} C={args.contexts} N={args.n}  V*(H)={v_star:.4f} per context "
                  f"(gap = V* - E[reward per context]; tuned on seed 1, scored on seed 2)", flush=True)
            if args.scenario == "optimism":
                print("  " + cache(2).diag)
            if ref_rows is None:  # references don't touch phi: same for every d
                ref_rows = [evaluate(cls, grid(cls), v_star, cache) for cls in refs]
            rows = list(ref_rows)
            best_beta = None
            for cls in actors:
                if cls is TrustRegionProjection:
                    if best_beta is None:
                        continue
                    hps = [{"beta": best_beta * m, "eps": e} for m in (0.5, 1, 2, 4) for e in eps_grid]
                else:
                    hps = grid(cls)
                row = evaluate(cls, hps, v_star, cache)
                if cls is ProjectionLS:
                    best_beta = row["hp"]["beta"]
                rows.append(row)
                print(f"    done {cls.name}", flush=True)
            ctl = args.scenario != "base"
            head = f"  {'learner':<26} {'gap ± SE':<18}" + (f" {'gap on S':<18} {'gap off S':<18}" if ctl else "")
            print(head + "  best hp (tune gap)")
            for r in rows:
                line = f"  {r['name']:<26} {r['all'][0]:+.4f} ± {r['all'][1]:.4f}"
                if ctl:
                    line += f"  {r['S'][0]:+.4f} ± {r['S'][1]:.4f}  {r['rest'][0]:+.4f} ± {r['rest'][1]:.4f}"
                extra = f", mean alpha={r['alpha']:.3f}" if "alpha" in r else ""
                line += f"  {fmt_hp(r['hp'])}{' (edge)' if r['edge'] else ''} ({r['tune_gap']:+.4f}){extra}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
