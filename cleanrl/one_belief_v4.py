"""One belief over worth and way with LEARNT features (HalfCheetah, one life, updates online).

Q(x, a) = u(x) + a'b(x) - a'diag(k(x))a/2, V = max over the box, (u, b, k) = M h(x), h a small network. Objective, one for everything: the sum over all lived rows of
(pay - rho - Q(x, a) + V(x'))^2 / noise + prior, slopes through both sides, best landing act held (envelope).
Changes from v3, each from a measured or proven failure: (1) h is learnt by that same objective (fixed random features left .34-.54 of the pay unexplained where a
trained net leaves .14-.20; checks/which_shape_of_worth_fits.py); (2) one draw of (b, k) is held for a natural episode (a fresh draw each turn can stall for ever under
an exact belief; checks/fresh_draws_each_turn_can_stall.py). Its noise vector is held, so the draw moves only as the belief moves.
Features: `adam` = the usual descent. `gn` = Gauss-Newton by conjugate gradients on all rows, no learning rate: tried on two saved lives, slower and a worse fit
(next 5,000 rows .18-.20 against .10-.16 on a poor life, .30-.37 against .20-.31 on a good one), so not used.
M, its covariance, noise and prior widths: exact on the learnt features. Not in the belief: doubt about h itself. By hand: network size, refit schedule, CG length.
"""
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.func import jvp, vjp
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime


@dataclass
class Args:
    exp_name: str = "one_belief_v4"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 100_000
    width: int = 256
    last: int = 128
    learn: str = "adam"
    hold: bool = True
    """one draw a natural episode; else a fresh one each turn (64 kept draws, cycled at random)"""
    growth: float = 1.03
    steps: int = 2
    """feature steps (gn) a refit; adam takes 100 minibatches for each"""
    cg: int = 30
    tape: str = ""


def best(b, k):
    """argmax over [-1, 1] of ab - k a^2/2; at an end if the bend is not positive"""
    return torch.where(k > 0, (b / k.clamp_min(1e-12)).clamp(-1, 1), torch.where(b >= 0, 1.0, -1.0))


class Belief:
    def __init__(self, a, O, A, dev):
        self.a, self.O, self.A, self.dev, self.gen = a, O, A, dev, torch.Generator(dev).manual_seed(a.seed)
        sizes = [O, a.width, a.width, a.last]
        self.P = []  # hidden weights, prior N(0, 1 / fan-in) = their start
        for i, o in zip(sizes, sizes[1:]):
            self.P += [torch.randn(i, o, device=dev, generator=self.gen) / i**0.5, torch.randn(o, device=dev, generator=self.gen)]
        self.lam = [torch.tensor(float(p.shape[0]) if p.ndim == 2 else 1.0, device=dev) for p in self.P]
        self.m, self.H = a.last + 1, 1 + 2 * A
        self.d = self.H * self.m + 1
        self.M, self.rho = torch.zeros(self.H, self.m, device=dev), torch.zeros((), device=dev)
        self.alpha, self.s2, self.mu, self.sd = torch.ones(2, device=dev, dtype=torch.float64), 1.0, torch.zeros(O, device=dev), torch.ones(O, device=dev)
        self.L = torch.eye(2 * A * self.m, device=dev, dtype=torch.float64)
        self.opt, self.part, self.used, self.rms = None, 0.0, 0.0, 0.0
        self.rng = np.random.default_rng(a.seed)
        self.new_draw()

    def h(self, P, z):
        for i in range(0, 6, 2):
            z = torch.nn.functional.silu(z @ P[i] + P[i + 1]) * 1.6
        return torch.cat([torch.ones_like(z[:, :1]), z], 1)

    def heads(self, P, M, z):
        o = self.h(P, z) @ M.T
        return o[:, 0], o[:, 1 : 1 + self.A], o[:, 1 + self.A :]

    def res(self, P, M, rho, z, a, r, z2, a2=None):
        u, b, k = self.heads(P, M, z)
        u2, b2, k2 = self.heads(P, M, z2)
        a2 = best(b2, k2).detach() if a2 is None else a2
        return r - rho - u - (a * b).sum(1) + (a * a * k).sum(1) / 2 + u2 + (a2 * b2).sum(1) - (a2 * a2 * k2).sum(1) / 2

    def data(self, S, X, R, S2):
        return (S - self.mu) / self.sd, X, R, (S2 - self.mu) / self.sd

    def prior_M(self):
        return torch.cat([self.alpha[:1].expand(self.m), self.alpha[1:].expand(2 * self.A * self.m)]).view(self.H, self.m)

    def loss(self, P, M, rho, D):
        e = self.res(P, M, rho, *D)
        return (e * e).double().sum() / self.s2 + sum((l * p * p).sum() for l, p in zip(self.lam, P)) + (self.prior_M() * M.double() ** 2).sum()

    @torch.no_grad()
    def solve_last(self, D, repeats=2):
        z, a, r, z2 = D
        n = len(r)
        f, f2 = self.h(self.P, z).double(), self.h(self.P, z2).double()
        a, r = a.double(), r.double()
        for _ in range(repeats):
            o2 = f2 @ self.M.double().T
            a2 = best(o2[:, 1 : 1 + self.A], o2[:, 1 + self.A :])
            H, y = torch.zeros(self.d, self.d, device=self.dev, dtype=torch.float64), torch.zeros(self.d, device=self.dev, dtype=torch.float64)
            for i in range(0, n, 16384):
                j = slice(i, i + 16384)
                c, c2 = (torch.cat([torch.ones_like(v[j, :1]), v[j], -v[j] ** 2 / 2], 1) for v in (a, a2))
                row = torch.cat([(c[:, :, None] * f[j, None] - c2[:, :, None] * f2[j, None]).flatten(1), torch.ones_like(c[:, :1])], 1)
                H += row.T @ row
                y += row.T @ r[j]
            prior = torch.cat([self.prior_M().flatten(), torch.full((1,), 1e-8, device=self.dev, dtype=torch.float64)])
            chol = torch.linalg.cholesky(H / self.s2 + torch.diag(prior))
            psi = torch.cholesky_solve(y[:, None] / self.s2, chol)[:, 0]
            old, M0, r0 = self.loss(self.P, self.M, self.rho, D), self.M, self.rho
            for part in (1.0, 0.5, 0.25, 0.1, 0.03, 0.0):
                M, rho = M0 + part * (psi[:-1].view(self.H, self.m).float() - M0), r0 + part * (psi[-1].float() - r0)
                if part == 0 or self.loss(self.P, M, rho, D) < old:
                    break
            self.M, self.rho = M, rho
            E = (self.res(self.P, M, rho, *D).double() ** 2).sum()
            cov, self.used, w = torch.cholesky_inverse(chol), 1.0, M.double().flatten()
            for i, s in enumerate((slice(0, self.m), slice(self.m, self.d - 1))):
                eff = (s.stop - s.start - (prior[s] * cov.diagonal()[s]).sum()).clamp_min(1e-3)
                self.used += float(eff)
                self.alpha[i] = (eff / (w[s] ** 2).sum().clamp_min(1e-12)).clamp(1e-6, 1e6)
            self.s2 = float((E / max(n - self.used, 0.1 * n)).clamp_min(1e-8))
        s, self.rms = slice(self.m, self.d - 1), float((E / n) ** 0.5)
        C = cov[s, s]
        self.L = torch.linalg.cholesky((C + C.T) / 2 + 1e-12 * C.diagonal().mean() * torch.eye(len(C), device=self.dev, dtype=torch.float64))

    @torch.no_grad()
    def gauss_newton(self, D):
        """(J'J / noise + prior) step = -slope, by conjugate gradients scaled by the prior widths; the longest part that lowers the objective is kept"""
        th = [*self.P, self.M, self.rho]
        w = [*self.lam, self.prior_M().float(), torch.tensor(1e-8, device=self.dev)]
        q = [x.clamp_min(1e-2) ** -0.5 for x in w]
        _, b2, k2 = self.heads(self.P, self.M, D[3])
        a2 = best(b2, k2)
        fun = lambda *t: self.res(t[:-2], t[-2], t[-1], *D, a2)
        e, back = vjp(fun, *th)
        dot = lambda x, y: sum((i.double() * j.double()).sum() for i, j in zip(x, y))
        A = lambda p: [g * s / self.s2 + l * s * s * v for g, l, s, v in zip(back(jvp(fun, tuple(th), tuple(s * v for s, v in zip(q, p)))[1]), w, q, p)]
        r = [-(g / self.s2 + l * t) * s for g, l, t, s in zip(back(e), w, th, q)]
        x, p, rr = [torch.zeros_like(t) for t in th], r, dot(r, r)
        for _ in range(self.a.cg):
            Ap = A(p)
            al = (rr / dot(p, Ap)).float()
            x, r = [i + al * j for i, j in zip(x, p)], [i - al * j for i, j in zip(r, Ap)]
            rn = dot(r, r)
            p, rr = [i + (rn / rr).float() * j for i, j in zip(r, p)], rn
        old = self.loss(self.P, self.M, self.rho, D)
        for self.part in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 0.0):
            t = [i + self.part * s * j for i, s, j in zip(th, q, x)]
            if self.part == 0 or self.loss(t[:-2], t[-2], t[-1], D) < old:
                break
        self.P, self.M, self.rho = t[:-2], t[-2], t[-1]

    def adam(self, D, steps):
        th = [p.detach().requires_grad_() for p in (*self.P, self.M, self.rho)]
        state = self.opt.state_dict() if self.opt else None
        self.opt = torch.optim.Adam(th, 1e-3, fused=True)
        if state:
            self.opt.load_state_dict(state)
        n, w = len(D[2]), self.prior_M().float()
        for _ in range(steps):
            j = torch.randint(n, (1024,), device=self.dev, generator=self.gen)
            e = self.res(th[:-2], th[-2], th[-1], *(v[j] for v in D))
            l = (e * e).mean() / 2 + self.s2 / (2 * n) * (sum((c * p * p).sum() for c, p in zip(self.lam, th)) + (w * th[-2] ** 2).sum())
            self.opt.zero_grad(set_to_none=True)
            l.backward()
            self.opt.step()
        t = [p.detach() for p in th]
        self.P, self.M, self.rho = t[:-2], t[-2], t[-1]

    def fit(self, S, X, R, S2, steps):
        mu, sd = S.mean(0), S.std(0) + 1e-4  # keep the function while its input scale moves
        self.P[1] = self.P[1] + ((mu - self.mu) / self.sd) @ self.P[0]
        self.P[0] = self.P[0] * (sd / self.sd)[:, None]
        self.mu, self.sd = mu, sd
        D = self.data(S, X, R, S2)
        if self.used == 0:
            self.solve_last(D)
        if self.a.learn == "gn":
            for _ in range(steps):
                self.gauss_newton(D)
        else:
            self.adam(D, 100 * steps)
        self.solve_last(D)
        self.to_host()

    def new_draw(self):
        self.xi = torch.randn(2 * self.A * self.m, 1 if self.a.hold else 64, device=self.dev, generator=self.gen, dtype=torch.float64)
        self.to_host()

    def to_host(self):
        off = (self.L @ self.xi).T.reshape(-1, 2 * self.A, self.m).float()
        self.host = [t.cpu().numpy() for t in (self.mu, self.sd, *self.P, self.M[1:], off)]

    def act(self, s):
        mu, sd, W1, c1, W2, c2, W3, c3, M, off = self.host
        off = off[self.rng.integers(len(off))]
        z = (s - mu) / sd
        for W, c in ((W1, c1), (W2, c2), (W3, c3)):
            z = z @ W + c
            z = 1.6 * z / (1 + np.exp(-np.clip(z, -40, 40)))
        z = np.concatenate([[1.0], z])
        o, d, A = M @ z, off @ z, self.A
        pick = lambda v: np.where(v[A:] > 0, np.clip(v[:A] / np.maximum(v[A:], 1e-12), -1, 1), np.where(v[:A] >= 0, 1.0, -1.0))
        mean, a = pick(o), pick(o + d)
        worth = lambda v: v @ o[:A] - (o[A:] * v * v).sum() / 2
        return a, worth(mean) - worth(a), np.abs(a - mean).mean()


def main():
    args = tyro.cli(Args)
    configure_runtime()
    dev = torch.device("cuda")
    T = args.total_timesteps
    if args.tape:
        t = torch.load(args.tape, map_location="cpu", weights_only=False)
        S, X, R, S2 = (t[k].float().to(dev) for k in ("S", "A", "R", "Sn"))
        for n in (16_000, 50_000, 90_000):
            m, t0 = Belief(args, S.shape[1], X.shape[1], dev), time.time()
            for part in range(1, 6):
                m.fit(S[:n], X[:n], R[:n], S2[:n], 8)
                with torch.no_grad():
                    e = m.res(m.P, m.M, m.rho, *m.data(*(v[n : n + 5000] for v in (S, X, R, S2))))
                print(f"{args.learn} rows {n} after {time.time() - t0:.0f}s: residual rms {m.rms:.3f}, next 5,000 rows {e.pow(2).mean().sqrt():.3f} (mean {e.mean():.3f}); pay std there {R[n:n+5000].std():.3f}, mean {R[n:n+5000].mean():.2f}; rho {float(m.rho):.2f}; used {m.used:.0f} of {m.d}; last part {m.part}", flush=True)
        return
    env = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    m = Belief(args, O, A, dev)
    writer = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}")
    host = [torch.zeros(T, k) for k in (O, A)] + [torch.zeros(T), torch.zeros(T, O)]
    G = [torch.zeros_like(v, device=dev) for v in host]
    obs = env.reset(seed=args.seed)[0].copy()
    ret, cost, dep, sent, due, t0, fit_s = 0.0, 0.0, 0.0, 0, 200, time.time(), 0.0
    for t in range(T):
        a, c, dd = m.act(obs[0].astype(np.float32))
        here, pay, _, ended, info = env.step(a[None].astype(np.float32))
        after = info["final_observation"][0] if ended[0] else here[0]
        for v, x in zip(host, (obs[0], a, pay[0], after)):
            v[t] = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        ret, cost, dep = ret + float(pay[0]), cost + c, dep + dd
        obs, n = here.copy(), t + 1
        if n >= due:
            t1 = time.time()
            for v, x in zip(G, host):
                v[sent:n] = x[sent:n].to(dev)
            if m.used:
                with torch.no_grad():
                    e = m.res(m.P, m.M, m.rho, *m.data(*(v[sent:n] for v in G)))
                writer.add_scalar("belief/residual_new_rows", float(e.pow(2).mean().sqrt()), n)
                writer.add_scalar("belief/residual_new_rows_mean", float(e.mean()), n)
            sent, due = n, max(n + 1, int(n * args.growth))
            m.fit(*(v[:n] for v in G), args.steps)
            fit_s += time.time() - t1
            for k, v in (("residual_all_rows", m.rms), ("rho", float(m.rho)), ("coefficients_used", m.used), ("acts_at_corners", float((G[1][max(0, n - 1000) : n].abs() > 0.99).float().mean())), ("step_kept", m.part)):
                writer.add_scalar(f"belief/{k}", v, n)
        if ended[0]:
            sps = n / (time.time() - t0)
            for k, v in (("charts/episodic_return", ret), ("belief/own_departures_cost", cost), ("belief/departure_size", dep / 1000), ("charts/SPS", sps)):
                writer.add_scalar(k, v, n)
            if n % 5000 == 0:
                print(f"{n}: return {ret:.0f}, departures' cost by the fit {cost:.0f} (size {dep / 1000:.2f}), residual {m.rms:.3f}, rho {float(m.rho):.2f}, corners {float((host[1][n - 1000 : n].abs() > 0.99).float().mean()):.2f}, used {m.used:.0f}/{m.d}, step kept {m.part}, SPS {sps:.0f}, fitting {fit_s:.0f}s", flush=True)
            ret, cost, dep = 0.0, 0.0, 0.0
            m.new_draw()
    torch.save(dict(zip(("S", "A", "R", "Sn"), host)), f"{writer.log_dir}/life_rows.pt")
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
