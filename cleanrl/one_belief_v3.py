"""One belief over worth and way, fitted to every lived row (HalfCheetah, one life, updates online).

Q(x, a) = u'f(x) + a'B g(x) - a'diag(k)a/2,  V(x) = max over the box of Q(x, .),  rho = pay per turn.
Row (sure physics): pay - rho = Q(x, a) - V(x'). At the held fit V(x') = Q(x', a*(x')), so each row is linear in (u, B, k, rho), with the slope
through both sides; repeated, this is Gauss-Newton on the sum of squared residuals. Theory: loss <= 2 (own departures' cost by the fit) + C/4 (that sum).
Noise and prior sizes by evidence. Departures: slopes b = Bg AND bend k are drawn together from the fit's own covariance each turn.
v1 drew only b: it began at bend 0, so all acts sat at corners of the box, where a^2 is always 1 and the rows say nothing of k; it stayed there for life.
v2 drew both but gave the bend its own prior width, set by evidence: with no rows on the bend that width fell to 0, so not knowing was read as being sure.
Here slopes and bend, both pay per act, share ONE width: a priori the bend is as large as the slopes at a typical place.
 No learning rate, discount, target copy or added noise.
Fixed by hand: the random tanh features (the thing under test), a bend k that is the same everywhere, and the refit schedule (compute only). --tape fits a saved life instead of living one.
"""
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime


@dataclass
class Args:
    exp_name: str = "one_belief_v3"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 100_000
    level_features: int = 512
    way_features: int = 128
    growth: float = 1.03
    """refit when the rows have grown by this factor"""
    steps: int = 3
    """Gauss-Newton steps a refit"""
    draws: int = 64
    tape: str = ""


class Belief:
    def __init__(self, a, O, A, device):
        self.a, self.O, self.A, self.dev = a, O, A, device
        g = torch.Generator(device).manual_seed(a.seed)
        F = max(a.level_features, a.way_features)
        self.W = torch.randn(F, O, device=device, generator=g, dtype=torch.float64) / O**0.5 * 2
        self.c = torch.randn(F, device=device, generator=g, dtype=torch.float64)
        self.nu, self.ng = O + a.level_features, 1 + O + a.way_features
        self.d = self.nu + A * self.ng + A + 1
        self.groups = [slice(0, self.nu), slice(self.nu, self.nu + A * self.ng), slice(self.d - 1 - A, self.d - 1), slice(self.d - 1, self.d)]
        self.alpha = torch.ones(2, device=device, dtype=torch.float64)
        self.w = torch.ones(self.d, device=device, dtype=torch.float64)  # prior precision within a group
        self.psi, self.s2, self.gen = None, 1.0, g
        self.priors = [self.groups[0], slice(self.groups[1].start, self.groups[2].stop)]
        F = a.way_features  # before any row is fitted the acts come from the prior itself: nothing known of level, way or bend
        self.host = [np.zeros(O), np.ones(O), self.W[:F].cpu().numpy(), self.c[:F].cpu().numpy(), np.zeros((A, self.ng)), np.zeros(A),
                     torch.randn(a.draws, A, self.ng, device=device, generator=g, dtype=torch.float64).cpu().numpy(),
                     self.ng**0.5 * torch.randn(a.draws, A, device=device, generator=g, dtype=torch.float64).cpu().numpy()]

    def features(self, S):
        z = (S - self.mu) / self.sd
        h = torch.tanh(z @ self.W.T + self.c)
        return torch.cat([z, h[:, : self.a.level_features]], 1), torch.cat([torch.ones_like(z[:, :1]), z, h[:, : self.a.way_features]], 1)

    def split(self, psi):
        return psi[self.groups[0]], psi[self.groups[1]].view(self.A, self.ng), psi[self.groups[2]], psi[-1]

    @staticmethod
    def best(b, k):
        """argmax over [-1, 1] of ab - k a^2/2; at an end if the bend is not positive"""
        return torch.where(k > 0, (b / k.clamp_min(1e-12)).clamp(-1, 1), torch.where(b >= 0, 1.0, -1.0))

    def residual(self, psi, f, g, a, f2, g2, r):
        u, B, k, rho = self.split(psi)
        b2 = g2 @ B.T
        a2 = self.best(b2, k)
        q = f @ u + (a * (g @ B.T)).sum(1) - (a * a) @ k / 2
        return r - rho - q + f2 @ u + (a2 * b2).sum(1) - (a2 * a2) @ k / 2, a2

    def penalty(self, psi):
        return sum(self.alpha[i] * (self.w[s] * psi[s] ** 2).sum() for i, s in enumerate(self.priors))

    @torch.no_grad()
    def fit(self, S, X, R, S2):
        self.mu, self.sd = S.mean(0), S.std(0) + 1e-6
        f, g = self.features(S)
        f2, g2 = self.features(S2)
        n = len(S)
        self.w[self.groups[2]] = 1 / (g * g).sum(1).mean()
        psi = self.psi if self.psi is not None else torch.zeros(self.d, device=self.dev, dtype=torch.float64)
        for it in range(self.a.steps):
            if self.psi is None:
                a2 = torch.zeros_like(X)
            elif it == 0:
                a2 = self.landing_acts(S2)  # by the way held before the features were rescaled
            else:
                _, a2 = self.residual(psi, f, g, X, f2, g2, R)
            H = torch.zeros(self.d, self.d, device=self.dev, dtype=torch.float64)
            y = torch.zeros(self.d, device=self.dev, dtype=torch.float64)
            for i in range(0, n, 8192):
                j = slice(i, i + 8192)
                row = torch.cat([f[j] - f2[j], (X[j, :, None] * g[j, None] - a2[j, :, None] * g2[j, None]).flatten(1), (a2[j] ** 2 - X[j] ** 2) / 2, torch.ones_like(R[j, None])], 1)
                H += row.T @ row
                y += row.T @ R[j]
            prior = torch.zeros(self.d, device=self.dev, dtype=torch.float64)
            for i, s in enumerate(self.priors):
                prior[s] = self.alpha[i] * self.w[s]
            prior[-1] = 1e-8
            chol = torch.linalg.cholesky(H / self.s2 + torch.diag(prior))
            new = torch.cholesky_solve(y[:, None] / self.s2, chol)[:, 0]
            if it == 0 and self.psi is not None or self.psi is None and it == 0:
                psi = new
            else:  # keep the part of the step that lowers the sum
                old = (self.residual(psi, f, g, X, f2, g2, R)[0] ** 2).sum() / self.s2 + self.penalty(psi)
                for part in (1.0, 0.5, 0.25, 0.1, 0.03):
                    trial = psi + part * (new - psi)
                    if (self.residual(trial, f, g, X, f2, g2, R)[0] ** 2).sum() / self.s2 + self.penalty(trial) < old:
                        psi = trial
                        break
                else:
                    part = 0.0
                self.part = part
            self.psi = self.psi if self.psi is not None else psi
            E = (self.residual(psi, f, g, X, f2, g2, R)[0] ** 2).sum()
            cov = torch.cholesky_inverse(chol)
            diag, used = cov.diagonal(), 1.0
            for i, s in enumerate(self.priors):
                eff = (s.stop - s.start - (prior[s] * diag[s]).sum()).clamp_min(1e-3)
                used += eff
                self.alpha[i] = (eff / (self.w[s] * psi[s] ** 2).sum().clamp_min(1e-12)).clamp(1e-8, 1e8)
            self.s2 = float((E / max(n - float(used), 0.1 * n)).clamp_min(1e-10))
        self.psi, self.used, self.rms = psi, float(used), float((E / n).sqrt())
        s = slice(self.groups[1].start, self.groups[2].stop)
        L = torch.linalg.cholesky(cov[s, s] + 1e-14 * cov[s, s].diagonal().mean() * torch.eye(s.stop - s.start, device=self.dev, dtype=torch.float64))
        self.D = (L @ torch.randn(s.stop - s.start, self.a.draws, device=self.dev, generator=self.gen, dtype=torch.float64)).T
        self.D, self.Dk = self.D[:, : -self.A].reshape(-1, self.A, self.ng), self.D[:, -self.A :]
        _, B, k, self.rho = self.split(psi)
        self.host = [t.cpu().numpy() for t in (self.mu, self.sd, self.W[: self.a.way_features], self.c[: self.a.way_features], B, k, self.D, self.Dk)]

    def landing_acts(self, S2):
        mu, sd, W, c, B, k, _, _ = (torch.as_tensor(t, device=self.dev) for t in self.host)
        z = (S2 - mu) / sd
        g = torch.cat([torch.ones_like(z[:, :1]), z, torch.tanh(z @ W.T + c)], 1)
        return self.best(g @ B.T, k)

    def act(self, s, rng):
        mu, sd, W, c, B, k, D, Dk = self.host
        z = (s - mu) / sd
        g = np.concatenate([[1.0], z, np.tanh(W @ z + c)])
        pick = lambda b, k: np.where(k > 0, np.clip(b / np.maximum(k, 1e-12), -1, 1), np.where(b >= 0, 1.0, -1.0))
        b = B @ g
        i = rng.integers(len(D))
        mean, a = pick(b, k), pick(b + D[i] @ g, k + Dk[i])
        worth = lambda v: v @ b - (k * v * v).sum() / 2
        return a, worth(mean) - worth(a), np.abs(a - mean).mean()


def main():
    args = tyro.cli(Args)
    configure_runtime()
    dev = torch.device("cuda")
    T = args.total_timesteps
    if args.tape:
        t = torch.load(args.tape, map_location="cpu", weights_only=False)
        S, X, R, S2 = (t[k].double().to(dev) for k in ("S", "A", "R", "Sn"))
        for n in (16_000, 50_000, 90_000):
            m = Belief(args, S.shape[1], X.shape[1], dev)
            args.steps = 15
            m.fit(S[:n], X[:n], R[:n], S2[:n])
            f, g = m.features(S[n : n + 5000])
            f2, g2 = m.features(S2[n : n + 5000])
            e, _ = m.residual(m.psi, f, g, X[n : n + 5000], f2, g2, R[n : n + 5000])
            u, B, k, rho = m.split(m.psi)
            print(f"rows {n}: residual rms {m.rms:.3f}, on the next 5,000 rows {e.pow(2).mean().sqrt():.3f}; pay std there {R[n:n+5000].std():.3f}, mean {R[n:n+5000].mean():.2f}; rho {rho:.2f}; k {[round(x, 2) for x in k.tolist()]}; used {m.used:.0f} of {m.d}; last part {m.part}", flush=True)
        return
    env = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    m, rng = Belief(args, O, A, dev), np.random.default_rng(args.seed)
    writer = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}")
    S, X, S2 = (torch.zeros(T, k, dtype=torch.float64) for k in (O, A, O))
    R = torch.zeros(T, dtype=torch.float64)
    G = [torch.zeros_like(v, device=dev) for v in (S, X, R, S2)]
    obs = env.reset(seed=args.seed)[0].copy()
    ret, cost, dep, sent, due, t0, fit_s = 0.0, 0.0, 0.0, 0, 200, time.time(), 0.0
    for t in range(T):
        a, c, dd = m.act(obs[0].astype(np.float64), rng)
        here, pay, _, ended, info = env.step(a[None].astype(np.float32))
        after = info["final_observation"][0] if ended[0] else here[0]
        S[t], X[t], R[t], S2[t] = torch.from_numpy(obs[0]), torch.from_numpy(a), float(pay[0]), torch.from_numpy(np.asarray(after))
        ret, cost, dep = ret + float(pay[0]), cost + c, dep + dd
        obs = here.copy()
        n = t + 1
        if n >= due:
            t1 = time.time()
            for v, h in zip(G, (S, X, R, S2)):
                v[sent:n] = h[sent:n].to(dev)
            if m.psi is not None:
                f, g = m.features(G[0][sent:n])
                f2, g2 = m.features(G[3][sent:n])
                e, _ = m.residual(m.psi, f, g, G[1][sent:n], f2, g2, G[2][sent:n])
                writer.add_scalar("belief/residual_new_rows", float(e.pow(2).mean().sqrt()), n)
            sent, due = n, max(n + 1, int(n * args.growth))
            m.fit(*(v[:n] for v in G))
            fit_s += time.time() - t1
            writer.add_scalar("belief/residual_all_rows", m.rms, n)
            writer.add_scalar("belief/rho", float(m.rho), n)
            writer.add_scalar("belief/bend_mean", float(m.split(m.psi)[2].mean()), n)
            writer.add_scalar("belief/coefficients_used", m.used, n)
            writer.add_scalar("belief/acts_at_corners", float((G[1][max(0, n - 1000) : n].abs() > 0.99).double().mean()), n)
        if ended[0]:
            sps = n / (time.time() - t0)
            for k, v in (("charts/episodic_return", ret), ("belief/own_departures_cost", cost), ("belief/departure_size", dep / 1000), ("charts/SPS", sps)):
                writer.add_scalar(k, v, n)
            if n % 5000 == 0:
                print(f"{n}: return {ret:.0f}, departures' cost by the fit {cost:.0f} (size {dep / 1000:.2f}), residual {m.rms:.3f}, rho {float(m.rho):.2f}, bend {[round(x, 2) for x in m.split(m.psi)[2].tolist()]} +- {float(m.Dk.std()):.2f}, corners {float((X[n - 1000 : n].abs() > 0.99).double().mean()):.2f}, used {m.used:.0f}/{m.d}, SPS {sps:.0f}, fitting {fit_s:.0f}s", flush=True)
            ret, cost, dep = 0.0, 0.0, 0.0
    torch.save({"S": S, "A": X, "R": R, "Sn": S2}, f"{writer.log_dir}/life_rows.pt")
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
