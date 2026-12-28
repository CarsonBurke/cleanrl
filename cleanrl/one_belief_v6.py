"""One belief over worth, with the act tied to it by the body (HalfCheetah, one life, updates online).

v4's Q had a free slope in the act: it fitted its rows to .03 a turn, blamed the lived acts for bad pay and always had an untried act to praise (promise +.6, paid -.4).
Here Q(x, a) = r(x, a) + V(f(x, a)): f, r the body's one-step mean, learnt from every row (18 numbers a turn), read one step only and only at lived places. Row:
    pay - rho = V(x) - loss(x, a) - V(x'),     loss = Q(x, best act) - Q(x, a), a difference of two reads at one place, so shared body errors cancel.
V = M h(x): h learnt by the sum of squared rows with slopes through every V in it; M, rho, noise and M's covariance are exact given h, f and the way (rows are linear in M).
Way: one net m(x, xi) that is best for each V the belief still holds: V_xi = (M + xi's combination of draws from the covariance) h. xi is held for a natural episode; xi = 0 is
the mean way of the rows. Not in the belief: doubt about hidden weights.
v5 had no doubt about the body. It pinned itself to the corners of the box, promised -600 an episode and got it, for life: an honest, sure, low claim passes every test on its
own rows. Now the body's last layer has its covariance C too, and the doubt it puts on Q is read in closed form: Var Q(x, a) = (sum over outputs of slope of V squared x noise)
x phi(x, a)' C phi(x, a). xi has a part for it. Also the box is a clamp whose outward pushes are dropped; v5's tanh lost its slope at the corners.
 By hand: sizes, 8 + 8 numbers in xi, Adam 1e-3, one minibatch of 1,024 a turn.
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
    exp_name: str = "one_belief_v6"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    total_timesteps: int = 100_000
    width: int = 256
    last: int = 128
    k: int = 8
    batch: int = 1024
    every: int = 20
    """turns between blocks of as many gradient steps"""
    growth: float = 1.03


class Box(torch.autograd.Function):
    """clamp to [-1, 1]; downhill pushes that point out of the box are dropped"""

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return v.clamp(-1, 1)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return torch.where(((v >= 1) & (g < 0)) | ((v <= -1) & (g > 0)), 0.0, g)


def hidden(P, z, scale=1.6):
    for i in range(0, len(P) - 2, 2):
        z = torch.nn.functional.silu(z @ P[i] + P[i + 1]) * scale
    return z


def net(P, z, scale=1.6):
    for i in range(0, len(P) - 2, 2):
        z = torch.nn.functional.silu(z @ P[i] + P[i + 1]) * scale
    return z @ P[-2] + P[-1]


class Belief:
    def __init__(self, a, O, A, dev):
        self.a, self.O, self.A, self.dev = a, O, A, dev
        g = self.gen = torch.Generator(dev).manual_seed(a.seed)

        def make(*sizes, out=1.0):
            P = []
            for j, (i, o) in enumerate(zip(sizes, sizes[1:])):
                P += [torch.randn(i, o, device=dev, generator=g) / i**0.5 * (out if j == len(sizes) - 2 else 1), torch.zeros(o, device=dev) if j == len(sizes) - 2 else torch.randn(o, device=dev, generator=g)]
            return P

        w = a.width
        self.body, self.feat, self.way = make(O + A, w, w, w, O + 1, out=0.1), make(O, w, w, a.last), make(O + 2 * a.k, w, w, A, out=0.1)
        self.M, self.rho = torch.zeros(a.last, device=dev), torch.zeros((), device=dev)
        self.train = [*self.body, *self.feat, *self.way, self.M, self.rho]
        for p in self.train:
            p.requires_grad_()
        self.lam = [float(p.shape[0]) if p.ndim == 2 else 1.0 for p in self.feat]
        self.opt = torch.optim.Adam(self.train, 1e-3, fused=True)
        self.mu, self.sd, self.dz, self.pay = torch.zeros(O, device=dev), torch.ones(O, device=dev), torch.ones(O, device=dev), torch.ones((), device=dev)
        self.dir = torch.randn(a.last, a.k, device=dev, generator=g) / a.k**0.5  # combinations of draws, spread of V a priori
        self.dir_b = torch.randn(w, a.k, device=dev, generator=g) / (a.k * w) ** 0.5
        self.noise_b = torch.ones(O + 1, device=dev)
        self.alpha, self.s2 = torch.tensor(1.0, device=dev, dtype=torch.float64), torch.ones((), device=dev)
        self.obj = torch.compile(self.objective)
        self.rng = np.random.default_rng(a.seed)
        self.new_draw()
        self.to_host()

    def h(self, z, P=None):
        return torch.tanh(net(self.feat if P is None else P, z))

    def step_body(self, z, a, P=None):
        o = net(self.body if P is None else P, torch.cat([z, a * 1.5], 1))
        return z + o[:, :-1] * self.dz, o[:, -1] * self.pay

    def m(self, z, xi, P=None):
        return Box.apply(net(self.way if P is None else P, torch.cat([z, xi], 1)))

    def objective(self, z, a, r, z2, xi, n_inv, prior, size):
        zp, rp = self.step_body(z, a)
        body = (((zp - z2) / self.dz) ** 2).mean() + ((rp - r) / self.pay) ** 2 @ torch.full_like(r, 1 / len(r))
        fixed, zero = [p.detach() for p in self.body], torch.zeros_like(xi)
        with torch.no_grad():
            am = self.m(z, zero)
        (fm, rm), (fa, ra) = self.step_body(z, am, fixed), self.step_body(z, a, fixed)
        H = self.h(z) - self.h(z2) - self.h(fm) + self.h(fa)
        e = r + rm - ra - self.rho - H @ self.M
        worth = (e * e).mean() + self.s2 * n_inv * (sum(l * (p * p).sum() for l, p in zip(self.lam, self.feat)) + prior * (self.M**2).sum())
        phi = hidden(fixed, torch.cat([z, self.m(z, xi) * 1.5], 1))
        o = phi @ fixed[-2] + fixed[-1]
        f, rr = z + o[:, :-1] * self.dz, o[:, -1] * self.pay + size * (phi @ self.dir_b * xi[:, self.a.k :]).sum(1)
        V = (self.h(f, [p.detach() for p in self.feat]) * (self.M.detach() + xi[:, : self.a.k] @ self.dir.T)).sum(1)
        return body * (self.O + 1) / 4 + worth / self.pay**2 - (rr + V).mean() / self.pay, e.detach()

    def size(self, z):
        """what one unit of doubt in the body's last layer is worth in pay, at the mean act's landing"""
        with torch.no_grad():
            f = self.step_body(z, self.m(z, torch.zeros(len(z), 2 * self.a.k, device=self.dev)))[0]
        f.requires_grad_()
        g = torch.autograd.grad((self.h(f) @ self.M).sum(), f)[0] * self.dz
        return ((g * g) @ self.noise_b[:-1] + self.pay**2 * self.noise_b[-1]).sqrt()

    def learn(self, G, n, steps):
        S, X, R, S2 = G
        for _ in range(steps):
            j = torch.randint(n, (self.a.batch,), device=self.dev, generator=self.gen)
            xi = torch.randn(self.a.batch, 2 * self.a.k, device=self.dev, generator=self.gen)
            z = (S[j] - self.mu) / self.sd
            l, _ = self.obj(z, X[j], R[j], (S2[j] - self.mu) / self.sd, xi, self.n_inv, self.alpha.float(), self.size(z))
            self.opt.zero_grad(set_to_none=True)
            l.backward()
            self.opt.step()

    @torch.no_grad()
    def rescale(self, S, R, S2):
        """new input scales, the same functions"""
        mu, sd = S.mean(0), S.std(0) + 1e-4
        for P in (self.body, self.feat, self.way):
            P[1] += ((mu - self.mu) / self.sd) @ P[0][: self.O]
            P[0][: self.O] *= (sd / self.sd)[:, None]
        dz, pay = ((S2 - S) / sd).std(0) + 1e-4, R.std() + 1e-4
        # body output is in units of dz (of the scaled place) and pay
        old = torch.cat([self.dz * self.sd / sd, self.pay[None]])
        new = torch.cat([dz, pay[None]])
        self.body[-2] *= old / new
        self.body[-1] *= old / new
        self.mu, self.sd, self.dz, self.pay = mu, sd, dz, pay

    @torch.no_grad()
    def solve(self, G, n):
        """M, rho, noise, prior width, covariance of M: exact on all rows, features and way held"""
        rows, ys, B, miss = [], [], 0, 0
        for i in range(0, n, 32768):
            S, X, R, S2 = (v[i : min(n, i + 32768)] for v in G)
            z, z2 = (S - self.mu) / self.sd, (S2 - self.mu) / self.sd
            (fm, rm), (fa, ra) = self.step_body(z, self.m(z, torch.zeros(len(z), 2 * self.a.k, device=self.dev))), self.step_body(z, X)
            rows.append(torch.cat([self.h(z) - self.h(z2) - self.h(fm) + self.h(fa), torch.ones_like(R[:, None])], 1).double())
            ys.append((R + rm - ra).double())
            p = hidden(self.body, torch.cat([z, X * 1.5], 1)).double()
            B = B + p.T @ p
            miss = miss + torch.cat([((fa - z2) / self.dz) ** 2, ((ra - R) / self.pay)[:, None] ** 2], 1).double().sum(0)
        J, y = torch.cat(rows), torch.cat(ys)
        d, H, b, yy = J.shape[1], J.T @ J, J.T @ y, y @ y
        s2, least = self.s2.double(), 1e-6 * y.var()  # below FP32 rows' own digits
        for _ in range(5):
            prior = torch.cat([self.alpha.expand(d - 1), self.alpha.new_full((1,), 1e-8)])
            ch = torch.linalg.cholesky(H / s2 + torch.diag(prior + 1e-12 * H.diagonal().max() / s2))  # the last term: FP64's own digits
            psi = torch.cholesky_solve(b[:, None] / s2, ch)[:, 0]
            C = torch.cholesky_inverse(ch)
            used = d - (prior * C.diagonal()).sum()
            E = (yy - 2 * psi @ b + psi @ H @ psi).clamp_min(1e-12)
            self.alpha = ((used - 1).clamp_min(1e-3) / (psi[:-1] ** 2).sum().clamp_min(1e-12)).clamp(1e-6, 1e6)
            s2 = (E / (n - used).clamp_min(0.1 * n)).clamp_min(least)
        self.M.copy_(psi[:-1])
        self.rho.copy_(psi[-1])
        self.s2, self.used, self.rms = s2.float(), float(used), float((E / n) ** 0.5)
        C = C[:-1, :-1]
        L = torch.linalg.cholesky((C + C.T) / 2 + 1e-12 * C.diagonal().mean() * torch.eye(d - 1, device=self.dev, dtype=torch.float64))
        self.dir = (L @ self.eps).float()
        w = len(B)
        self.noise_b = (miss / n).float()  # what the body still misses a turn, each output in its own spread
        B = B + (w * miss.mean() / n + 1e-10 * B.diagonal().max()) * torch.eye(w, device=self.dev, dtype=torch.float64)  # prior: outputs of size one
        self.dir_b = torch.linalg.solve_triangular(torch.linalg.cholesky(B).T, self.eps_b, upper=True).float()

    def new_draw(self):
        """a fresh doubt to act on, and fresh directions for it"""
        self.xi = self.rng.standard_normal(2 * self.a.k).astype(np.float32)
        self.eps = torch.randn(self.a.last, self.a.k, device=self.dev, generator=self.gen, dtype=torch.float64) / self.a.k**0.5
        self.eps_b = torch.randn(self.a.width, self.a.k, device=self.dev, generator=self.gen, dtype=torch.float64) / self.a.k**0.5

    def to_host(self):
        self.host = [t.detach().cpu().numpy() for t in (self.mu, self.sd, *self.way)]

    def act(self, s):
        mu, sd, *P = self.host
        z = np.stack([np.concatenate([(s - mu) / sd, x]) for x in (self.xi, 0 * self.xi)])
        for i in (0, 2):
            z = z @ P[i] + P[i + 1]
            z = 1.6 * z / (1 + np.exp(-np.clip(z, -40, 40)))
        a = np.clip(z @ P[4] + P[5], -1, 1)
        return a[0], np.abs(a[0] - a[1]).mean()


def main():
    args = tyro.cli(Args)
    configure_runtime()
    dev, T = torch.device("cuda"), args.total_timesteps
    env = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    m = Belief(args, O, A, dev)
    writer = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}")
    host = [torch.zeros(T, k) for k in (O, A)] + [torch.zeros(T), torch.zeros(T, O)]
    G = [torch.zeros_like(v, device=dev) for v in host]
    obs = env.reset(seed=args.seed)[0].copy()
    ret, dep, sent, due, scaled, t0, fit_s = 0.0, 0.0, 0, 200, 0, time.time(), 0.0
    for t in range(T):
        a, dd = m.act(obs[0].astype(np.float32))
        here, pay, _, ended, info = env.step(a[None].astype(np.float32))
        after = info["final_observation"][0] if ended[0] else here[0]
        for v, x in zip(host, (obs[0], a, pay[0], after)):
            v[t] = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        ret, dep, obs, n = ret + float(pay[0]), dep + dd, here.copy(), t + 1
        if n >= 200 and n % args.every == 0:
            t1 = time.time()
            for v, x in zip(G, host):
                v[sent:n] = x[sent:n].to(dev)
            if n >= 1.2 * scaled:
                m.rescale(G[0][:n], G[2][:n], G[3][:n])
                scaled = n
            m.n_inv = torch.tensor(1.0 / n, device=dev)
            if n >= due:
                if n > 200:
                    with torch.no_grad():
                        S, X, R, S2 = (v[sent:n] for v in G)
                        z, z2 = (S - m.mu) / m.sd, (S2 - m.mu) / m.sd
                        f, r = m.step_body(z, X)
                        # promise less pay on new rows, by the fit held before them (Astra): own incoherence at the new place, pay miss, landing miss
                        am = m.m(z, torch.zeros(len(z), 2 * args.k, device=dev))
                        fm, rm = m.step_body(z, am)
                        V = lambda x: m.h(x) @ m.M
                        parts = [float(v.mean()) for v in (m.rho + V(z) - rm - V(fm), rm + V(fm) - r - V(f), r - R, V(f) - V(z2))]
                        for k, v in zip(("incoherent", "told_loss_of_act", "pay", "landing"), parts):
                            writer.add_scalar(f"overclaim/{k}", v, n)
                        for k, v in (("body_miss_new_rows", (((f - z2) / m.dz) ** 2).mean() ** 0.5), ("pay_miss_new_rows", (r - R).square().mean() ** 0.5 / m.pay)):
                            writer.add_scalar(f"belief/{k}", float(v), n)
                if n == 200:
                    m.learn(G, n, 200)
                m.solve([v[:n] for v in G], n)
                due = max(n + 1, int(n * args.growth))
                for k, v in (("residual_all_rows", m.rms), ("rho", float(m.rho)), ("coefficients_used", m.used), ("acts_at_corners", float((host[1][max(0, n - 1000) : n].abs() > 0.99).float().mean()))):
                    writer.add_scalar(f"belief/{k}", v, n)
            sent = n
            m.learn(G, n, args.every if n > 200 else 200)
            m.to_host()
            fit_s += time.time() - t1
        if ended[0]:
            sps = n / (time.time() - t0)
            for k, v in (("charts/episodic_return", ret), ("belief/departure_size", dep / 1000), ("charts/SPS", sps), ("belief/promise_less_paid", float(m.rho) * 1000 - ret)):
                writer.add_scalar(k, v, n)
            if n % 5000 == 0:
                print(f"{n}: return {ret:.0f}, promise {1000 * float(m.rho):.0f}, departures {dep / 1000:.2f}, residual {m.rms:.3f}, corners {float((host[1][n - 1000 : n].abs() > 0.99).float().mean()):.2f}, used {m.used:.0f}/{args.last + 1}, last overclaim a turn: incoherent/act/pay/landing {[round(v, 2) for v in parts]}, SPS {sps:.0f}, learning {fit_s:.0f}s", flush=True)
            ret, dep = 0.0, 0.0
            m.new_draw()
    torch.save(dict(zip(("S", "A", "R", "Sn"), host)), f"{writer.log_dir}/life_rows.pt")
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
