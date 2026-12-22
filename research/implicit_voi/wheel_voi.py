# Implicit-endpoint value of information on the wheel bandit (Riquelme et al. 2018).
#
# Question: does a value-of-information bonus built from the learner's endpoint
# sensitivity d f*(x') / d(datum at x,a) -- with the Laplace/GGN inverse H^-1 that
# is simultaneously the posterior covariance -- explore better than (i) nothing,
# (ii) the Neumann-term-0 one-step lookahead, (iii) Thompson sampling with the
# *same* covariance, and (iv) the head-only (ridge / NeuralLinear) restriction?
#
# All agents share one learner: an MLP refit to MAP every `refit_every` rounds
# and, between refits, a linearised-Laplace (Kalman) update in parameter space.
# Agents differ only in the decision rule and in which endpoint operator they use:
#
#   greedy     argmax posterior mean
#   ts         joint Thompson draw over the arms at x_t from N(mu, J Sigma J^T)
#   kg         online knowledge gradient: argmax mu_a + (T-t-1) KG_a, where KG_a
#              is the expected gain in E_x'[max_b mu(x',b)] from one more datum at
#              (x_t,a). Endpoint shift = exact one-datum (Sherman-Morrison)
#              update, residual ~ Bayes predictive N(0, s^2 + v_a):
#                  std dmu(x',b) = J' Sigma J_a^T / sqrt(s^2 + v_a)
#   kg_point   literal implicit-diff endpoint (influence function, H^-1) scored
#              under the point-estimate predictive N(0, s^2):
#                  std dmu(x',b) = J' Sigma J_a^T / s
#   kg0        Neumann term 0 (one SGD step of size eta = scale / lambda_max(H)),
#              residual under the Bayes predictive:
#                  std dmu(x',b) = eta J'.J_a / s^2 * sqrt(s^2 + v_a)
#
# `belief=head` restricts the Jacobian (hence Sigma) to the output layer: the
# ridge endpoint of a learner whose features are frozen (NeuralLinear).
# Contexts, reward noise and reference contexts use common random numbers across
# agents; regret is expected (noise-free) regret.

import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch
import tyro
from torch.func import jacrev, vmap
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: str = "wheel_voi"
    seed: int = 1
    delta: float = 0.95
    horizon: int = 2000
    replicates: int = 64
    hidden: int = 32
    belief: str = "full"  # full | head
    rule: str = "kg"  # greedy | ts | kg | kg_point | kg0
    noise_model: float = 0.1  # likelihood std s used by the learner
    prior_std: float = 10.0  # prior predictive std of an arm value at init
    kg0_scale: float = 1.0  # eta = kg0_scale / lambda_max(H)
    refit_every: int = 20
    train_steps: int = 200
    batch_size: int = 256
    lr: float = 1e-3
    n_ref: int = 128
    n_quad: int = 128
    log_every: int = 50
    out_dir: str = "research/implicit_voi/results"


N_ARMS, CTX = 5, 2
MU_BASE, MU_SAFE, MU_BIG, NOISE = 1.0, 1.2, 50.0, 0.01


def sample_contexts(n_rep, n, gen, device):
    r = torch.rand(n_rep, n, generator=gen, device=device).sqrt()
    phi = torch.rand(n_rep, n, generator=gen, device=device) * (2 * math.pi)
    return torch.stack([r * phi.cos(), r * phi.sin()], -1)


def wheel_means(x, delta):
    """Expected reward of every arm, [..., 5]."""
    mu = torch.full((*x.shape[:-1], N_ARMS), MU_BASE, device=x.device, dtype=x.dtype)
    mu[..., 0] = MU_SAFE
    outer = x.norm(dim=-1) > delta
    quad = 1 + (x[..., 0] < 0).long() * 2 + (x[..., 1] < 0).long()
    big = torch.zeros_like(mu).scatter_(-1, quad.unsqueeze(-1), 1.0).bool() & outer.unsqueeze(-1)
    return torch.where(big, torch.full_like(mu, MU_BIG), mu)


class FlatMLP:
    """2-hidden-layer ReLU MLP on a flat parameter vector."""

    def __init__(self, hidden):
        self.shapes = [(hidden, CTX), (hidden,), (hidden, hidden), (hidden,), (N_ARMS, hidden), (N_ARMS,)]
        self.sizes = [math.prod(s) for s in self.shapes]
        self.P = sum(self.sizes)
        self.head = torch.arange(self.P - self.sizes[-1] - self.sizes[-2], self.P)

    def init(self, n_rep, gen, device):
        chunks = []
        for s in self.shapes:
            fan_in = s[1] if len(s) == 2 else None
            if fan_in is None:
                chunks.append(torch.zeros(n_rep, s[0], device=device))
            else:
                bound = math.sqrt(6.0 / fan_in) if s[0] != N_ARMS else math.sqrt(1.0 / fan_in)
                chunks.append((torch.rand(n_rep, *s, generator=gen, device=device) * 2 - 1).mul_(bound).flatten(1))
        return torch.cat(chunks, 1)

    def __call__(self, theta, x):
        w1, b1, w2, b2, w3, b3 = (c.view(s) for c, s in zip(theta.split(self.sizes), self.shapes))
        h = torch.relu(x @ w1.T + b1)
        h = torch.relu(h @ w2.T + b2)
        return h @ w3.T + b3


def main():
    args = tyro.cli(Args)
    assert args.belief in ("full", "head") and args.rule in ("greedy", "ts", "kg", "kg_point", "kg0")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    R, T, s2 = args.replicates, args.horizon, args.noise_model**2
    f64 = torch.float64

    # Common random numbers: environment stream independent of the agent.
    g_env = torch.Generator(device=dev).manual_seed(args.seed)
    ctx = sample_contexts(R, T, g_env, dev)
    noise = torch.randn(R, T, generator=g_env, device=dev) * NOISE
    true_mu = wheel_means(ctx, args.delta)  # [R,T,5]
    g_init = torch.Generator(device=dev).manual_seed(args.seed + 1)
    g_ref = torch.Generator(device=dev).manual_seed(args.seed + 2)
    g_act = torch.Generator(device=dev).manual_seed(args.seed + 3)
    g_fit = torch.Generator(device=dev).manual_seed(args.seed + 4)

    net = FlatMLP(args.hidden)
    theta0 = net.init(R, g_init, dev)
    theta = theta0.clone()
    cols = net.head.to(dev) if args.belief == "head" else None
    Pb = net.P if cols is None else cols.numel()

    f_one = lambda th, x: net(th, x)  # x [CTX] -> [5]
    jac_one = jacrev(f_one)  # [5, P]
    fwd = vmap(vmap(f_one, (None, 0)), (0, 0))  # theta [R,P], x [R,N,2] -> [R,N,5]
    jac = vmap(vmap(jac_one, (None, 0)), (0, 0))  # -> [R,N,5,P]

    grad_sel = vmap(vmap(torch.func.grad(lambda th, x, a: f_one(th, x).gather(0, a.unsqueeze(0)).squeeze(0)), (None, 0, 0)), (0, 0, 0))

    def jac_b(th, x):
        J = jac(th, x)
        return (J if cols is None else J.index_select(-1, cols)).to(f64)

    # Prior precision so the prior predictive std of an arm value is prior_std (per belief space).
    xs = sample_contexts(R, 256, g_init, dev)
    lam_full = jac(theta0, xs).pow(2).sum(-1).mean().item() / args.prior_std**2
    lam = jac_b(theta0, xs).pow(2).sum(-1).mean().item() / args.prior_std**2
    # MAP prior must equal the Laplace prior on the belief coordinates.
    prior_prec = torch.full((net.P,), lam_full, device=dev)
    if cols is not None:
        prior_prec[cols] = lam

    eye = torch.eye(Pb, device=dev, dtype=f64)
    Sigma = eye.expand(R, Pb, Pb) / lam
    Sigma = Sigma.contiguous()
    H = (eye * lam).expand(R, Pb, Pb).contiguous() if args.rule == "kg0" else None
    dtheta = torch.zeros(R, Pb, device=dev, dtype=f64)
    power_v = torch.randn(R, Pb, 1, device=dev, dtype=f64, generator=g_init)

    # Quadrature for E_Z[max_b(mu_b + sd_b Z)].
    z = torch.linspace(-7, 7, args.n_quad, device=dev, dtype=f64)
    wz = torch.exp(-0.5 * z**2)
    wz = wz / wz.sum()

    # Adam state for MAP refits (elementwise over [R,P]: replicates independent).
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    adam_t = 0

    X = torch.zeros(R, T, CTX, device=dev)
    A = torch.zeros(R, T, dtype=torch.long, device=dev)
    Y = torch.zeros(R, T, device=dev)
    ridx = torch.arange(R, device=dev)

    def map_loss(th, xb, ab, yb, n):
        pred = fwd(th, xb).gather(-1, ab.unsqueeze(-1)).squeeze(-1)
        nll = ((yb - pred) ** 2).mean(1) / (2 * s2)
        prior = (prior_prec * (th - theta0).pow(2)).sum(1) / (2 * n)
        return (nll + prior).sum()

    grad_fn = torch.func.grad(map_loss)

    def refit(n):
        nonlocal theta, m_adam, v_adam, adam_t
        b1, b2, eps = 0.9, 0.999, 1e-8
        # Warm-start from the Kalman-updated belief mean so refits never forget data.
        if cols is None:
            theta = theta + dtheta.float()
        else:
            theta = theta.index_add(1, cols, dtheta.float())
        for _ in range(args.train_steps):
            idx = torch.randint(0, n, (R, args.batch_size), device=dev, generator=g_fit)
            xb = X.gather(1, idx.unsqueeze(-1).expand(-1, -1, CTX))
            g = grad_fn(theta, xb, A.gather(1, idx), Y.gather(1, idx), n)
            adam_t += 1
            m_adam.mul_(b1).add_(g, alpha=1 - b1)
            v_adam.mul_(b2).addcmul_(g, g, value=1 - b2)
            mh = m_adam / (1 - b1**adam_t)
            vh = v_adam / (1 - b2**adam_t)
            theta = theta - args.lr * mh / (vh.sqrt() + eps)
        # Fresh linearisation at the new MAP: H = lam I + J^T J / s^2 over all data.
        # Chunked over data to bound memory; chosen-arm output only.
        Hn = (eye * lam).expand(R, Pb, Pb).clone()
        for c in range(0, n, 256):
            Jc = grad_sel(theta, X[:, c : min(n, c + 256)], A[:, c : min(n, c + 256)])
            Jc = (Jc if cols is None else Jc.index_select(-1, cols)).to(f64)
            Hn.baddbmm_(Jc.transpose(1, 2), Jc, alpha=1.0 / s2)
        L = torch.linalg.cholesky(Hn)
        Sn = torch.cholesky_inverse(L)
        del L
        return (Hn if H is not None else None), Sn

    def new_reference():
        xr = sample_contexts(R, args.n_ref, g_ref, dev)
        Jr = jac_b(theta, xr).reshape(R, args.n_ref * N_ARMS, Pb)
        return Jr, fwd(theta, xr).to(f64)

    J_ref, f_ref = new_reference() if args.rule.startswith("kg") else (None, None)

    run_name = f"WheelBandit-d{args.delta}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in asdict(args).items()))
    regret = torch.zeros(R, T, device=dev, dtype=f64)
    t0 = time.time()

    for t in range(T):
        if t > 0 and t % args.refit_every == 0:
            Sigma = None
            Hn, Sigma = refit(t)
            dtheta.zero_()
            if H is not None:
                H = Hn
                for _ in range(30):
                    power_v = H @ power_v
                    power_v = power_v / power_v.norm(dim=1, keepdim=True)
            if args.rule.startswith("kg"):
                J_ref, f_ref = new_reference()
        x_t = ctx[:, t : t + 1]  # [R,1,2]
        Jt = jac_b(theta, x_t)[:, 0]  # [R,5,Pb]
        mean_t = fwd(theta, x_t)[:, 0].to(f64) + (Jt @ dtheta.unsqueeze(-1)).squeeze(-1)
        U = Sigma @ Jt.transpose(1, 2)  # [R,Pb,5]
        v = (Jt * U.transpose(1, 2)).sum(-1)  # [R,5] predictive epistemic variance

        if args.rule == "greedy":
            score = mean_t
        elif args.rule == "ts":
            C = Jt @ U + 1e-9 * torch.eye(N_ARMS, device=dev, dtype=f64)
            eps = torch.randn(R, N_ARMS, 1, device=dev, dtype=f64, generator=g_act)
            score = mean_t + (torch.linalg.cholesky(C) @ eps).squeeze(-1)
        else:
            mu_ref = f_ref + (J_ref @ dtheta.unsqueeze(-1)).squeeze(-1).view(R, args.n_ref, N_ARMS)
            if args.rule == "kg0":
                for _ in range(2):  # warm-started power iteration for lambda_max(H)
                    power_v = H @ power_v
                    power_v = power_v / power_v.norm(dim=1, keepdim=True)
                lam_max = (power_v.transpose(1, 2) @ H @ power_v).squeeze(-1).squeeze(-1)  # [R]
                eta = (args.kg0_scale / lam_max)[:, None, None]
                sd = eta * (J_ref @ Jt.transpose(1, 2)) / s2 * (s2 + v).sqrt().unsqueeze(1)
            elif args.rule == "kg":
                sd = (J_ref @ U) / (s2 + v).sqrt().unsqueeze(1)
            else:  # kg_point
                sd = (J_ref @ U) / math.sqrt(s2)
            sd = sd.view(R, args.n_ref, N_ARMS, N_ARMS)  # [R,M,b,a]; signs carry cross-arm correlation
            base = mu_ref.amax(-1)  # [R,M]
            # [R,M,b,a,Q] -> max over b -> [R,M,a,Q]
            vals = mu_ref[..., None, None] + sd[..., None] * z
            gain = (vals.amax(2) - base[..., None, None]) @ wz  # [R,M,a]
            kg = gain.mean(1)  # [R,a]
            score = mean_t + (T - t - 1) * kg

        a = score.argmax(-1)
        y = true_mu[ridx, t, a] + noise[:, t]
        X[:, t] = x_t[:, 0]
        A[:, t] = a
        Y[:, t] = y
        regret[:, t] = (true_mu[:, t].amax(-1) - true_mu[ridx, t, a]).to(f64)

        # Linearised-Laplace (Kalman) update of the shared belief.
        j = Jt[ridx, a]  # [R,Pb]
        u = U[ridx, :, a]  # [R,Pb]
        s = s2 + v[ridx, a]
        r = y.to(f64) - mean_t[ridx, a]
        dtheta += u * (r / s).unsqueeze(-1)
        Sigma.baddbmm_(u.unsqueeze(-1), (u / s.unsqueeze(-1)).unsqueeze(1), alpha=-1.0)
        if H is not None:
            H.add_(j.unsqueeze(-1) * j.unsqueeze(1), alpha=1.0 / s2)

        if (t + 1) % args.log_every == 0 or t == T - 1:
            cum = regret[:, : t + 1].sum(1)
            writer.add_scalar("charts/cum_regret", cum.mean().item(), t + 1)
            writer.add_scalar("charts/cum_regret_se", (cum.std() / math.sqrt(R)).item(), t + 1)
            writer.add_scalar("charts/outer_hit_rate", _outer_hits(true_mu[:, : t + 1], A[:, : t + 1]), t + 1)

    cum = regret.sum(1)
    uni = (true_mu.amax(-1) - true_mu.mean(-1)).sum(1).to(f64)
    curve = regret.cumsum(1).mean(0)[args.log_every - 1 :: args.log_every].tolist()
    result = dict(
        args=asdict(args),
        cum_regret_mean=cum.mean().item(),
        cum_regret_se=(cum.std() / math.sqrt(R)).item(),
        cum_regret_per_rep=cum.tolist(),
        uniform_regret_mean=uni.mean().item(),
        normalized=(cum / uni).mean().item() * 100,
        normalized_ratio_of_means=cum.mean().item() / uni.mean().item() * 100,
        outer_hit_rate=_outer_hits(true_mu, A),
        curve=curve,
        lam=lam,
        params=net.P,
        belief_dim=Pb,
        wall_s=time.time() - t0,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.exp_name}.json"), "w") as fh:
        json.dump(result, fh)
    writer.close()
    print(json.dumps({k: v for k, v in result.items() if k not in ("curve", "cum_regret_per_rep", "args")}))


def _outer_hits(true_mu, A):
    """Fraction of high-reward (outer-ring) rounds where the 50-arm was chosen."""
    big = true_mu.amax(-1) > 10
    hit = true_mu.gather(-1, A.unsqueeze(-1)).squeeze(-1) > 10
    return (hit & big).sum().item() / max(big.sum().item(), 1)


if __name__ == "__main__":
    main()
