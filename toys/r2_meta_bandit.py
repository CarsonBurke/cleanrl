"""R2 test: a meta-learned exploration premium on top of an SGD value learner, scored against exact DP.

Two-armed Bernoulli bandit, independent Beta(1, 1) arms, horizon T. The in-weights learner keeps a value
q_i per arm, updated by SGD on 0.5 * (q_i - r)^2 with fixed step LR_Q from q_i = 0.5 (the prior mean). It
also keeps the state Adam would keep for that parameter (sparse, per arm: moment EMAs m, v and a step count
n), which the learner itself does not use. A shared MLP M_phi maps one arm's features, the other arm's
features and h = T - t to a premium I_i. Meta-training acts with softmax((base_i + I_i) / TEMP), TEMP fixed,
and runs REINFORCE on lifetime return (reward-to-go, leave-one-out baseline over K rollouts per world,
advantages scaled to unit std, gradient norm clipped at 1, Adam with cosine decay).
Evaluation acts greedily on base_i + I_i, ties split evenly.

Interfaces (z, base):
  a   counts (s, f) per arm + h                   base = posterior mean   (oracle control)
  b   q, m_hat, v_hat, n per arm + h              base = SGD q            (the learner's real state)
  b3  b with q, m_hat, v_hat rounded to 3 dp      base = rounded q        ("practically available")
  c   q per arm + h                               base = SGD q
  c*  exact posterior mean per arm + h            base = posterior mean   (Astra's bounded interface)

Evaluation is exact where the reachable state space allows: the deterministic policy's history tree is
propagated with the Beta predictive, merging states by counts for count-determined policies (a, c*, and the
references). SGD-state policies are exact at T=20 (full tree) and paired Monte Carlo against DP at T=50.
"""

import argparse
import math

import torch

from toys.bamdp_bench import DEV, bayes_adaptive_q, bayes_optimal_value, posterior_means

LR_Q, BETA1, BETA2 = 0.1, 0.9, 0.999
TEMP = 0.05
COUNT_BASED = {"a", "c*"}


# ---------------------------------------------------------------- learner state (functional, batched)

def init_state(N):
    zeros = lambda *s: torch.zeros(N, *s, device=DEV)
    return {"c": zeros(2, 2), "q": torch.full((N, 2), 0.5, device=DEV), "m": zeros(2), "v": zeros(2), "n": zeros(2)}


def select(state, idx):
    return {k: x[idx] for k, x in state.items()}


def update(state, arms, rewards):
    """One SGD step on the pulled arm; Adam-style moments and step count tracked for that arm only."""
    hit = torch.nn.functional.one_hot(arms, 2).float()
    g = (state["q"] - rewards[:, None]) * hit
    return {
        "c": state["c"] + hit[..., None] * torch.stack((rewards, 1 - rewards), -1)[:, None],
        "q": state["q"] - LR_Q * g,
        "m": torch.where(hit > 0, BETA1 * state["m"] + (1 - BETA1) * g, state["m"]),
        "v": torch.where(hit > 0, BETA2 * state["v"] + (1 - BETA2) * g * g, state["v"]),
        "n": state["n"] + hit,
    }


def adam_view(state):
    n = state["n"]
    m_hat = torch.where(n > 0, state["m"] / (1 - BETA1**n), 0.0)
    v_hat = torch.where(n > 0, state["v"] / (1 - BETA2**n), 0.0)
    return m_hat, v_hat


def round3(x):
    return torch.round(x * 1000) / 1000


# ---------------------------------------------------------------- interfaces and policies

def arm_features(state, iface, T):
    c = state["c"]
    if iface == "a":
        return c / T
    if iface == "b" or iface == "b3":
        m_hat, v_hat = adam_view(state)
        q = state["q"]
        if iface == "b3":
            q, m_hat, v_hat = round3(q), round3(m_hat), round3(v_hat)
        return torch.stack((q, m_hat, v_hat, state["n"] / T), -1)
    if iface == "c":
        return state["q"][..., None]
    return posterior_means(c)[..., None]  # c*


def base_value(state, iface):
    if iface in COUNT_BASED:
        return posterior_means(state["c"])
    return round3(state["q"]) if iface == "b3" else state["q"]


def features(state, iface, t, T):
    own = arm_features(state, iface, T)
    h = torch.full(own.shape[:2] + (1,), (T - t) / T, device=DEV)
    return torch.cat((own, own.flip(1), h), -1)


def tie_probs(score, tol):
    gap = score[:, 1] - score[:, 0]
    p1 = torch.where(gap.abs() < tol, 0.5, (gap > 0).double())
    return torch.stack((1 - p1, p1), -1)


class R2Policy:
    def __init__(self, iface, T, net=None):
        self.iface, self.T, self.net = iface, T, net

    def score(self, state, t):
        base = base_value(state, self.iface)
        if self.net is None:
            return base
        return base + premium(self.net, features(state, self.iface, t, self.T))

    def probs(self, state, t):
        return tie_probs(self.score(state, t), 1e-6)


class CountPolicy:
    """Reference policy as a function of counts only (DP Q table, greedy, KG index, or Thompson)."""

    def __init__(self, kind, T, Q=None):
        self.kind, self.T, self.Q = kind, T, Q

    def probs(self, state, t):
        c = state["c"].double()
        if self.kind == "dp":
            i = state["c"].long()
            q = self.Q[:, i[:, 0, 0], i[:, 0, 1], i[:, 1, 0], i[:, 1, 1]].movedim(0, -1)
            return tie_probs(q, 1e-12)
        if self.kind == "greedy":
            return tie_probs(posterior_means(c), 1e-12)
        if self.kind == "kg":
            return tie_probs(bayes_adaptive_q(c, t, self.T), 1e-12)
        # Thompson: exact P(theta_2 > theta_1) for integer Beta parameters.
        a1, b1, a2, b2 = (x[:, None] for x in (c[:, 0, 0] + 1, c[:, 0, 1] + 1, c[:, 1, 0] + 1, c[:, 1, 1] + 1))
        i = torch.arange(self.T + 2, device=DEV, dtype=torch.float64)[None]
        lbeta = lambda x, y: torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)
        terms = torch.exp(lbeta(a1 + i, b1 + b2) - torch.log(b2 + i) - lbeta(1 + i, b2) - lbeta(a1, b1))
        p2 = torch.where(i < a2, terms, 0.0).sum(-1).clamp(0, 1)
        return torch.stack((1 - p2, p2), -1)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def exact_value(policy, T, merge, visit=None):
    """Expected return by forward propagation of probability mass over the reachable history tree."""
    state, mass, total = init_state(1), torch.ones(1, device=DEV, dtype=torch.float64), 0.0
    for t in range(T):
        if visit:
            visit(state, mass)
        pi = policy.probs(state, t)
        pred = posterior_means(state["c"].double())
        total += (mass[:, None] * pi * pred).sum().item()
        if t == T - 1:
            break
        N = mass.numel()
        arms = torch.tensor([0, 0, 1, 1], device=DEV).repeat_interleave(N)
        rewards = torch.tensor([1.0, 0.0, 1.0, 0.0], device=DEV).repeat_interleave(N)
        idx = torch.arange(N, device=DEV).repeat(4)
        p = pred[idx, arms]
        w = mass[idx] * pi[idx, arms] * torch.where(rewards > 0, p, 1 - p)
        keep = w > 0
        state, mass = update(select(state, idx[keep]), arms[keep], rewards[keep]), w[keep]
        if merge:
            c = state["c"].long().view(-1, 4)
            key = ((c[:, 0] * (T + 1) + c[:, 1]) * (T + 1) + c[:, 2]) * (T + 1) + c[:, 3]
            uniq, inv = key.unique(return_inverse=True)
            first = torch.full((uniq.numel(),), mass.numel(), device=DEV).scatter_reduce(
                0, inv, torch.arange(mass.numel(), device=DEV), "amin")
            state = select(state, first)
            mass = torch.zeros(uniq.numel(), device=DEV, dtype=torch.float64).index_add_(0, inv, mass)
    return total


@torch.no_grad()
def mc_gap(policy, dp, T, n, seed):
    """Paired Monte Carlo gap vs the DP policy on common worlds and per-arm reward streams.

    E[return of DP] = V*, so mean(DP - policy) is an unbiased gap with far less variance than V* - mean(policy).
    Each step scores E[r | world, arm] = p_arm (Rao-Blackwellized)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    probs = torch.rand(n, 2, device=DEV, generator=gen)
    stream = torch.rand(n, 2, T, device=DEV, generator=gen)  # k-th pull of arm a succeeds iff stream[a, k] < p_a
    coins = torch.rand(T, n, device=DEV, generator=gen, dtype=torch.float64)
    rows = torch.arange(n, device=DEV)

    def lifetime(pol):
        state, ret = init_state(n), torch.zeros(n, device=DEV, dtype=torch.float64)
        for t in range(T):
            arms = (coins[t] < pol.probs(state, t)[:, 1]).long()
            p = probs[rows, arms]
            ret += p
            r = (stream[rows, arms, state["n"][rows, arms].long()] < p).float()
            state = update(state, arms, r)
        return ret

    diff = lifetime(dp) - lifetime(policy)
    return diff.mean().item(), (diff.std() / math.sqrt(n)).item()


def evaluate(policy, ref, n, seed):
    """Gap V* - E[return]: exact where feasible (count-merged, or the full tree at T <= 20), else paired MC.

    ref = (T, V*, DP policy). Returns (gap, se), se = 0 for exact."""
    T, v_star, dp = ref
    count_based = isinstance(policy, CountPolicy) or policy.iface in COUNT_BASED
    if count_based or T <= 20:
        return v_star - exact_value(policy, T, merge=count_based), 0.0
    return mc_gap(policy, dp, T, n, seed)


# ---------------------------------------------------------------- meta-training

def premium(net, z):
    # In value units, scaled by TEMP so one optimizer step moves the logits O(lr), not O(lr / TEMP).
    return TEMP * net(z).squeeze(-1)


def make_net(d_in, width=64):
    net = torch.nn.Sequential(
        torch.nn.Linear(d_in, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
        torch.nn.Linear(width, 1)).to(DEV)
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)  # starts at I = 0: plain softmax on the base values
    return net


def train(iface, ref, args):
    T = ref[0]
    d_in = features(init_state(1), iface, 0, T).shape[-1]
    net = make_net(d_in)
    policy = R2Policy(iface, T, net)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    gen = torch.Generator(device=DEV).manual_seed(1)
    W, K = args.worlds, args.k
    N = W * K
    rows = torch.arange(N, device=DEV)
    for it in range(1, args.iters + 1):
        probs = torch.rand(W, 2, device=DEV, generator=gen).repeat_interleave(K, 0)
        state, zs, bases, acts, rew = init_state(N), [], [], [], []
        with torch.no_grad():
            for t in range(T):
                z, base = features(state, iface, t, T), base_value(state, iface)
                logits = (base + premium(net, z)) / TEMP
                arms = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(-1)
                p = probs[rows, arms]
                state = update(state, arms, (torch.rand(N, device=DEV, generator=gen) < p).float())
                zs.append(z), bases.append(base), acts.append(arms), rew.append(p)
        G = torch.stack(rew).flip(0).cumsum(0).flip(0).view(T, W, K)
        adv = (G - (G.sum(-1, keepdim=True) - G) / (K - 1)).view(T, N)  # leave-one-out baseline per world
        adv = adv / (adv.std() + 1e-8)
        opt.zero_grad(set_to_none=True)
        for lo in range(0, T, args.chunk):
            sl = slice(lo, lo + args.chunk)
            z, base, a = torch.stack(zs[sl]), torch.stack(bases[sl]), torch.stack(acts[sl])
            logp = torch.log_softmax((base + premium(net, z)) / TEMP, -1).gather(-1, a[..., None]).squeeze(-1)
            (-(adv[sl] * logp).sum() / N).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % args.eval_every == 0 or it == args.iters:
            gap, se = evaluate(policy, ref, args.val_n, 2)
            print(f"  [{iface} T={T}] it {it:5d}  train return {G[0].mean().item():.4f}  "
                  f"val gap {gap:+.6f} ± {se:.6f}", flush=True)
    return policy


# ---------------------------------------------------------------- identification check

def count_recovery(policy, T):
    """Exact (over the T-step tree of policy b) R^2 of an arm's success count given smooth/rounded state keys."""
    rows = []

    def visit(state, mass):
        m_hat, v_hat = adam_view(state)
        for i in range(2):
            rows.append(torch.stack((state["n"][:, i].double(), state["q"][:, i].double(), round3(state["q"][:, i]).double(),
                                     round3(m_hat[:, i]).double(), round3(v_hat[:, i]).double(),
                                     state["c"][:, i, 0].double(), mass), -1))

    exact_value(policy, T, merge=False, visit=visit)
    x = torch.cat(rows)
    x = x[x[:, 0] > 0]
    n, q, q3, m3, v3, s, w = x.unbind(-1)

    def r2(key):
        _, inv = torch.unique(key, dim=0, return_inverse=True)
        tot = torch.zeros(int(inv.max()) + 1, device=DEV, dtype=torch.float64)
        wg, sg = tot.index_add(0, inv, w), tot.index_add(0, inv, w * s)
        resid = (w * (s - (sg / wg)[inv]) ** 2).sum() / w.sum()
        mean = (w * s).sum() / w.sum()
        return 1 - resid / ((w * (s - mean) ** 2).sum() / w.sum()), resid.sqrt()

    for name, key in [("n only", n[:, None]), ("n, q3", torch.stack((n, q3), -1)),
                      ("n, q3, m3, v3", torch.stack((n, q3, m3, v3), -1)), ("n, q (float32)", torch.stack((n, q), -1))]:
        val, sd = r2(key)
        print(f"  count recovery  s | {name:<15} R^2 {val.item():.6f}  residual sd {sd.item():.4f}")


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", default="20,50")
    parser.add_argument("--ifaces", default="a,b,b3,c,c*")
    parser.add_argument("--iters", type=int, default=4000)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-n", type=int, default=100_000)
    parser.add_argument("--eval-n", type=int, default=400_000)
    args = parser.parse_args()
    torch.manual_seed(1)
    for T in [int(x) for x in args.horizons.split(",")]:
        v_star, Q = bayes_optimal_value(T)
        print(f"\nT={T}  V* = {v_star:.6f}", flush=True)
        ref = (T, v_star, CountPolicy("dp", T, Q))
        results = [(kind, *evaluate(CountPolicy(kind, T, Q), ref, 0, 0)) for kind in ["dp", "greedy", "kg", "thompson"]]
        results.append(("sgd greedy (I=0)", *evaluate(R2Policy("c", T), ref, args.eval_n, 3)))
        for iface in args.ifaces.split(","):
            policy = train(iface, ref, args)
            results.append((f"R2 ({iface})", *evaluate(policy, ref, args.eval_n, 3)))
            if iface == "b" and T <= 20:
                count_recovery(policy, T)
        print(f"\nT={T} results (gap = V* - E[return]; se 0 = exact)")
        for name, gap, se in results:
            print(f"  {name:<20} gap {gap:+.6f} ± {se:.6f}", flush=True)


if __name__ == "__main__":
    main()
