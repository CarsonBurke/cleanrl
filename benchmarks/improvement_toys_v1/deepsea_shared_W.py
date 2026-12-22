"""Toy 7: does hypothesis testing emerge from one objective, the learner's own prediction of its final performance?

DeepSea from toy 3 (random right action per cell, right costs 0.01/L, treasure +1, reward noise sd 1). Each lifetime is one
independent learner; lifetimes are parallel copies for statistics only (batched with bmm, nothing shared). Episodes are the
learner's unit of time; the score is the exact value J(pi) of the commit policy at the end of the budget.

One MLP trunk on (one-hot row, one-hot col) -- no moves_right feature, so the treasure is not predictable from features --
with heads:
  Q(s, a)  critic of the commit policy, expected-SARSA on all data (off-policy; expected backups need no IS)
  pi(a|s)  commit policy, mirror-descent improvement on Q: KL(p* || pi), p* ∝ pi exp(alpha (Q - V))
  mu(a|s)  practice policy, acts in the mu arms
  R        learner-time value head on the start state + budget fraction, W_k = Vhat_k(start) + R_k, R = 0 at the end
Learner-time TD: R_k <- dJhat_k + R_{k+1}, dJhat_k = Vhat_{k+1}(start) - Vhat_k(start), each value with the weights of its
own time (the episode boundaries are the only evaluation points, so every weight change -- critic, commit, practice and R
itself -- lies between two of them and sum_k c_k = W_N - W_0 exactly). Practice credit for episode k:
c_k = W_{k+1} - W_k (= the TD error), centred and divided by a running RMS, applied by REINFORCE over the episode's actions.
Credit for episode k only exists at the start of k+1, so its REINFORCE gradient and the TD gradient of R_k are taken at a
snapshot of theta_k (exactly on-policy for mu_k, exactly the prediction R_k was) and added to iteration k+1's update.

Arms (same env and init seeds): on_policy (mu = pi / temp), dithering (epsilon-greedy around argmax pi), null_credit (mu by
REINFORCE on i.i.d. N(0,1) credit: separates what the credit does from what off-commit data and the trunk-sharing do), dJ_only (c = dJhat),
dW_shared (R head on the shared trunk; its TD gradient shapes the trunk), dW_detached (same head on stop-grad trunk features:
reads the learner's state, does not shape it), dW_private (separate MLP on the same raw inputs: start features + budget, so
it can only learn a function of time), psrl (conjugate PSRL of deepsea_final.py, scale only).
Single-policy arms (no practice head; pi / temp acts and is the commit, so the critic stays on the commit's path): the dense
dJ part of dW is the on_policy critic-advantage update, the remainder enters as an episode-level REINFORCE term on pi with
credit dR_k = R_{k+1} - R_k (own-time weights, normalized, --r-coef): dW_single_shared / dW_single_detached (R head with / without
gradients into the trunk), null_single (same term with i.i.d. N(0,1) credit).
Emergent-behaviour diagnostics per quarter of the budget: practice persistence (mean run length of consecutive episodes whose
visited-cell indicators have cosine >= 0.9), the same restricted to episodes off the commit's greedy path, practice entropy,
and regression-then-gain (commit J drops > 0.1 below some earlier value, then later exceeds that value by > 0.3).
"""
import argparse
import json
from pathlib import Path

import torch

import deepsea_final as ds

ARMS = ["on_policy", "dithering", "null_credit", "dJ_only", "dW_shared", "dW_detached", "dW_private", "psrl"]
SINGLE_ARMS = ["null_single", "dW_single_shared", "dW_single_detached"]
P = argparse.ArgumentParser()
P.add_argument("--sizes", type=int, nargs="+", default=[10, 20])
P.add_argument("--budgets", type=int, nargs="+", default=[1000, 2000], help="episodes per lifetime, one per size")
P.add_argument("--lifetimes", type=int, default=512)
P.add_argument("--noise", type=float, default=1.0)
P.add_argument("--hidden", type=int, default=64)
P.add_argument("--r-hidden", type=int, default=32)
P.add_argument("--lr", type=float, default=1e-3, help="Adam lr of trunk, Q and pi")
P.add_argument("--mu-lr", type=float, default=1e-3, help="Adam lr of the practice head (Adam makes it, not the loss weight, the head's speed)")
P.add_argument("--r-lr", type=float, default=1e-3, help="Adam lr of the R head / private R net")
P.add_argument("--updates", type=int, default=8, help="minibatch steps per episode")
P.add_argument("--batch", type=int, default=128, help="uniform replay samples per minibatch, plus the latest episode")
P.add_argument("--alpha", type=float, default=1.0, help="commit improvement step, p* ∝ pi exp(alpha (Q - V))")
P.add_argument("--on-temp", type=float, default=1.0, help="on_policy: mu = softmax(pi logits / temp)")
P.add_argument("--epsilon", type=float, default=0.1, help="dithering: epsilon-greedy around argmax pi")
P.add_argument("--beta", type=float, default=1.0, help="weight of the practice REINFORCE loss (sets its share of the trunk)")
P.add_argument("--r-weight", type=float, default=1.0, help="weight of the R TD loss (sets its share of the trunk)")
P.add_argument("--norm-rate", type=float, default=0.02, help="EMA rate of the credit mean / RMS")
P.add_argument("--r-coef", type=float, default=1.0, help="single-policy arms: weight of the episode-level REINFORCE term on pi with credit dR")
P.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS + SINGLE_ARMS)
P.add_argument("--out", default="benchmarks/improvement_toys_v1/results/deepsea_shared_W.json")
ARGS = P.parse_args()
DEV = "cuda"
MU_ARMS = ("null_credit", "dJ_only", "dW_shared", "dW_detached", "dW_private")
W_ARMS = ("dW_shared", "dW_detached", "dW_private", "dW_single_shared", "dW_single_detached")
ON_ARMS = ("on_policy", *SINGLE_ARMS)  # pi / temp acts


def init_params(B, D, H, Hr, gen):
    def he(i, o, scale=1.0):
        return torch.randn(B, i, o, device=DEV, generator=gen) * (2.0 / i) ** 0.5 * scale

    def z(*s):
        return torch.zeros(B, *s, device=DEV)

    p = {"W1": he(D, H), "b1": z(1, H), "W2": he(H, H), "b2": z(1, H),
         "Wq": he(H, 2, 0.1), "bq": z(1, 2), "Wpi": z(H, 2), "bpi": z(1, 2), "Wmu": z(H, 2), "bmu": z(1, 2),
         "rW1": he(H + 1, Hr, 0.5), "rb1": z(1, Hr), "rW2": z(Hr, 1), "rb2": z(1, 1),
         "pW1": he(D, H), "pb1": z(1, H), "pW2": he(H, H), "pb2": z(1, H),  # private R net: own trunk ...
         "prW1": he(H + 1, Hr, 0.5), "prb1": z(1, Hr), "prW2": z(Hr, 1), "prb2": z(1, 1)}  # ... and own head
    return {k: v.requires_grad_() for k, v in p.items()}


def trunk(p, x, pre=""):
    h = torch.relu(torch.baddbmm(p[pre + "b1"], x, p[pre + "W1"]))
    return torch.relu(torch.baddbmm(p[pre + "b2"], h, p[pre + "W2"]))


def head(p, h, name):
    return torch.baddbmm(p["b" + name], h, p["W" + name])


class Learner:
    def __init__(self, arm, env, N, gen_init, gen):
        self.arm, self.env, self.N, self.gen = arm, env, N, gen
        B, L = env.T, env.L
        self.B, self.L = B, L
        eye = torch.eye(L, device=DEV)
        rr, cc = torch.meshgrid(torch.arange(L, device=DEV), torch.arange(L, device=DEV), indexing="ij")
        self.feat = torch.cat([eye[rr.flatten()], eye[cc.flatten()]], 1)  # (L*L, 2L), cell = row * L + col
        self.grid_x = self.feat[None].expand(B, -1, -1)
        self.start_x = self.feat[:1][None].expand(B, -1, -1)
        self.p = init_params(B, 2 * L, ARGS.hidden, ARGS.r_hidden, gen_init)
        groups = {"base": [], "mu": [], "r": []}
        for k, v in self.p.items():
            groups["mu" if k in ("Wmu", "bmu") else "r" if k.startswith(("r", "p")) else "base"].append(v)
        self.opt = torch.optim.Adam([{"params": groups["base"], "lr": ARGS.lr}, {"params": groups["mu"], "lr": ARGS.mu_lr},
                                     {"params": groups["r"], "lr": ARGS.r_lr}])
        cap = N * L
        self.buf_cell = torch.zeros(B, cap, dtype=torch.long, device=DEV)
        self.buf_next = torch.zeros(B, cap, dtype=torch.long, device=DEV)
        self.buf_a = torch.zeros(B, cap, dtype=torch.long, device=DEV)
        self.buf_r = torch.zeros(B, cap, device=DEV)
        self.n = 0
        self.c_m = torch.zeros(B, device=DEV)
        self.c_v = torch.zeros(B, device=DEV)
        self.c_t = 0
        self.snap_err = torch.zeros((), device=DEV)

    # values of the learner's state ------------------------------------------------------------------------------------
    def R(self, p, k):
        tf = k / self.N
        budget = torch.full((self.B, 1, 1), tf, device=DEV)
        if self.arm == "dW_private":
            h, pre = trunk(p, self.start_x, "p"), "pr"
        else:
            h, pre = trunk(p, self.start_x), "r"
            if self.arm in ("dW_detached", "dW_single_detached"):
                h = h.detach()
        z = torch.tanh(torch.baddbmm(p[pre + "b1"], torch.cat([h, budget], 2), p[pre + "W1"]))
        return torch.baddbmm(p[pre + "b2"], z, p[pre + "W2"]).view(-1) * (1.0 - tf)

    def V(self, p):
        h = trunk(p, self.start_x)
        return (torch.softmax(head(p, h, "pi"), -1) * head(p, h, "q")).sum(-1).view(-1)

    def W(self, p, k):
        return self.V(p) + self.R(p, k)

    def commit_probs(self):  # (B, L, L, 2)
        h = trunk(self.p, self.grid_x)
        return torch.softmax(head(self.p, h, "pi"), -1).view(self.B, self.L, self.L, 2)

    # acting -----------------------------------------------------------------------------------------------------------
    def rollout(self):
        B, L, env, gen = self.B, self.L, self.env, self.gen
        rows = torch.arange(B, device=DEV)
        col = torch.zeros(B, dtype=torch.long, device=DEV)
        cells, acts, rews, nexts, ents = [], [], [], [], []
        for row in range(L):
            cell = row * L + col
            h = trunk(self.p, self.feat[cell][:, None])
            if self.arm == "dithering":
                greedy = head(self.p, h, "pi")[:, 0].argmax(-1)
                rand = torch.rand(B, device=DEV, generator=gen) < ARGS.epsilon
                a = torch.where(rand, torch.randint(0, 2, (B,), device=DEV, generator=gen), greedy)
                q = torch.full((B,), ARGS.epsilon / 2, device=DEV)
                ent = -(q * q.log() + (1 - q) * (1 - q).log())
            else:
                logits = head(self.p, h, "pi")[:, 0] / ARGS.on_temp if self.arm in ON_ARMS else head(self.p, h, "mu")[:, 0]
                probs = torch.softmax(logits, -1)
                a = (torch.rand(B, device=DEV, generator=gen) < probs[:, 1]).long()
                ent = -(probs * torch.log_softmax(logits, -1)).sum(-1)
            r = env.mean[rows, row, col, a] + ARGS.noise * torch.randn(B, device=DEV, generator=gen)
            nxt = env.next_col(col, row, a)
            cells.append(cell); acts.append(a); rews.append(r); ents.append(ent)
            nexts.append((row + 1) * L + nxt if row + 1 < L else torch.zeros_like(nxt))
            col = nxt
        ep = {k: torch.stack(v, 1) for k, v in dict(cell=cells, a=acts, r=rews, next=nexts, ent=ents).items()}
        s = slice(self.n, self.n + L)
        self.buf_cell[:, s], self.buf_next[:, s], self.buf_a[:, s], self.buf_r[:, s] = ep["cell"], ep["next"], ep["a"], ep["r"]
        self.n += L
        return ep

    # learning ---------------------------------------------------------------------------------------------------------
    def snapshot_grads(self, snap, prev_ep, k, V_k, V_prev, R_k, W_k, W_prev):
        """Gradients, at theta_{k-1}, of the practice REINFORCE loss for episode k-1 and of R's TD loss for k-1 -> k."""
        loss = 0.0
        if self.arm in MU_ARMS or self.arm in SINGLE_ARMS:
            if self.arm in ("null_credit", "null_single"):  # control: same REINFORCE machinery, credit independent of everything
                c = torch.randn(self.B, device=DEV, generator=self.gen)
            else:
                c = (R_k - (W_prev - V_prev)) if self.arm in SINGLE_ARMS else (W_k - W_prev) if self.arm in W_ARMS else (V_k - V_prev)
            rho = ARGS.norm_rate
            self.c_t += 1
            self.c_m += rho * (c - self.c_m)
            corr = 1 - (1 - rho) ** self.c_t
            self.c_v += rho * ((c - self.c_m / corr) ** 2 - self.c_v)
            adv = ((c - self.c_m / corr) / (self.c_v / corr).clamp(min=1e-12).sqrt()).clamp(-5, 5)
            with torch.no_grad():  # the snapshot must reproduce the own-time V_{k-1} (and W_{k-1} below) exactly
                self.snap_err = torch.maximum(self.snap_err, (self.V(snap) - V_prev).abs().max())
            h = trunk(snap, self.feat[prev_ep["cell"]])
            single = self.arm in SINGLE_ARMS  # single policy: the dR part of dW enters on pi itself, the acting distribution
            logits = head(snap, h, "pi") / ARGS.on_temp if single else head(snap, h, "mu")
            logp = torch.log_softmax(logits, -1).gather(-1, prev_ep["a"][..., None]).squeeze(-1).sum(1)
            loss = loss - (ARGS.r_coef if single else ARGS.beta) * (adv * logp).sum()
        if self.arm in W_ARMS:
            y = (V_k - V_prev) + R_k  # learner-time TD target, both at their own-time weights
            pred = self.R(snap, k - 1)
            loss = loss + ARGS.r_weight * 0.5 * ((pred - y) ** 2).sum()
            with torch.no_grad():
                self.snap_err = torch.maximum(self.snap_err, (pred + self.V(snap) - W_prev).abs().max())
        if not torch.is_tensor(loss):
            return None
        keys = list(snap)
        grads = torch.autograd.grad(loss, [snap[q] for q in keys], allow_unused=True)
        return {q: g for q, g in zip(keys, grads) if g is not None}

    def update(self, extra):
        B, L, n = self.B, self.L, self.n
        for _ in range(ARGS.updates):
            idx = torch.cat([torch.arange(n - L, n, device=DEV), torch.randint(0, n, (ARGS.batch,), device=DEV, generator=self.gen)])
            done = (idx % L == L - 1).float()
            cell, nxt, a, r = self.buf_cell[:, idx], self.buf_next[:, idx], self.buf_a[:, idx], self.buf_r[:, idx]
            m = idx.shape[0]
            h = trunk(self.p, self.feat[torch.cat([cell, nxt], 1)])
            q_all, lp_all = head(self.p, h, "q"), head(self.p, h, "pi")
            q, qn, lp, lpn = q_all[:, :m], q_all[:, m:].detach(), lp_all[:, :m], lp_all[:, m:].detach()
            target = r + (torch.softmax(lpn, -1) * qn).sum(-1) * (1 - done)  # expected SARSA for the commit policy
            loss_q = 0.5 * ((q.gather(-1, a[..., None]).squeeze(-1) - target) ** 2).mean(1).sum()
            qd, lpd = q.detach(), lp.detach()
            adv = qd - (torch.softmax(lpd, -1) * qd).sum(-1, keepdim=True)
            p_star = torch.softmax(lpd + ARGS.alpha * adv, -1)
            loss_pi = (p_star * (torch.log(p_star.clamp(min=1e-30)) - torch.log_softmax(lp, -1))).sum(-1).mean(1).sum()
            self.opt.zero_grad()
            (loss_q + loss_pi).backward()
            if extra:
                for q_, g in extra.items():
                    t = self.p[q_]
                    t.grad = g.clone() if t.grad is None else t.grad + g
            self.opt.step()


def exact_J(env, probs):
    """Exact expected true return of the stochastic commit policy. probs (B, L, L, 2)."""
    B, L = probs.shape[:2]
    pc = torch.zeros(B, L, device=DEV)
    pc[:, 0] = 1
    cols = torch.arange(L, device=DEV)
    right, left = (cols + 1).clamp(max=L - 1).expand(B, L).contiguous(), (cols - 1).clamp(min=0).expand(B, L).contiguous()
    J = torch.zeros(B, device=DEV)
    for row in range(L):
        pr = probs[:, row]
        J += (pc * (pr * env.mean[:, row]).sum(-1)).sum(-1)
        p_right = pr.gather(-1, env.right_action[:, row, :, None]).squeeze(-1)
        pc = torch.zeros_like(pc).scatter_add_(1, right, pc * p_right).scatter_add_(1, left, pc * (1 - p_right))
    return J


def greedy_path(env, policy):  # policy (B, L, L) long -> visited cols (B, L)
    B, L = policy.shape[:2]
    rows = torch.arange(B, device=DEV)
    col = torch.zeros(B, dtype=torch.long, device=DEV)
    out = []
    for row in range(L):
        out.append(col)
        col = env.next_col(col, row, policy[rows, row, col])
    return torch.stack(out, 1)


def regression_then_gain(J, drop=0.1, gain=0.3, chunk=50):
    """Fraction of lifetimes with t1 < t2 < t3: J[t2] < J[t1] - drop and J[t3] > J[t1] + gain. J (B, N)."""
    B, N = J.shape
    suffix_max = torch.cat([J.flip(1).cummax(1).values.flip(1)[:, 1:], torch.full((B, 1), -1e9, device=DEV)], 1)  # max_{t > i}
    t = torch.arange(N, device=DEV)
    event = torch.zeros(B, dtype=torch.bool, device=DEV)
    for s in range(0, N, chunk):
        t1 = t[s:s + chunk]
        mask = (t[None, None] > t1[None, :, None]) & (J[:, None, :] < J[:, s:s + chunk, None] - drop)  # (B, c, N)
        has = mask.any(-1)
        first = mask.int().argmax(-1)  # earliest qualifying t2 leaves the most room for t3
        ok = has & (suffix_max.gather(1, first) > J[:, s:s + chunk] + gain)
        event |= ok.any(1)
    return event.float().mean().item()


def diagnostics(paths, off, ents, J, quarters=4):
    """paths (B, N, L) visited cols, off (B, N) practice path != commit greedy path, ents (B, N) mean practice entropy."""
    B, N, L = paths.shape
    same = (paths[:, 1:] == paths[:, :-1]).float().mean(-1) >= 0.9  # cosine of visited-cell indicators (L ones each)
    out = {"regress_then_gain": regression_then_gain(J)}
    q = N // quarters
    for i in range(quarters):
        s, e = i * q, (i + 1) * q
        breaks = (~same[:, s:e - 1]).float().sum(1)
        o = off[:, s:e]
        link = same[:, s:e - 1] & o[:, 1:] & o[:, :-1]
        starts = o[:, 0].float() + (o[:, 1:] & ~link).float().sum(1)
        out[f"Q{i + 1}"] = {"persist": (q / (1 + breaks)).mean().item(),
                            "persist_off": (o.float().sum(1)[starts > 0] / starts[starts > 0]).mean().item() if (starts > 0).any() else 0.0,
                            "off_commit": o.float().mean().item(), "entropy": ents[:, s:e].mean().item()}
    return out


def checkpoints(N):
    return [N // 10, N // 4, N // 2, 3 * N // 4, N]


def run_learner(arm, L, N):
    env = ds.DeepSea(ARGS.lifetimes, L, torch.Generator(device=DEV).manual_seed(1))
    lr = Learner(arm, env, N, torch.Generator(device=DEV).manual_seed(2), torch.Generator(device=DEV).manual_seed(3))
    B = env.T
    brow = torch.arange(B, device=DEV)
    found = torch.zeros(B, device=DEV)
    J_hist = torch.zeros(B, N + 1, device=DEV)
    paths = torch.zeros(B, N, L, dtype=torch.long, device=DEV)
    off = torch.zeros(B, N, dtype=torch.bool, device=DEV)
    ents = torch.zeros(B, N, device=DEV)
    rec, curve = {}, {}
    snap = prev_ep = V_prev = W_prev = None
    csum = torch.zeros(B, device=DEV)
    for k in range(N + 1):
        with torch.no_grad():  # the learner state at the episode boundary: theta_k
            V_k, R_k = lr.V(lr.p), lr.R(lr.p, k)
            W_k = V_k + R_k
            probs = lr.commit_probs()
            J_hist[:, k] = exact_J(env, probs)
        if k in (N // 4, N // 2):
            rec[k] = {"W": W_k, "V": V_k, "J": J_hist[:, k].clone()}
        if k == 0:
            W_0 = W_k.clone()
        else:
            csum += W_k - W_prev
        if k in checkpoints(N):
            Jk = J_hist[:, k]
            curve[k] = {"solved": (Jk > 0.5).float().mean().item(), "J": Jk.mean().item(), "ever_found": found.mean().item(),
                        "V_bias_now": (V_k - Jk).mean().item(), "W": W_k.mean().item()}
            print(f"L={L} {arm:11s} ep {k:5d} " + " ".join(f"{a} {b:+.3f}" for a, b in curve[k].items()), flush=True)
        if k == N:
            break
        extra = lr.snapshot_grads(snap, prev_ep, k, V_k, V_prev, R_k, W_k, W_prev) if k > 0 else None
        snap = {q: v.detach().clone().requires_grad_() for q, v in lr.p.items()}
        with torch.no_grad():
            ep = lr.rollout()
        cols = ep["cell"] % L
        paths[:, k], ents[:, k] = cols, ep["ent"].mean(1)
        off[:, k] = (cols != greedy_path(env, probs.argmax(-1))).any(1)
        found = torch.maximum(found, ((cols[:, -1] == L - 1) & (ep["a"][:, -1] == env.right_action[:, L - 1, L - 1])).float())
        lr.update(extra)
        prev_ep, V_prev, W_prev = ep, V_k, W_k
    J_final = J_hist[:, N]
    out = {"curve": curve, "diag": diagnostics(paths, off, ents, J_hist[:, 1:]), "bookkeeping_err": (csum - (W_k - W_0)).abs().max().item(),
           "snapshot_err": lr.snap_err.item(), "R_final_mean_abs": R_k.abs().mean().item()}
    for k, r in rec.items():
        out[f"W@{k}"] = {"bias": (r["W"] - J_final).mean().item(), "corr": torch.corrcoef(torch.stack([r["W"], J_final]))[0, 1].item(),
                         "V_bias_final": (r["V"] - J_final).mean().item(), "V_bias_now": (r["V"] - r["J"]).mean().item()}
    return out


def run_psrl(L, N):
    env = ds.DeepSea(ARGS.lifetimes, L, torch.Generator(device=DEV).manual_seed(1))
    gen = torch.Generator(device=DEV).manual_seed(3)
    B = env.T
    b = ds.Beliefs(B, L, ARGS.noise)
    found = torch.zeros(B, device=DEV)
    J_hist = torch.zeros(B, N + 1, device=DEV)
    paths = torch.zeros(B, N, L, dtype=torch.long, device=DEV)
    off = torch.zeros(B, N, dtype=torch.bool, device=DEV)
    rec, curve = {}, {}
    for k in range(N + 1):
        commit, phi = env.plan(b.mean)
        J_hist[:, k] = env.true_return(commit)
        if k in (N // 4, N // 2):
            rec[k] = phi
        if k in checkpoints(N):
            Jk = J_hist[:, k]
            curve[k] = {"solved": (Jk > 0.5).float().mean().item(), "J": Jk.mean().item(), "ever_found": found.mean().item(),
                        "V_bias_now": (phi - Jk).mean().item(), "W": phi.mean().item()}
            print(f"L={L} {'psrl':11s} ep {k:5d} " + " ".join(f"{a} {v:+.3f}" for a, v in curve[k].items()), flush=True)
        if k == N:
            break
        policy, _ = env.plan(b.sample(1, gen))
        path = ds.rollout(env, policy, gen, ARGS.noise)
        ds.observe(b, path)
        cols = torch.stack([c for _, c, _, _, _ in path], 1)
        paths[:, k] = cols
        off[:, k] = (cols != greedy_path(env, commit)).any(1)
        found = torch.maximum(found, ((path[-1][1] == L - 1) & (env.right_action[:, L - 1, L - 1] == path[-1][2])).float())
    J_final = J_hist[:, N]
    out = {"curve": curve, "diag": diagnostics(paths, off, torch.zeros(B, N, device=DEV), J_hist[:, 1:])}
    for k, phi in rec.items():
        out[f"W@{k}"] = {"bias": (phi - J_final).mean().item(), "corr": torch.corrcoef(torch.stack([phi, J_final]))[0, 1].item()}
    return out


def main():
    res = {}
    Path(ARGS.out).parent.mkdir(parents=True, exist_ok=True)
    for L, N in zip(ARGS.sizes, ARGS.budgets):
        for arm in ARGS.arms:
            r = run_psrl(L, N) if arm == "psrl" else run_learner(arm, L, N)
            res[f"L{L}/{arm}"] = r
            d = r["diag"]
            print(f"L={L} {arm:11s} DIAG regress_then_gain {d['regress_then_gain']:.3f} " +
                  " | ".join(f"{q} pers {d[q]['persist']:.2f} pers_off {d[q]['persist_off']:.2f} off {d[q]['off_commit']:.2f} "
                             f"ent {d[q]['entropy']:.2f}" for q in ("Q1", "Q2", "Q3", "Q4")), flush=True)
            print(f"L={L} {arm:11s} W " + " ".join(f"{k} {v}" for k, v in r.items() if k.startswith(("W@", "book", "snap", "R_"))), flush=True)
            Path(ARGS.out).write_text(json.dumps({"args": vars(ARGS), "results": res}, indent=1))


if __name__ == "__main__":
    main()
