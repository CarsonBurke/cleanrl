"""Meta-train the toy rule (toy.py) with v9's truncated estimator vs lifetime-level ES estimators.

One meta-step = every one of P staggered workers runs one rollout and one write, then one meta-update.
First lifetimes are cut to (k+1)/P of a lifetime (v9's stagger). ES pairs share seeds (common random numbers)
and stage; TBPTT workers are 16 independent agents at 16 stages.

usage: meta.py METHOD [--K 4] [--steps 3000] [--lr 0.02] [--sigma 0.1] [--keys sched|all] [--seed 0]
METHOD in tbptt, nres_frozen, nres_online, pes, hybrid
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy import D, N, REWARD_NOISE, T, bt, evaluate, fresh_state, init_theta, logp, reward, write  # noqa: E402

P = 16


def paired_rollout(state, gen, pairs):
    """rollout() with noise shared by the two members of each pair when `pairs` (CRN)."""
    B = state["w"].shape[0]
    n = B // 2 if pairs else B
    zeta, xi, nz = (torch.randn(n, N, D, generator=gen), torch.randn(n, N, D, generator=gen),
                    torch.randn(n, N, generator=gen))
    if pairs:
        zeta, xi, nz = (x.repeat_interleave(2, 0) for x in (zeta, xi, nz))
    wt = state["w"][:, None] + state["log_sig"].exp()[:, None, None] * zeta
    a = wt + state["rho"].exp()[:, None] * xi
    r = reward(a) + REWARD_NOISE * nz
    return {"zeta": zeta, "a": a, "adv": r - r.mean(1, keepdim=True), "r": r}


def paired_fresh(B, gen, pairs):
    s = fresh_state(B // 2 if pairs else B, gen)
    return {k: v.repeat_interleave(2, 0) for k, v in s.items()} if pairs else s


def select(state, mask, fresh):
    return {k: torch.where(mask.view(-1, *[1] * (v.dim() - 1)), fresh[k], v) for k, v in state.items()}


def flat_keys(th, keys):
    return torch.cat([th[k].reshape(-1) for k in keys])


def batched(th, vecs, keys):
    """Per-worker thetas: th with `keys` replaced by rows of vecs (B, dim)."""
    out, i = dict(th), 0
    for k in keys:
        n = th[k].numel()
        out[k] = vecs[:, i:i + n].reshape(vecs.shape[0], *th[k].shape)
        i += n
    return out


def tbptt_grads(history, data_now, keys, K, workers, dims):
    """v9's estimator per worker: grad of -A log pi(next rollout) through the last <=K writes, summed over the
    snapshots that made them. Returns (P, dim) flat gradients and a validity mask."""
    grads, valid = torch.zeros(P, dims), torch.zeros(P, dtype=torch.bool)
    for w in workers:
        chain = history[w][-K:]
        if not chain:
            continue
        state = {k: v[w:w + 1] for k, v in chain[0]["before"].items()}
        leaves = []
        for entry in chain:
            th = {k: (v.detach().clone().requires_grad_() if k in keys else v) for k, v in entry["th"].items()}
            leaves.append(th)
            state = write(th, state, entry["data"])
        now = {k: v[w:w + 1] for k, v in data_now.items()}
        loss = -(now["adv"] * logp(state, now)).mean()
        gs = torch.autograd.grad(loss, [th[k] for th in leaves for k in keys], allow_unused=True)
        flat = torch.zeros(dims)
        for j, g in enumerate(gs):
            if g is not None:
                k = keys[j % len(keys)]
                off = sum(chain[0]["th"][kk][0].numel() if chain[0]["th"][kk].dim() > 2 and kk == "sched" else chain[0]["th"][kk].numel() for kk in keys[:keys.index(k)])
                flat[off:off + g.numel()] += g.reshape(-1)
        if torch.isfinite(flat).all() and flat.norm() > 0:
            grads[w], valid[w] = flat, True
    return grads, valid


def unit_mean(grads, valid):
    n = grads.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return (grads / n)[valid].mean(0) if valid.any() else torch.zeros(grads.shape[1])


def run(method, K=4, steps=3000, lr=0.02, sigma=0.1, keys="sched", seed=0, eval_every=250, eval_M=1024,
        trunk=True, log=print):
    torch.manual_seed(seed)
    th = init_theta(trunk=trunk)
    all_keys = list(th)
    es_keys = {"tbptt": [], "hybrid": ["sched"]}.get(method, ["sched"] if keys == "sched" else all_keys)
    tb_keys = {"tbptt": ["sched"] if keys == "sched" else all_keys,
               "hybrid": [k for k in all_keys if k != "sched"]}.get(method, [])
    opt_keys = es_keys + [k for k in tb_keys if k not in es_keys]
    params = {k: th[k].clone().requires_grad_() for k in opt_keys}
    opt = torch.optim.Adam(params.values(), lr=lr)
    pairs = bool(es_keys)
    gen = torch.Generator().manual_seed(1000 + seed)
    noise_gen = torch.Generator().manual_seed(2000 + seed)
    dim_es = sum(th[k].numel() for k in es_keys)
    npair = P // 2
    stage_of = (torch.arange(P) // 2 * 2 if pairs else torch.arange(P))
    end = ((stage_of + (2 if pairs else 1)) * T // P).clamp(max=T)  # first lifetimes cut (v9 stagger)
    state = paired_fresh(P, gen, pairs)
    eps = torch.randn(npair, dim_es, generator=noise_gen) if dim_es else None
    xi = eps.clone() if eps is not None else None
    base = flat_keys({k: params[k].detach() for k in es_keys}, es_keys).expand(npair, -1).clone() if dim_es else None
    history = [[] for _ in range(P)]
    curve = []

    def current():
        return {**th, **{k: v.detach() for k, v in params.items()}}

    for step in range(steps + 1):
        if step % eval_every == 0:
            lm, fin = evaluate(current(), eval_M, 777)
            curve.append((step, lm.mean().item(), fin.mean().item()))
            log(f"{method} K={K} step {step:5d} J={lm.mean():.3f} final={fin.mean():.3f}")
        if step == steps:
            break
        cur = current()
        if dim_es:
            centre = base if method == "nres_frozen" else flat_keys(cur, es_keys).expand(npair, -1)
            pert = eps * sigma
            per_pair = torch.stack((centre + pert, centre - pert), 1).reshape(P, -1)
            th_w = batched(cur, per_pair, es_keys)
        else:
            th_w = cur
        data = paired_rollout(state, gen, pairs)
        g_total = {}
        if tb_keys:
            grads, valid = tbptt_grads(history, data, tb_keys, K, range(P), sum(th[k].numel() for k in tb_keys))
            direction = unit_mean(grads, valid)
            i = 0
            for k in tb_keys:
                n = th[k].numel()
                g_total[k] = direction[i:i + n].view_as(th[k])  # loss gradient (descent)
                i += n
        if dim_es:
            r = data["r"].mean(1).view(npair, 2)
            score = xi if method == "pes" else eps
            ghat = (score * ((r[:, 0] - r[:, 1]) / (2 * sigma))[:, None]).mean(0)  # ascent direction
            i = 0
            for k in es_keys:
                n = th[k].numel()
                g_total[k] = -ghat[i:i + n].view_as(th[k])
                i += n
        opt.zero_grad()
        for k, p in params.items():
            p.grad = g_total[k].clone()
        opt.step()
        # the executed write, under the per-worker rule that ran (snapshot kept for the TBPTT recompute)
        before = state
        state = write(th_w, state, data)
        snap = th_w
        for w in range(P):
            if tb_keys:
                wsnap = {k: (v[w] if v.dim() > th[k].dim() else v) for k, v in snap.items()}
                history[w].append({"before": {k: v[w:w + 1].detach() for k, v in before.items()}, "th": wsnap,
                                   "data": {k: v[w:w + 1] for k, v in data.items()}})
                history[w] = history[w][-K:]
        if method == "pes" and dim_es:
            new_eps = torch.randn(npair, dim_es, generator=noise_gen)
            eps = new_eps
            xi = xi + new_eps
        done = state["t"] >= end
        if done.any():
            fresh = paired_fresh(P, gen, pairs)
            state = select(state, done, fresh)
            end = torch.where(done, torch.full_like(end, T), end)
            for w in torch.nonzero(done).flatten().tolist():
                history[w] = []
            if dim_es:
                pd = done.view(npair, 2)[:, 0]
                new_eps = torch.randn(npair, dim_es, generator=noise_gen)
                eps = torch.where(pd[:, None], new_eps, eps)
                xi = torch.where(pd[:, None], new_eps, xi)
                base = torch.where(pd[:, None], flat_keys(current(), es_keys).expand(npair, -1), base)
    lm, fin = evaluate(current(), 4096, 999)
    import os
    gains = {}
    if "W1" in th:
        from toy import trunk_gains
        f = torch.tensor([[0.0, -0.5, -0.5, -1.2], [0.5, -0.5, -0.5, -2.0], [1.0, -0.5, -0.5, -3.0]])
        gains = trunk_gains(current(), f).clamp(-3, 3).tolist()
    return {"trunk_log_gains_probe": gains, "trunk_direction_only": os.environ.get("TRUNK_DIRECTION_ONLY") == "1",
            "method": method, "K": K, "lr": lr, "sigma": sigma, "keys": keys, "seed": seed, "curve": curve,
            "J": lm.mean().item(), "final": fin.mean().item(),
            "sched": current()["sched"].tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--keys", default="sched")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.method, a.K, a.steps, a.lr, a.sigma, a.keys, a.seed)
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res))
