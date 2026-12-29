"""Can one shared memory give FINISHED lessons for free? (Neon's joint solve, tested on features we already have)

Keep a critic's last hidden layer phi(s) (+1) as it is; drop its output weights. From the lived rows keep two matrices
and a vector: G = mean phi phi' (end states of each course included: this makes the chain a contraction on every data
set, Neon), B = mean phi phi(s')', c = mean phi r. Then w_1 = G^-1 c, w_h = G^-1 (c + B w_{h-1}): every reach at once, no
moving lesson, no step size. Rank-one updates would keep it online; here it is summed over the first n rows.
Features: 'blind' the whole-life critic of 50103 (C/S .98 at k=10), asked at 500 turns to go; 'all' (50108, .98), 'M' and
'R' (50117: .76, .67), asked at h=10; 'birth' the same net before any learning.
Solved in float64; directions of G below 1e-12 of its largest are dropped (rounding, not a tuned ridge).
Reading (median C/S at k=10, 900k rows): blind <= .75: its features held the answer and only the lesson was at fault.
blind >= .9: the features themselves are too coarse. Guesses: blind .8 (50% in .7-.9), all .72, M .68, R .63, birth >= .95.
"""
import time

import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss
import short_horizon_td_v1 as sh

t0, L, HM, root = time.time(), fa.L_N, 10, fa.SAVE_ROOT


def hidden(net, x):
    Ws, bs, lw, lb = net
    for i in range(len(lw)):
        x = torch.bmm(x, Ws[i]) + bs[i]
        x = x - x.mean(-1, keepdim=True)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * lw[i] + lb[i]
        x = x * torch.sigmoid(x)
    return torch.cat((x, torch.ones_like(x[..., :1])), -1)


def feats(P, lay, extra):
    net = [[w.double() for w in ws] for ws in lay.unpack(P)]
    return lambda z: hidden(net, torch.cat((z.double(), extra.expand(*z.shape[:2], -1)), -1))


@torch.no_grad()
def main():
    data, _ = fa.load_cache(1000)
    S, SN = (miss.norm(data[k][:, :900].reshape(L, -1, fa.O_DIM)).view(L, 900, fa.H_EP, -1) for k in ("S", "SN"))
    R = data["R"][:, :900].reshape(L, 900, fa.H_EP).double()
    load = lambda f: torch.load(f"{root}/{f}", map_location=fa.DEV, weights_only=False)
    pre = fa.precompute_grade_body_landings(miss.live, load("frozen_actor_td_1M.pt")["body_fresh"].to(fa.DEV), {k: miss.gb[k] for k in (1, 3, 10)})
    A, sho, mr = load("scored_td_v1.pt")["avg"], load("short_horizon_td_v1.pt")["avg"], load("mix_rest_more_shared_v1.pt")
    nv, x10 = sh.LAY_V.total, sh.feat(torch.full((1, 1, 1), 10.0, device=fa.DEV)).double()
    birth = fa.make_flat_mlp_params(L, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, [600300 + i for i in range(L)])[1].detach()
    arms = {
        "blind": feats(A[:L, : fa.LAY_VA.total].contiguous(), fa.LAY_VA, torch.full((1, 1, 1), 500 / fa.H_EP, device=fa.DEV).double()),
        "all": feats(sho[:L, :nv].contiguous(), sh.LAY_V, x10),
        "M": feats(mr[:L].contiguous(), sh.LAY_V, x10),
        "R": feats(mr[L:].contiguous(), sh.LAY_V, x10),
        "birth": feats(birth.contiguous(), sh.LAY_V, x10),
    }
    for nm, phi in arms.items():
        G = B = c = 0.0
        for e in range(0, 900, 10):
            f, fn, r = phi(S[:, e : e + 10].reshape(L, -1, fa.O_DIM)), phi(SN[:, e : e + 10].reshape(L, -1, fa.O_DIM)), R[:, e : e + 10].reshape(L, -1, 1)
            end = fn.view(L, 10, fa.H_EP, -1)[:, :, -1]
            G, B, c = G + f.mT @ f + end.mT @ end, B + f.mT @ fn, c + f.mT @ r
            if e + 10 not in (10, 100, 900):
                continue
            ev, Q = torch.linalg.eigh(G)
            keep = ev > 1e-12 * ev[:, -1:]
            inv = Q @ (torch.where(keep, 1 / ev.clamp(min=1e-300), 0.0).unsqueeze(-1) * Q.mT)
            w = [torch.zeros_like(c)]
            for _ in range(HM):
                w.append(inv @ (c + B @ w[-1]))
            out = []
            for k in (1, 3, 10):
                rh, ns = pre[k]
                q = rh.double().clone()
                for j in range(k - 1):
                    z = ns[:, :, :, j]
                    q[:, :, :, j] += torch.cat([phi(p) @ w[k - 1 - j] for p in z.reshape(L, -1, fa.O_DIM).split(20000, 1)], 1).reshape(q[:, :, :, j].shape)
                out.append(fa.grade_rollout_stats(miss.gb[k]["Z0"], (q[..., 0] - q[..., 1:].mean(-1)).sum(-1).cpu().numpy())["ratio"])
            print(f"{nm:5s} {(e + 10) * 1000:6d} rows, kept {keep.sum(-1).tolist()} C/S " + " | ".join(f"k={k} {sorted(g)[1] / 2 + sorted(g)[2] / 2:.3f} [" + " ".join(f"{v:.2f}" for v in g) + "]" for k, g in zip((1, 3, 10), out)) + f" ({time.time() - t0:.0f}s)", flush=True)
        torch.save(torch.stack(w[1:]).cpu(), f"{root}/shared_memory_{nm}_v1.pt")


if __name__ == "__main__":
    main()
