"""Can 'agreeing one-step misses' explain critics that are blind k turns ahead? (item 132)

For any critic in a sure body, with S = sum E A^2, C = sum E(B-A)^2, B the act part of the one-step miss d and
m its part known before the act:  L = sum E d^2 = sum E m^2 + sum E B^2 >= C/(k-1) + (sqrt S - sqrt C)^2.
Fixed before the run: if L/S at k=10 is under that floor for a critic with C/S near 1, the account is dead there.
If it is above, it is allowed, not proved. Read m2 = sum E m^2 / S against 1/(k-1): near it = misses that
agree along the walk; far above = plain misfit, large misses that partly cancel.
Critics: the live one (step 0 of A_warm, live body) and saved arm B (best of the first member, 100k, fresh body).
Measured on the grading walks (real landings); pay from the body model, its error against real pay printed.
"""
import time

import torch

import frozen_actor_abc_v1 as fa

t0 = time.time()
live = fa.load_4_frozen_lives()
data, gb = fa.load_cache(100)
sv = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_100k.pt", map_location=fa.DEV, weights_only=False)
sm, ss, ym, ys = (live[k] for k in ("sm", "ss", "ym", "ys"))


def norm(s):
    return ((s - sm) / ss).clamp(-10.0, 10.0)


def value(form, P, s, h):
    """V at raw states s [life, n, 17] with h turns left."""
    if h == 0:
        return torch.zeros(s.shape[:2], device=fa.DEV)
    lay = fa.LAY_VA if form == "A" else fa.LAY_VB
    ht = torch.full((*s.shape[:2], 1), float(h), device=fa.DEV)
    f = fa.mlp_fwd_only(*lay.unpack(P), torch.cat((norm(s), ht / fa.H_EP if form == "A" else fa.phi_h_torch(ht)), -1))
    return (h * f if form == "A" else f).squeeze(-1)


@torch.no_grad()
def run(name, form, P, body, grades, c0=0.0):
    lay = fa.LAY_BODY.unpack(body)

    def pay(s, a):
        return (fa.mlp_fwd_only(*lay, torch.cat((norm(s), a), -1)) * ys + ym)[..., fa.O_DIM]

    for k in (3, 10, 100, 1000):
        S = torch.as_tensor(gb[k]["S"], device=fa.DEV, dtype=torch.float32)
        A = torch.as_tensor(gb[k]["A"], device=fa.DEV, dtype=torch.float32)
        sh = S.shape[:3]
        s = S.reshape(fa.L_N, -1, k, fa.O_DIM)
        a = A.reshape(fa.L_N, -1, k, fa.A_DIM)
        L = torch.zeros(fa.L_N, device=fa.DEV, dtype=torch.float64)
        for j in range(k):
            h = k - j
            nxt = value(form, P, s[:, :, j + 1], h - 1) if h > 1 else 0.0
            d = pay(s[:, :, j], a[:, :, j]) + nxt - value(form, P, s[:, :, j], h) - c0
            L += d.double().square().mean(1)
        rows = slice(fa.H_EP - k, fa.H_EP)
        ds = data["S"][:, :, rows].reshape(fa.L_N, -1, fa.O_DIM)
        da = data["A"][:, :, rows].reshape(fa.L_N, -1, fa.A_DIM)
        perr = (pay(ds, da) - data["R"][:, :, rows].reshape(fa.L_N, -1)).double().square().mean(1) * k
        g = grades[k]
        SA = torch.as_tensor(g["S_A"], device=fa.DEV, dtype=torch.float64)
        c = torch.as_tensor(g["ratio"], device=fa.DEV, dtype=torch.float64).clamp_min(0)
        sx = torch.as_tensor(g["S_X"], device=fa.DEV, dtype=torch.float64)
        floor = c / (k - 1) + (1 - c.sqrt()).square()
        f = lambda x: "[" + " ".join(f"{v:9.3g}" for v in x.tolist()) + "]"
        print(f"{name} k={k} n={sh}: C/S {f(c)} S {f(SA)}\n   L/S {f(L / SA)} floor {f(floor)}\n"
              f"   B2/S {f(sx / SA)} m2/S {f((L - sx) / SA)} 1/(k-1) {1 / (k - 1):.3g} pay-model/S {f(perr / SA)}", flush=True)


if __name__ == "__main__":
    run("live", "A", live["v_P0"], live["body_P0"], sv["grades"]["A_warm"][0])
    run("armB", "B", sv["vB_f0"].to(fa.DEV), sv["body_fresh"].to(fa.DEV), sv["grades"]["B"]["best"],
        sv["c0_f0"].to(fa.DEV)[:, None])
    print(f"{time.time() - t0:.1f}s")
    sv = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)
    run("armB-1M", "B", sv["vB_f0"].to(fa.DEV), sv["body_fresh"].to(fa.DEV), sv["grades"]["B"]["best"],
        sv["c0_f0"].to(fa.DEV)[:, None])
