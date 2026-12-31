"""
One derived O(p) rule for whole-life squared miss (r = 0, deterministic richer law, no dials):
  Proximal Linearized AdaGrad (2p memory < Adam's 3p; zero r, zero learning rate, zero 1/2,
  zero installed doubt/spread/similarity/split module).

Exact derivation (verified in OnePassLowerAndProx.lean):
  1. Exact per-step AdaGrad regret bound telescopes with unique optimal step constant
       c_l* = D_l / sqrt(2) = sqrt(3/4 * v_l)
     where D_l = sqrt(E[(theta* - theta_0)^2]) = sqrt(3/2 * v_l) is the exact prior RMS distance
     from the problem's own prior variances v_1 = 1.5^2/24, v_2 = 1/64 (theta* ~ N(0, v_l),
     theta_0 ~ N(0, v_l/2)).
  2. Exact linearized proximal minimization on row t's squared miss:
       theta_t = argmin_theta { 0.5 ||theta - theta_{t-1}||_{W_t^{-1}}^2
                                + 0.5 ||e_t - J_t (theta - theta_{t-1})||^2 }
     with W_{t,ii} = c_l* / sqrt(sum_{s=1}^t g_{s,i}^2), solved exactly in closed form via 18x18
     Woodbury:
       dtheta_t = W_t J_t' (I_o + J_t W_t J_t')^{-1} e_t.
     Dimensionally exact (J W J' is strictly dimensionless), strictly tighter than explicit AdaGrad
     on every row, and caps row-1 overshoot automatically without any clip or schedule.
  3. Any split of miss into "not learnt yet" vs "can't be said" is ONLY MEASURED via the emergent
     repair fraction tr(S (I+S)^{-1}) / o and step scale mean(W_t), never installed.

Pre-registered guesses (written before running):
  1. Lived 0-2 (Adam bar .0198, .0154, .0196; polyak .0238, .0161, .0207; reread .007-.023):
     prox_adagrad lands in [.014, .024] (matching/beating Adam on >= 2 of 3, still ~1.5-3x above
     reread-all by diag_anisotropy_lower_bound).
  2. Lived 3 (Adam .0678, polyak .1352): prox_adagrad crushes polyak's bounce, landing in [.055, .085].
  3. Random 0-3 (Adam .0119, .0130, .0106, .0089; polyak .0091, .0088, .0086, .0088; floor .004):
     prox_adagrad beats BOTH Adam and polyak on all 4 lives, landing in [.0050, .0080].
  4. Measured emergent split: repair fraction starts > 0.3 early and drops < 0.05 late; late mean(w)
     is strictly smaller on lived 3 than on lived 0-2 and random.
"""

import math
import time
import numpy as np
import torch

HOME = "/var/tmp/oab/lead"
dev = torch.device("cuda")


def assert_woodbury_exact():
    """Verify 18x18 Woodbury proximal step matches full p x p solve (W^{-1} + J'J)^{-1} J'e to < 1e-6."""
    gen = torch.Generator(dev).manual_seed(7)
    k, h, o = 8, 6, 4
    W = torch.randn(h, k, generator=gen, device=dev, dtype=torch.float64) * 0.3
    V = torch.randn(o, h + 1, generator=gen, device=dev, dtype=torch.float64) * 0.3
    x = torch.randn(k, generator=gen, device=dev, dtype=torch.float64)
    y = torch.randn(o, generator=gen, device=dev, dtype=torch.float64)
    wW = torch.rand(h, k, generator=gen, device=dev, dtype=torch.float64) * 0.2 + 0.05
    wV = torch.rand(o, h + 1, generator=gen, device=dev, dtype=torch.float64) * 0.2 + 0.05

    a = torch.tanh(W @ x)
    b = torch.cat((a, torch.ones(1, device=dev, dtype=torch.float64)))
    e = y - V @ b
    ap = 1.0 - a * a
    Vh = V[:, :h]

    # Fast o x o Woodbury
    s_x = (wW * (x * x)[None, :]).sum(-1) * (ap * ap)
    S = (Vh * s_x[None, :]) @ Vh.T + torch.diag((wV * (b * b)[None, :]).sum(-1))
    al = torch.linalg.solve(S + torch.eye(o, device=dev, dtype=torch.float64), e)
    dV_fast = wV * (al[:, None] * b[None, :])
    dW_fast = wW * (((Vh.T @ al) * ap)[:, None] * x[None, :])

    # Direct full p x p solve
    J1 = ((Vh * ap[None, :])[:, :, None] * x[None, None, :]).reshape(o, h * k)
    J2 = torch.kron(torch.eye(o, device=dev, dtype=torch.float64), b[None, :])
    J = torch.cat((J1, J2), dim=1)
    w_all = torch.cat((wW.reshape(-1), wV.reshape(-1)))
    d_full = torch.linalg.solve(torch.diag(1.0 / w_all) + J.T @ J, J.T @ e)
    d_fast = torch.cat((dW_fast.reshape(-1), dV_fast.reshape(-1)))
    err = (d_fast - d_full).abs().max().item()
    assert err < 1e-10, f"Woodbury mismatch: {err}"


def main():
    assert_woodbury_exact()
    t0 = time.time()
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(1)
    names = open(f"{HOME}/lives_nat.txt").read().split()
    h = 64
    norm = lambda z: (z - z[:60000].mean(0)) / z[:60000].std(0).clamp_min(1e-8)
    X, Y = [], []
    for n in names:
        q = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R, Sn = (q[c][:70000].double().to(dev) for c in ("S", "A", "R", "Sn"))
        X.append(norm(torch.cat((S, A), 1)).float())
        Y.append(norm(torch.cat((Sn - S, R[:, None]), 1)).float())
    k, o, v1, v2 = 24, 18, 1.5 ** 2 / 24, 1.0 / h
    Wt = torch.randn(h, k, device=dev) * v1 ** 0.5
    Vt = torch.randn(o, h + 1, device=dev) * v2 ** 0.5
    one = torch.ones(70000, 1, device=dev)
    for _ in range(len(names)):
        x = torch.randn(70000, 23, device=dev)
        f = torch.tanh(torch.cat((x, one), 1) @ Wt.T) @ Vt[:, :h].T + Vt[:, h]
        X.append(x)
        Y.append((f - f.mean(0)) / f.std(0) + 0.004 ** 0.5 * torch.randn_like(f))
    X = torch.cat((torch.stack(X), one.expand(2 * len(names), -1, -1)), 2)
    Y = torch.stack(Y)
    G = len(X)

    # Exact initial weights identical to lived_adam_v1.py
    W = (torch.randn(h, k, device=dev) * (v1 / 2) ** 0.5).expand(G, h, k).clone()
    V = (torch.randn(o, h + 1, device=dev) * (v2 / 2) ** 0.5).expand(G, o, h + 1).clone()
    SW = torch.zeros_like(W)
    SV = torch.zeros_like(V)

    # Exact derived regret-optimal constants c_l* = D_l / sqrt(2) = sqrt(3/4 * v_l)
    c1 = math.sqrt(0.75 * v1)
    c2 = math.sqrt(0.75 * v2)
    eye_o = torch.eye(o, device=dev).unsqueeze(0)
    future = slice(60000, 70000)

    def eval_net(W_v, V_v):
        a = torch.tanh(X[:, future] @ W_v.mT)
        p = a @ V_v[:, :, :h].mT + V_v[:, :, h][:, None, :]
        return ((Y[:, future] - p).square().mean(1) / Y[:, future].var(1)).mean(-1).cpu().numpy()

    def step_prox_adagrad(W_v, V_v, SW_v, SV_v, x, y):
        a = torch.tanh((W_v * x[:, None, :]).sum(-1))
        b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
        e = y - (V_v @ b[:, :, None])[:, :, 0]
        ap = 1.0 - a * a
        Vh = V_v[:, :, :h]

        gV = e[:, :, None] * b[:, None, :]
        gW = ((Vh.mT @ e[:, :, None])[:, :, 0] * ap)[:, :, None] * x[:, None, :]
        SW_v = SW_v + gW * gW
        SV_v = SV_v + gV * gV

        wW = c1 / (SW_v.sqrt() + 1e-12)
        wV = c2 / (SV_v.sqrt() + 1e-12)

        x2 = x * x
        s_x = (wW * x2[:, None, :]).sum(-1) * (ap * ap)
        S_mat = (Vh * s_x[:, None, :]) @ Vh.mT + torch.diag_embed((wV * (b * b)[:, None, :]).sum(-1))
        M = S_mat + eye_o
        al = torch.linalg.solve(M, e[:, :, None])[:, :, 0]

        dV = wV * (al[:, :, None] * b[:, None, :])
        dW = wW * (((Vh.mT @ al[:, :, None])[:, :, 0] * ap)[:, :, None] * x[:, None, :])
        W_v = W_v + dW
        V_v = V_v + dV

        # Diagnostic only (never fed back!): emergent fractional repair on row t
        # Since e_post = M^{-1} e = al, fractional linear repair = 1 - ||al||^2 / ||e||^2
        rep_e = 1.0 - al.square().sum(-1) / e.square().sum(-1).clamp_min(1e-12)
        return W_v, V_v, SW_v, SV_v, rep_e

    fast = torch.compile(step_prox_adagrad)
    looks = []
    rep_acc = torch.zeros(G, device=dev)
    rep_cnt = 0
    marks = {1000, 5000, 15000, 30000, 60000}

    with torch.no_grad():
        for i in range(60000):
            W, V, SW, SV, rep_e = fast(W, V, SW, SV, X[:, i], Y[:, i])
            rep_acc += rep_e
            rep_cnt += 1
            if i + 1 >= 56000 and (i + 1) % 1000 == 0:
                looks.append(eval_net(W, V))
            if (i + 1) in marks:
                cur = eval_net(W, V)
                rep_m = (rep_acc / rep_cnt).cpu().numpy()
                wW_m = (c1 / (SW.sqrt() + 1e-12)).mean((-1, -2)).cpu().numpy()
                wV_m = (c2 / (SV.sqrt() + 1e-12)).mean((-1, -2)).cpu().numpy()
                print(f"\n--- rows={i + 1} (elapsed={time.time() - t0:.1f}s) ---", flush=True)
                for g in range(G):
                    lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
                    print(f"  {lbl} | fut={cur[g]:.4f} | repair_frac={rep_m[g]:.4f} | wW={wW_m[g]:.5f} wV={wV_m[g]:.5f}", flush=True)
                rep_acc.zero_()
                rep_cnt = 0

    m = np.mean(looks, 0)
    print(f"\n=== FINAL (5-look mean 56k..60k, elapsed={time.time() - t0:.1f}s) ===", flush=True)
    print("  Bars: Adam lived [.0198, .0154, .0196, .0678], random [.0119, .0130, .0106, .0089]; "
          "polyak lived [.0238, .0161, .0207, .1352], random [.0091, .0088, .0086, .0088]; reread [.007-.023]", flush=True)
    for g in range(G):
        lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
        print(f"  {lbl} | prox_adagrad={m[g]:.4f}", flush=True)


if __name__ == "__main__":
    main()
