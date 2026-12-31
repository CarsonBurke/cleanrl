"""
Prior-Anchored Proximal Kronecker AdaGrad (7,231 floats = 2.67p < Adam's 3.00p = 8,118 floats):
  Exact same derived rule as lived_prox_kron_v1.py, WITH exact prior precision anchoring at t = 0
  (eliminating BOTH the 1e-6 pseudoinverse cutoff AND the unseen-eigenmode step explosion!).

Exact derivation (verified in KroneckerBypassAndWall.lean: prior_anchored_kron_init,
sqrt_prior_subadditive, kron_rank1_cs_cancel, shampoo_opt_constant_min, one_sided_opt_constant_min):
  - Initialize the symmetric Kronecker accumulators at the exact prior-matching identities:
      L_{W,0} = (3*k / (4*v1)) * I_h,   R_{W,0} = (3*h / (4*v1)) * I_k,
      R_{V,0} = (3*o / (4*v2)) * I_{h+1}.
  - At t = 0 (and on any unseen eigenmode), the induced metric equals the EXACT prior precision:
      c_W^{-1} * (L_{W,0}^{1/4} ⊗ R_{W,0}^{1/4}) = (1 / v1) * I_{hk},
      c_V^{-1} * (I_o ⊗ R_{V,0}^{1/2})           = (1 / v2) * I_{o(h+1)}.
  - Strictly positive definite for all t >= 0 (ZERO rel_tol cutoff, ZERO ridge dial, ZERO cross
    terms, ZERO learning rate, ZERO EMA/forgetting dial, ZERO schedule).
  - Strictly tightens the per-step regret energy (1/(S0+S)^alpha <= 1/S^alpha) while adding only
    the exact O(1)-in-T prior term (1/2) ||theta_0 - theta*||_{P_0}^2 to the potential.

Pre-registered guesses (written before running; bars: Adam lived [.0198, .0154, .0196, .0678],
random [.0119, .0130, .0106, .0089]; 20-ep diag Adam [.0169, .0137, .0180, .0349];
prox_kron_v1 [.0159, .0122, .0154, .0751] / 60k [.0135, .0108, .0140, .0415];
full O(p^2) lm_60k [.0071, .0063, .0086, .0192]):
  1. Early/mid convergence on lived 0-3: eliminates v1's wV=1.22 explosion, slashing fut at 5k
     from 0.52 to < 0.15 and at 30k from 0.12 to < 0.030.
  2. Lived 0-2 (5-look mean 56k..60k): beats v1, 1-pass Adam, AND 20-ep multi-pass diag Adam,
     closing 45-65% of the Adam -> lm_60k gap: lived 0 in [.0110, .0145], lived 1 in [.0085, .0115],
     lived 2 in [.0110, .0145].
  3. Lived 3 (5-look mean 56k..60k): beats v1 (.0751) and Adam (.0678), landing in [.035, .062]
     (with 60k / median in [.030, .045]).
  4. Random 0-3 (5-look mean 56k..60k): matches/beats v1 (.0076-.0099), landing in [.0060, .0085].
"""

import math
import time
import numpy as np
import torch

HOME = "/var/tmp/oab/lead"
dev = torch.device("cuda")


def mat_spd_pow(A: torch.Tensor, power: float) -> torch.Tensor:
    """Exact fractional power A^{power} for strictly positive definite A (zero cutoff dial!),
    computed via trace-normalized symmetric eigh (exact identity A^p = tr^p (A/tr)^p)."""
    tr = A.diagonal(dim1=-2, dim2=-1).sum(-1)                           # (G,) strictly > 0
    An = (A / tr[:, None, None]).float()
    An = 0.5 * (An + An.mT)
    evals, evecs = torch.linalg.eigh(An)
    scale = tr.pow(power).float()[:, None]
    return (evecs * (evals.clamp_min(1e-30).pow(power) * scale)[:, None, :]) @ evecs.mT


def assert_prior_and_woodbury_exact():
    """Verify (1) exact prior precision at t = 0 to < 1e-12, and (2) exact o x o Kronecker
    Woodbury step vs full p x p solve to < 1e-10."""
    k, h, o = 24, 64, 18
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    cW = math.sqrt(0.75 * v1) * ((h * k) ** 0.25)
    cV = math.sqrt(0.75 * o * v2)
    l0 = 0.75 * k / v1
    r0 = 0.75 * h / v1
    rho0 = 0.75 * o / v2
    assert abs((cW * (l0 ** -0.25) * (r0 ** -0.25)) - v1) < 1e-12
    assert abs((cV * (rho0 ** -0.5)) - v2) < 1e-12

    gen = torch.Generator(dev).manual_seed(13)
    ks, hs, os_ = 6, 5, 4
    W = torch.randn(hs, ks, generator=gen, device=dev, dtype=torch.float64) * 0.3
    V = torch.randn(os_, hs + 1, generator=gen, device=dev, dtype=torch.float64) * 0.3
    x = torch.randn(ks, generator=gen, device=dev, dtype=torch.float64)
    y = torch.randn(os_, generator=gen, device=dev, dtype=torch.float64)
    AL = torch.randn(hs, hs, generator=gen, device=dev, dtype=torch.float64)
    AL = AL @ AL.T * 0.1 + 0.05 * torch.eye(hs, device=dev, dtype=torch.float64)
    AR = torch.randn(ks, ks, generator=gen, device=dev, dtype=torch.float64)
    AR = AR @ AR.T * 0.1 + 0.05 * torch.eye(ks, device=dev, dtype=torch.float64)
    BR = torch.randn(hs + 1, hs + 1, generator=gen, device=dev, dtype=torch.float64)
    BR = BR @ BR.T * 0.1 + 0.05 * torch.eye(hs + 1, device=dev, dtype=torch.float64)

    a = torch.tanh(W @ x)
    b = torch.cat((a, torch.ones(1, device=dev, dtype=torch.float64)))
    e = y - V @ b
    ap = 1.0 - a * a
    D = V[:, :hs] * ap[None, :]

    sx = (x @ (AR @ x)).item()
    sb = (b @ (BR @ b)).item()
    S = sx * (D @ AL @ D.T) + sb * torch.eye(os_, device=dev, dtype=torch.float64)
    al = torch.linalg.solve(S + torch.eye(os_, device=dev, dtype=torch.float64), e)
    dV_fast = al[:, None] * (BR @ b)[None, :]
    dW_fast = (AL @ (D.T @ al))[:, None] * (AR @ x)[None, :]

    J = torch.cat((torch.kron(D, x[None, :]), torch.kron(torch.eye(os_, device=dev, dtype=torch.float64), b[None, :])), 1)
    H_full = torch.block_diag(
        torch.kron(torch.linalg.inv(AL).contiguous(), torch.linalg.inv(AR).contiguous()),
        torch.kron(torch.eye(os_, device=dev, dtype=torch.float64), torch.linalg.inv(BR).contiguous()),
    )
    d_full = torch.linalg.solve(H_full + J.T @ J, J.T @ e)
    d_fast = torch.cat((dW_fast.reshape(-1), dV_fast.reshape(-1)))
    err = (d_fast - d_full).abs().max().item()
    assert err < 1e-10, f"Woodbury mismatch: {err}"


def main():
    assert_prior_and_woodbury_exact()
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

    # Exact prior-anchored symmetric Kronecker accumulators (7,231 total floats = 2.67p < 3p Adam)
    l0 = 0.75 * k / v1
    r0 = 0.75 * h / v1
    rho0 = 0.75 * o / v2
    LW = l0 * torch.eye(h, device=dev, dtype=torch.float64).expand(G, h, h).clone()
    RW = r0 * torch.eye(k, device=dev, dtype=torch.float64).expand(G, k, k).clone()
    RV = rho0 * torch.eye(h + 1, device=dev, dtype=torch.float64).expand(G, h + 1, h + 1).clone()

    cW = math.sqrt(0.75 * v1) * ((h * k) ** 0.25)
    cV = math.sqrt(0.75 * o * v2)
    eye_o = torch.eye(o, device=dev).unsqueeze(0)
    future = slice(60000, 70000)

    def eval_net(W_v, V_v):
        a = torch.tanh(X[:, future] @ W_v.mT)
        p = a @ V_v[:, :, :h].mT + V_v[:, :, h][:, None, :]
        return ((Y[:, future] - p).square().mean(1) / Y[:, future].var(1)).mean(-1).cpu().numpy()

    def cond_med(A):
        ev = torch.linalg.eigvalsh(0.5 * (A + A.mT))
        med = ev[:, ev.shape[1] // 2].clamp_min(1e-30)
        return (ev[:, -1] / med).cpu().numpy()

    looks = []
    res_rep_acc = torch.zeros(G, device=dev)
    lin_rep_acc = torch.zeros(G, device=dev)
    rep_cnt = 0
    marks = {1000, 5000, 15000, 30000, 60000}

    with torch.no_grad():
        for i in range(60000):
            x = X[:, i]
            y = Y[:, i]
            a = torch.tanh((W * x[:, None, :]).sum(-1))
            b = torch.cat((a, torch.ones_like(a[:, :1])), -1)
            e = y - (V @ b[:, :, None])[:, :, 0]
            ap = 1.0 - a * a
            Vh = V[:, :, :h]
            u = (Vh.mT @ e[:, :, None])[:, :, 0] * ap

            xd = x.double()
            bd = b.double()
            ud = u.double()
            e2 = e.double().square().sum(-1)
            x2 = xd.square().sum(-1)
            u2 = ud.square().sum(-1)

            LW.add_(x2[:, None, None] * (ud[:, :, None] * ud[:, None, :]))
            RW.add_(u2[:, None, None] * (xd[:, :, None] * xd[:, None, :]))
            RV.add_(e2[:, None, None] * (bd[:, :, None] * bd[:, None, :]))

            AL = cW * mat_spd_pow(LW, -0.25)
            AR = mat_spd_pow(RW, -0.25)
            BR = cV * mat_spd_pow(RV, -0.5)

            ARx = (AR @ x[:, :, None])[:, :, 0]
            BRb = (BR @ b[:, :, None])[:, :, 0]
            sx = (x * ARx).sum(-1)
            sb = (b * BRb).sum(-1)
            D = Vh * ap[:, None, :]
            S_mat = sx[:, None, None] * ((D @ AL) @ D.mT) + sb[:, None, None] * eye_o
            M = S_mat + eye_o
            al = torch.linalg.solve(M, e[:, :, None])[:, :, 0]

            V.add_(al[:, :, None] * BRb[:, None, :])
            Dtal = (D.mT @ al[:, :, None])[:, :, 0]
            ALDtal = (AL @ Dtal[:, :, None])[:, :, 0]
            W.add_(ALDtal[:, :, None] * ARx[:, None, :])

            res_rep_acc += 1.0 - al.square().sum(-1) / e.square().sum(-1).clamp_min(1e-12)
            Minv_tr = torch.linalg.solve(M, eye_o).diagonal(dim1=-2, dim2=-1).sum(-1)
            lin_rep_acc += 1.0 - Minv_tr / o
            rep_cnt += 1

            if i + 1 >= 56000 and (i + 1) % 1000 == 0:
                looks.append(eval_net(W, V))
            if (i + 1) in marks:
                cur = eval_net(W, V)
                rrep = (res_rep_acc / rep_cnt).cpu().numpy()
                lrep = (lin_rep_acc / rep_cnt).cpu().numpy()
                wW_m = (AL.diagonal(dim1=-2, dim2=-1).mean(-1) * AR.diagonal(dim1=-2, dim2=-1).mean(-1)).cpu().numpy()
                wV_m = BR.diagonal(dim1=-2, dim2=-1).mean(-1).cpu().numpy()
                c_rv = cond_med(RV)
                c_rw = cond_med(RW)
                print(f"\n--- rows={i + 1} (elapsed={time.time() - t0:.1f}s) ---", flush=True)
                for g in range(G):
                    lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
                    print(
                        f"  {lbl} | fut={cur[g]:.4f} | res_rep={rrep[g]:.4f} lin_rep={lrep[g]:.4f} "
                        f"| wW={wW_m[g]:.5f} wV={wV_m[g]:.5f} | cond(RV)={c_rv[g]:.0f} cond(RW)={c_rw[g]:.0f}",
                        flush=True,
                    )
                res_rep_acc.zero_()
                lin_rep_acc.zero_()
                rep_cnt = 0

    looks_arr = np.array(looks)
    m = looks_arr.mean(0)
    med = np.median(looks_arr, 0)
    print(f"\n=== FINAL (5-look 56k..60k, elapsed={time.time() - t0:.1f}s) ===", flush=True)
    print("  Bars: Adam lived [.0198, .0154, .0196, .0678], random [.0119, .0130, .0106, .0089]; "
          "20ep-diag-Adam lived [.0169, .0137, .0180, .0349]; lm_60k lived [.0071, .0063, .0086, .0192]", flush=True)
    for g in range(G):
        lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
        vals = " ".join(f"{v:.4f}" for v in looks_arr[:, g])
        print(f"  {lbl} | prox_kron_v2 mean={m[g]:.4f} med={med[g]:.4f} | 56k..60k=[{vals}]", flush=True)


if __name__ == "__main__":
    main()
