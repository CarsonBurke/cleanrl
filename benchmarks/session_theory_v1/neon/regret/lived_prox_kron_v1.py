"""
One derived non-diagonal O(p)-budget rule (< Adam's 3p memory!) for whole-life squared miss
(r = 0, deterministic richer law, zero learning rate, zero EMA/forgetting dial, zero schedule):
  Proximal Kronecker AdaGrad (7,231 floats = 2.67p < Adam's 3.00p = 8,118 floats on 24-64-18).

Exact derivation (algebraic pieces verified in KroneckerBypassAndWall.lean):
  1. Layer 2 (V in R^{o x (h+1)}) has exact Gauss-Newton block I_o ⊗ (sum b_s b_s').
     One-sided Right-Matrix AdaGrad stores ONLY symmetric R_V = sum ||e_s||^2 b_s b_s' (2,145 floats)
     with metric H_{V,t} = c_V^{-1} (I_o ⊗ R_{V,t}^{1/2}), taking the full -1/2 power on 65x65
     hidden-unit correlations. Unique regret-minimizing constant (one_sided_opt_constant_min):
       c_V* = D_2 * sqrt(o / 2) = sqrt(3/4 * o * v_2).
  2. Layer 1 (W in R^{h x k}) has exact single-row Gauss-Newton (D_t' D_t) ⊗ (x_t x_t') and rank-1
     gradient G_{W,t} = -u_t x_t' (u_t = (V_h' e_t) * (1 - a_t^2)). Two-sided Shampoo stores
     symmetric L_W = sum ||x_s||^2 u_s u_s' (2,080 floats) and R_W = sum ||u_s||^2 x_s x_s'
     (300 floats) with metric H_{W,t} = c_W^{-1} (L_{W,t}^{1/4} ⊗ R_{W,t}^{1/4}). By exact rank-1
     Cauchy-Schwarz cancellation (kron_rank1_cs_cancel) and trace Cauchy-Schwarz, the unique
     regret-minimizing constant (shampoo_opt_constant_min) is:
       c_W* = D_1 * (h * k)^{1/4} / sqrt(2) = sqrt(3/4 * v_1) * (h * k)^{1/4}.
     (Honest scope: telescoping assumes bounded iterates ||Delta_t|| <= D; v_1, v_2 are the
     benchmark init scales, not a true HalfCheetah prior.)
  3. Exact 18x18 linearized proximal Woodbury step (verified < 1e-10 vs full p x p solve on startup)
     with Moore-Penrose pseudoinverse fractional powers (zero ridge dial; float precision guard
     1e-6 * lambda_max in float32 eigh on trace-normalized float64 accumulators):
       S_t = (x_t' A_R x_t) (D_t A_L D_t') + (b_t' B_R b_t) I_o,
       alpha_t = (I_o + S_t)^{-1} e_t,
       dV_t = alpha_t (B_R b_t)',   dW_t = (A_L (D_t' alpha_t)) (A_R x_t)'.

Pre-registered guesses (written before running; bars: Adam lived [.0198, .0154, .0196, .0678],
random [.0119, .0130, .0106, .0089]; 20-ep multi-pass diag Adam [.0169, .0137, .0180, .0349];
full O(p^2) lm_60k [.0071, .0063, .0086, .0192]):
  1. Lived 0-2 (5-look mean 56k..60k): beats BOTH 1-pass Adam and 20-ep multi-pass diag Adam,
     closing 30-60% of the gap to lm_60k: lived 0 in [.0110, .0165], lived 1 in [.0095, .0135],
     lived 2 in [.0120, .0175].
  2. Lived 3 (5-look mean 56k..60k): eliminates prox_adagrad's .1166 spikes and beats Adam (.0678),
     landing in [.030, .058].
  3. Random 0-3 (5-look mean 56k..60k): beats Adam and prox_adagrad (.0081-.0121) on all 4 lives,
     landing in [.0055, .0082].
  4. Diagnostics: late res_repair at 60k drops strictly below prox_adagrad (.60-.66 lived -> .25-.50,
     .42 random -> .15-.35), and R_V eigenvalue ratio lambda_max/lambda_med exceeds 100 on lived.
"""

import math
import time
import numpy as np
import torch

HOME = "/var/tmp/oab/lead"
dev = torch.device("cuda")


def mat_pinv_pow(A: torch.Tensor, power: float, rel_tol: float = 1e-6) -> torch.Tensor:
    """Exact Moore-Penrose pseudoinverse fractional power A^{dagger, -power} (power < 0)
    computed via trace-normalized symmetric eigh (exact scaling identity A^p = tr^p (A/tr)^p)."""
    tr = A.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)            # (G,)
    An = (A / tr[:, None, None]).float()
    An = 0.5 * (An + An.mT)
    evals, evecs = torch.linalg.eigh(An)                                # ascending
    lmax = evals[:, -1:].clamp_min(1e-30)
    mask = evals > (rel_tol * lmax)
    safe = torch.where(mask, evals.clamp_min(1e-30), torch.ones_like(evals))
    inv_p = torch.where(mask, safe.pow(power), torch.zeros_like(evals))
    scale = tr.pow(power).float()[:, None]
    return (evecs * (inv_p * scale)[:, None, :]) @ evecs.mT


def assert_kron_woodbury_exact():
    """Verify exact 18x18 Kronecker Woodbury step (including singular/pseudoinverse W_t!)
    matches full p x p active-subspace proximal solve to < 1e-10 in float64."""
    gen = torch.Generator(dev).manual_seed(11)
    k, h, o = 6, 5, 4
    W = torch.randn(h, k, generator=gen, device=dev, dtype=torch.float64) * 0.3
    V = torch.randn(o, h + 1, generator=gen, device=dev, dtype=torch.float64) * 0.3
    x = torch.randn(k, generator=gen, device=dev, dtype=torch.float64)
    y = torch.randn(o, generator=gen, device=dev, dtype=torch.float64)

    # Deliberately test singular rank-deficient PSD Kronecker factors (as happens at t < h!)
    UL = torch.randn(h, 3, generator=gen, device=dev, dtype=torch.float64)
    UR = torch.randn(k, 4, generator=gen, device=dev, dtype=torch.float64)
    UV = torch.randn(h + 1, 3, generator=gen, device=dev, dtype=torch.float64)
    AL = UL @ UL.T * 0.2
    AR = UR @ UR.T * 0.2
    BR = UV @ UV.T * 0.2

    a = torch.tanh(W @ x)
    b = torch.cat((a, torch.ones(1, device=dev, dtype=torch.float64)))
    e = y - V @ b
    ap = 1.0 - a * a
    Vh = V[:, :h]
    D = Vh * ap[None, :]                                                # (o, h)

    # Fast o x o Kronecker Woodbury
    sx = (x @ (AR @ x)).item()
    sb = (b @ (BR @ b)).item()
    S = sx * (D @ AL @ D.T) + sb * torch.eye(o, device=dev, dtype=torch.float64)
    al = torch.linalg.solve(S + torch.eye(o, device=dev, dtype=torch.float64), e)
    dV_fast = al[:, None] * (BR @ b)[None, :]
    dW_fast = (AL @ (D.T @ al))[:, None] * (AR @ x)[None, :]

    # Full p x p exact active-subspace proximal solve via W_full = U Lam U'
    J1 = torch.kron(D, x[None, :])                                      # (o, h*k)
    J2 = torch.kron(torch.eye(o, device=dev, dtype=torch.float64), b[None, :])
    J = torch.cat((J1, J2), dim=1)
    W_full = torch.block_diag(
        torch.kron(AL, AR),
        torch.kron(torch.eye(o, device=dev, dtype=torch.float64), BR),
    )
    ev, Q = torch.linalg.eigh(W_full)
    keep = ev > 1e-12
    U, Lam = Q[:, keep], ev[keep]
    JU = J @ U
    z = torch.linalg.solve(torch.diag(1.0 / Lam) + JU.T @ JU, JU.T @ e)
    d_full = U @ z
    d_fast = torch.cat((dW_fast.reshape(-1), dV_fast.reshape(-1)))
    err = (d_fast - d_full).abs().max().item()
    assert err < 1e-10, f"Kronecker Woodbury mismatch: {err}"


def main():
    assert_kron_woodbury_exact()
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

    # Exact initial weights identical to lived_adam_v1.py & lived_prox_adagrad_v1.py
    W = (torch.randn(h, k, device=dev) * (v1 / 2) ** 0.5).expand(G, h, k).clone()
    V = (torch.randn(o, h + 1, device=dev) * (v2 / 2) ** 0.5).expand(G, o, h + 1).clone()

    # Symmetric Kronecker accumulators in float64 (total unique floats: 2080 + 300 + 2145 = 4525 = 1.67p)
    LW = torch.zeros(G, h, h, device=dev, dtype=torch.float64)
    RW = torch.zeros(G, k, k, device=dev, dtype=torch.float64)
    RV = torch.zeros(G, h + 1, h + 1, device=dev, dtype=torch.float64)

    # Exact derived regret-optimal constants (KroneckerBypassAndWall.lean):
    #   c_W* = sqrt(3/4 * v1) * (h * k)^{1/4},   c_V* = sqrt(3/4 * o * v2)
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
            x = X[:, i]                                                 # (G, k)
            y = Y[:, i]                                                 # (G, o)
            a = torch.tanh((W * x[:, None, :]).sum(-1))                 # (G, h)
            b = torch.cat((a, torch.ones_like(a[:, :1])), -1)           # (G, h+1)
            e = y - (V @ b[:, :, None])[:, :, 0]                        # (G, o)
            ap = 1.0 - a * a                                            # (G, h)
            Vh = V[:, :, :h]                                            # (G, o, h)
            u = (Vh.mT @ e[:, :, None])[:, :, 0] * ap                   # (G, h)

            # Rank-1 Kronecker second-moment updates (float64 accumulators)
            xd = x.double()
            bd = b.double()
            ud = u.double()
            e2 = e.double().square().sum(-1)                            # (G,)
            x2 = xd.square().sum(-1)                                    # (G,)
            u2 = ud.square().sum(-1)                                    # (G,)

            LW.add_(x2[:, None, None] * (ud[:, :, None] * ud[:, None, :]))
            RW.add_(u2[:, None, None] * (xd[:, :, None] * xd[:, None, :]))
            RV.add_(e2[:, None, None] * (bd[:, :, None] * bd[:, None, :]))

            # Exact Moore-Penrose pseudoinverse fractional powers
            AL = cW * mat_pinv_pow(LW, -0.25)                           # (G, h, h)
            AR = mat_pinv_pow(RW, -0.25)                                # (G, k, k)
            BR = cV * mat_pinv_pow(RV, -0.5)                            # (G, h+1, h+1)

            # Exact 18x18 Kronecker Woodbury proximal solve
            ARx = (AR @ x[:, :, None])[:, :, 0]                         # (G, k)
            BRb = (BR @ b[:, :, None])[:, :, 0]                         # (G, h+1)
            sx = (x * ARx).sum(-1)                                      # (G,)
            sb = (b * BRb).sum(-1)                                      # (G,)
            D = Vh * ap[:, None, :]                                     # (G, o, h)
            S_mat = sx[:, None, None] * ((D @ AL) @ D.mT) + sb[:, None, None] * eye_o
            M = S_mat + eye_o
            al = torch.linalg.solve(M, e[:, :, None])[:, :, 0]          # (G, o)

            # Exact rank-1 parameter updates
            V.add_(al[:, :, None] * BRb[:, None, :])
            Dtal = (D.mT @ al[:, :, None])[:, :, 0]                     # (G, h)
            ALDtal = (AL @ Dtal[:, :, None])[:, :, 0]                   # (G, h)
            W.add_(ALDtal[:, :, None] * ARx[:, None, :])

            # Pure diagnostics (never fed back!)
            res_rep_acc += 1.0 - al.square().sum(-1) / e.square().sum(-1).clamp_min(1e-12)
            # tr(S (I+S)^{-1}) / o = 1 - tr((I+S)^{-1}) / o
            Minv_tr = torch.linalg.solve(M, eye_o).diagonal(dim1=-2, dim2=-1).sum(-1)
            lin_rep_acc += 1.0 - Minv_tr / o
            rep_cnt += 1

            if i + 1 == 100:
                print(f"[timing] 100 rows in {time.time() - t0:.2f}s (est 60k = {(time.time()-t0)*600:.0f}s)", flush=True)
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

    looks_arr = np.array(looks)                                         # (5, G)
    m = looks_arr.mean(0)
    med = np.median(looks_arr, 0)
    print(f"\n=== FINAL (5-look 56k..60k, elapsed={time.time() - t0:.1f}s) ===", flush=True)
    print("  Bars: Adam lived [.0198, .0154, .0196, .0678], random [.0119, .0130, .0106, .0089]; "
          "20ep-diag-Adam lived [.0169, .0137, .0180, .0349]; lm_60k lived [.0071, .0063, .0086, .0192]", flush=True)
    for g in range(G):
        lbl = ("lived " if g < len(names) else "random") + f" {g % len(names)}"
        vals = " ".join(f"{v:.4f}" for v in looks_arr[:, g])
        print(f"  {lbl} | prox_kron mean={m[g]:.4f} med={med[g]:.4f} | 56k..60k=[{vals}]", flush=True)


if __name__ == "__main__":
    main()
