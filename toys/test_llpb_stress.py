"""Claude's 3 Falsification Stress Tests for LLPB + Factored 6x1-D Block Bridge (CUDA).

Tests (a), (b), (c) directly as specified by Claude, plus Astra's Factored-Block decomposition:
  (a) Deliberate cross-state tile aliasing on 2-arm Deep-Sea/Bandit: sweeps kernel overlap
      kappa(A, B) from ~0 (separated) to ~0.9 (aliased) against exact DP.
  (b) 6-D continuous action smooth NON-SEPARABLE reward on [-1, 1]^6:
        Q*(a) = sum_{i=1}^6 f_i(a_i) + c_couple * sum_{i<j} g_{ij}(a_i, a_j)
      Sweeps c_couple in {0.0, 0.3, 1.0} across W=64 paired worlds, comparing:
        - factored_6x1d_llpb    : 6 independent 1-D LLPB blocks (Astra Factored-Block + LLPB, O(d) search!)
        - factored_6x1d_greedy  : 6 independent 1-D greedy blocks (causal control!)
        - joint_6d_llpb         : joint 6-D Voronoi LLPB (exposes 6-D curse of dimensionality!)
        - joint_6d_rff_kg       : joint 6-D Empirical-Bayes RFF+Lambda + Switch B=4 KG*
        - joint_6d_rff_greedy   : joint 6-D RFF greedy control
  (c) Curse-of-dimensionality slope: regret vs bin count B in {4, 8, 16, 32, 64} for joint 6-D vs factored 6x1-D.
"""

import math
import time

import torch

from toys.bamdp_bench import bayes_optimal_value
from toys.neon_llpb_entry import BatchedLLPB, gauss_hermite_nodes, gauss_jacobi_01

DEV = torch.device("cuda")

_Q25 = -0.6744897501960817
_PHI_Q = math.exp(-0.5 * _Q25 * _Q25) / math.sqrt(2.0 * math.pi)
_PHI_0 = 1.0 / math.sqrt(2.0 * math.pi)
_Z4 = torch.tensor(
    [-_PHI_Q / 0.25, -(_PHI_0 - _PHI_Q) / 0.25, (_PHI_0 - _PHI_Q) / 0.25, _PHI_Q / 0.25],
    device=DEV,
    dtype=torch.float64,
)
_W4 = torch.full((4,), 0.25, device=DEV, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Test (a): Deliberate Cross-State Tile Aliasing vs Exact 2-Arm DP
# ---------------------------------------------------------------------------
@torch.no_grad()
def test_a_aliasing(T: int = 30, W: int = 20_000):
    v_star, _ = bayes_optimal_value(T)
    nodes, weights = gauss_jacobi_01(8, 1.0, 1.0)
    log_p, log_1mp = torch.log(nodes), torch.log(1.0 - nodes)
    # Two states separated by distance 0.4 in [0, 1]
    x_arms = torch.tensor([0.3, 0.7], device=DEV, dtype=torch.float64)[None, :, None].expand(W, 2, 1)
    g = torch.Generator(device=DEV).manual_seed(11)
    centers = torch.empty(8, 16, 1, device=DEV, dtype=torch.float64).uniform_(0.0, 1.0, generator=g)

    print(f"=== Test (a): Deliberate Tile Aliasing on 2-Arm Beta(1,1) (T={T}, V*={v_star:.4f}, W={W}) ===", flush=True)
    for bw in (0.03, 0.10, 0.20, 0.35, 0.60):
        llpb = BatchedLLPB(W, x_dim=1, L=8, B=16, K=8, bw=bw, log_prior_w=weights.log(), centers=centers)
        phi_arms = llpb.encode(x_arms)  # (W, 2, L, B)
        # Measure exact cross-arm kernel overlap kappa(A, B)
        kappa_ab = float((phi_arms[0, 0] * phi_arms[0, 1]).sum() / llpb.L)

        gen_w = torch.Generator(device=DEV).manual_seed(1)
        probs = torch.rand(W, 2, device=DEV, dtype=torch.float64, generator=gen_w)
        total = torch.zeros(W, device=DEV, dtype=torch.float64)
        rows = torch.arange(W, device=DEV)

        for t in range(T):
            rem = T - t
            ell = llpb.query_log_evidence(phi_arms)  # (W, 2, K)
            b = torch.softmax(llpb.log_prior[None, None, :] + ell, dim=-1)
            mu = (b * nodes[None, None, :]).sum(-1)  # (W, 2)
            if rem <= 1:
                act = mu.argmax(-1)
            else:
                v_alt = mu.flip(-1)
                base_max = torch.maximum(mu, v_alt)
                regret = mu.amax(-1, keepdim=True) - mu
                best = -regret
                for k in (1, 2, 4):
                    if k >= rem:
                        continue
                    s_vec = torch.arange(k + 1, device=DEV, dtype=torch.float64)
                    log_comb = torch.lgamma(torch.tensor(k + 1.0, device=DEV, dtype=torch.float64)) - torch.lgamma(s_vec + 1.0) - torch.lgamma(k - s_vec + 1.0)
                    log_lik_sk = log_comb[:, None] + s_vec[:, None] * log_p[None, :] + (k - s_vec)[:, None] * log_1mp[None, :]
                    joint = b[:, :, None, :] * torch.exp(log_lik_sk)[None, None, :, :]
                    p_s = joint.sum(-1).clamp_min(1e-30)
                    mu_post = (joint * nodes[None, None, None, :]).sum(-1) / p_s
                    e_max = (p_s * torch.maximum(mu_post, v_alt[:, :, None])).sum(-1)
                    evsi = (e_max - base_max).clamp_min(0.0)
                    best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                act = best.argmax(-1)
            r = (torch.rand(W, device=DEV, dtype=torch.float64, generator=gen_w) < probs[rows, act]).double()
            total += r
            ll_obs = r[:, None] * log_p[None, :] + (1.0 - r)[:, None] * log_1mp[None, :]
            llpb.update(phi_arms[rows, act], ll_obs)

        gap = v_star - total.mean().item()
        se = (total.std(unbiased=True) / math.sqrt(W)).item()
        print(f"  bw={bw:4.2f}  kappa(A,B)={kappa_ab:.3f}  gap_to_DP={gap:+.4f} +/- {se:.4f}", flush=True)


# ---------------------------------------------------------------------------
# Test (b) & (c): 6-D Continuous Action Smooth Non-Separable Reward
# ---------------------------------------------------------------------------
def make_6d_worlds(W: int, c_couple: float, seed: int = 123):
    """Q*(a) = sum_{i=1}^6 f_i(a_i) + c_couple * sum_{i<j} g_{ij}(a_i, a_j) on [-1, 1]^6."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    # Per-dim 2-peak smooth bump functions f_i(a_i)
    c1 = torch.empty(W, 6, device=DEV, dtype=torch.float64).uniform_(-0.8, 0.8, generator=g)
    c2 = torch.empty(W, 6, device=DEV, dtype=torch.float64).uniform_(-0.8, 0.8, generator=g)
    h1 = torch.empty(W, 6, device=DEV, dtype=torch.float64).uniform_(0.6, 1.2, generator=g)
    h2 = torch.empty(W, 6, device=DEV, dtype=torch.float64).uniform_(0.2, 0.7, generator=g)
    # Pairwise non-separable coupling weights (15 pairs for d=6): w_ij * cos(2*a_i + 2*a_j + phi_ij)
    idx_i, idx_j = torch.triu_indices(6, 6, offset=1, device=DEV)
    w_pair = torch.randn(W, 15, device=DEV, dtype=torch.float64, generator=g) * (0.35 / math.sqrt(15.0))
    phi_pair = torch.empty(W, 15, device=DEV, dtype=torch.float64).uniform_(0.0, 2.0 * math.pi, generator=g)

    def reward_fn(a: torch.Tensor) -> torch.Tensor:
        # a: (W, M, 6) -> (W, M)
        main = (
            h1[:, None, :] * torch.exp(-0.5 * ((a - c1[:, None, :]) / 0.35).square())
            + h2[:, None, :] * torch.exp(-0.5 * ((a - c2[:, None, :]) / 0.35).square())
        ).sum(-1)
        if c_couple == 0.0:
            return main
        pair_term = torch.cos(2.0 * a[:, :, idx_i] + 2.0 * a[:, :, idx_j] + phi_pair[:, None, :])
        couple = (w_pair[:, None, :] * pair_term).sum(-1)
        return main + c_couple * couple

    # Estimate global max per world via 8192 quasi-random samples + 20 coordinate-ascent refinements
    g_opt = torch.Generator(device=DEV).manual_seed(seed + 777)
    cand = torch.empty(W, 8192, 6, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_opt)
    vals = reward_fn(cand)
    best_a = cand[torch.arange(W, device=DEV), vals.argmax(-1)]  # (W, 6)
    grid1d = torch.linspace(-1.0, 1.0, 41, device=DEV, dtype=torch.float64)
    for _ in range(3):
        for dim_i in range(6):
            probe = best_a[:, None, :].expand(W, 41, 6).clone()
            probe[:, :, dim_i] = grid1d[None, :]
            v = reward_fn(probe)
            best_a[:, dim_i] = grid1d[v.argmax(-1)]
    opt_val = reward_fn(best_a[:, None, :]).squeeze(1)
    return reward_fn, opt_val


@torch.no_grad()
def run_6d_method(method: str, reward_fn, opt_val: torch.Tensor, W: int = 64, T: int = 50, sigma_ale: float = 0.25, B_bins: int = 16):
    t0 = time.perf_counter()
    rows = torch.arange(W, device=DEV)
    g_act = torch.Generator(device=DEV).manual_seed(500)

    # Identical 4 initial random draws across all methods
    A = torch.empty(W, T, 6, device=DEV, dtype=torch.float64)
    Y = torch.empty(W, T, device=DEV, dtype=torch.float64)
    a0 = torch.empty(W, 4, 6, device=DEV, dtype=torch.float64).uniform_(-0.9, 0.9, generator=g_act)
    r0 = reward_fn(a0)
    y0 = r0 + sigma_ale * torch.randn(W, 4, device=DEV, dtype=torch.float64, generator=g_act)
    A[:, :4], Y[:, :4] = a0, y0
    cum_reg = (opt_val[:, None] - r0).sum(-1)

    if method in ("factored_6x1d_llpb", "factored_6x1d_greedy"):
        # 6 independent 1-D LLPB blocks (one per actuator dimension, zero curse of dimensionality!)
        nodes, weights = gauss_hermite_nodes(8, mu0=0.45, sigma0=0.55)
        g_c = torch.Generator(device=DEV).manual_seed(901)
        centers_1d = torch.empty(8, B_bins, 1, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_c)
        blocks = [BatchedLLPB(W, x_dim=1, L=8, B=B_bins, K=8, bw=0.20, log_prior_w=weights.log(), centers=centers_1d) for _ in range(6)]
        grid1d = torch.linspace(-1.0, 1.0, 21, device=DEV, dtype=torch.float64)
        phi_grid = blocks[0].encode(grid1d[None, :, None].expand(W, 21, 1))  # (W, 21, L, B)
        phi_flat = phi_grid.reshape(W, 21, -1) / math.sqrt(8.0)
        kappa_1d = torch.bmm(phi_flat, phi_flat.transpose(1, 2))  # (W, 21, 21)
        # Residual noise scale for 1-D marginalized block (captures variance of other 5 dims + aleatoric)
        sig_blk = 0.60
        ll_atom = -0.5 * ((nodes[:, None] - nodes[None, :]) / sig_blk).square()

        def update_blocks(a_vec, y_vec):
            # Gauss-Seidel residual update: each block i receives y - sum_{j != i} mu_j(a_j)
            phis = [blocks[i].encode(a_vec[:, i : i + 1].unsqueeze(1))[:, 0] for i in range(6)]
            mus = [(blocks[i].query_belief(phis[i].unsqueeze(1))[:, 0] * nodes[None, :]).sum(-1) for i in range(6)]
            tot_mu = sum(mus)
            for i in range(6):
                resid_i = y_vec - (tot_mu - mus[i])
                ll_i = -0.5 * ((resid_i[:, None] - nodes[None, :]) / sig_blk).square()
                blocks[i].update(phis[i], ll_i)

        for j in range(4):
            update_blocks(a0[:, j], y0[:, j])

        for t in range(4, T):
            rem = T - t
            a_next = torch.empty(W, 6, device=DEV, dtype=torch.float64)
            # Six 1-D searches (O(d) = 6 x 21 = 126 evals total!)
            for i in range(6):
                ell = blocks[i].query_log_evidence(phi_grid)  # (W, 21, K)
                b = torch.softmax(blocks[i].log_prior[None, None, :] + ell, dim=-1)
                mu = (b * nodes[None, None, :]).sum(-1)  # (W, 21)
                if method == "factored_6x1d_greedy" or rem <= 1:
                    idx = mu.argmax(-1)
                else:
                    inc_idx = mu.argmax(-1)
                    mu_max = mu[rows, inc_idx][:, None]
                    regret = (mu_max - mu).clamp_min(0.0)
                    log_b = blocks[i].log_prior[None, None, :] + ell
                    best = -regret
                    for k in (1, 2, 4):
                        if k >= rem:
                            continue
                        evsi = torch.zeros(W, 21, device=DEV, dtype=torch.float64)
                        for m in range(8):
                            delta = (float(k) * kappa_1d.transpose(1, 2)).unsqueeze(-1) * ll_atom[m][None, None, None, :]
                            b_new = torch.softmax(log_b[:, None, :, :] + delta, dim=-1)
                            mu_new = (b_new * nodes[None, None, None, :]).sum(-1)
                            sw = (mu_new.amax(-1) - mu_new[rows[:, None], torch.arange(21, device=DEV)[None, :], inc_idx[:, None]]).clamp_min(0.0)
                            evsi += b[:, :, m] * sw
                        best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                    idx = best.argmax(-1)
                a_next[:, i] = grid1d[idx]

            r_next = reward_fn(a_next.unsqueeze(1)).squeeze(1)
            y_next = r_next + sigma_ale * torch.randn(W, device=DEV, dtype=torch.float64, generator=g_act)
            cum_reg += opt_val - r_next
            update_blocks(a_next, y_next)

    elif method == "joint_6d_llpb":
        nodes, weights = gauss_hermite_nodes(8, mu0=2.5, sigma0=1.5)
        g_c = torch.Generator(device=DEV).manual_seed(902)
        centers_6d = torch.empty(16, B_bins, 6, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_c)
        # Bandwidth scaled by sqrt(6) for 6-D geometry
        llpb = BatchedLLPB(W, x_dim=6, L=16, B=B_bins, K=8, bw=0.55, log_prior_w=weights.log(), centers=centers_6d)
        ll_atom = -0.5 * ((nodes[:, None] - nodes[None, :]) / sigma_ale).square()
        for j in range(4):
            phi_j = llpb.encode(a0[:, j : j + 1])[:, 0]
            ll_j = -0.5 * ((y0[:, j : j + 1] - nodes[None, :]) / sigma_ale).square()
            llpb.update(phi_j, ll_j)

        for t in range(4, T):
            rem = T - t
            cands = torch.empty(W, 64, 6, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_act)
            phi_c = llpb.encode(cands)
            ell = llpb.query_log_evidence(phi_c)
            b = torch.softmax(llpb.log_prior[None, None, :] + ell, dim=-1)
            mu = (b * nodes[None, None, :]).sum(-1)
            if rem <= 1:
                idx = mu.argmax(-1)
            else:
                phi_flat = phi_c.reshape(W, 64, -1) / math.sqrt(16.0)
                kappa = torch.bmm(phi_flat, phi_flat.transpose(1, 2))
                inc_idx = mu.argmax(-1)
                mu_max = mu[rows, inc_idx][:, None]
                regret = (mu_max - mu).clamp_min(0.0)
                log_b = llpb.log_prior[None, None, :] + ell
                best = -regret
                for k in (1, 2, 4):
                    if k >= rem:
                        continue
                    evsi = torch.zeros(W, 64, device=DEV, dtype=torch.float64)
                    for m in range(8):
                        delta = (float(k) * kappa.transpose(1, 2)).unsqueeze(-1) * ll_atom[m][None, None, None, :]
                        b_new = torch.softmax(log_b[:, None, :, :] + delta, dim=-1)
                        mu_new = (b_new * nodes[None, None, None, :]).sum(-1)
                        sw = (mu_new.amax(-1) - mu_new[rows[:, None], torch.arange(64, device=DEV)[None, :], inc_idx[:, None]]).clamp_min(0.0)
                        evsi += b[:, :, m] * sw
                    best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                idx = best.argmax(-1)
            a_next = cands[rows, idx]
            r_next = reward_fn(a_next.unsqueeze(1)).squeeze(1)
            y_next = r_next + sigma_ale * torch.randn(W, device=DEV, dtype=torch.float64, generator=g_act)
            cum_reg += opt_val - r_next
            phi_n = llpb.encode(a_next.unsqueeze(1))[:, 0]
            ll_n = -0.5 * ((y_next[:, None] - nodes[None, :]) / sigma_ale).square()
            llpb.update(phi_n, ll_n)

    elif method in ("joint_6d_rff_kg", "joint_6d_rff_greedy"):
        P = 128
        g_r = torch.Generator(device=DEV).manual_seed(903)
        # Dimension-scaled 6-D RFFs (bandwidth ~ sqrt(6) * 0.5)
        rff_w = torch.randn(6, P, device=DEV, dtype=torch.float64, generator=g_r) * (1.2 / math.sqrt(6.0))
        rff_b = torch.empty(P, device=DEV, dtype=torch.float64).uniform_(0.0, 2.0 * math.pi, generator=g_r)

        def rff(x):
            return math.sqrt(2.0 / P) * torch.cos(x @ rff_w + rff_b)

        nv = sigma_ale**2
        eye = torch.eye(P, device=DEV, dtype=torch.float64)[None]
        Lam = eye.expand(W, P, P).clone()
        rhs = torch.zeros(W, P, device=DEV, dtype=torch.float64)
        p0 = rff(a0)
        Lam += torch.bmm(p0.transpose(1, 2), p0) / nv
        rhs += torch.bmm(p0.transpose(1, 2), y0.unsqueeze(-1)).squeeze(-1) / nv

        for t in range(4, T):
            rem = T - t
            Sig = torch.linalg.solve(0.5 * (Lam + Lam.transpose(-1, -2)), eye.expand(W, P, P))
            mu_w = torch.bmm(Sig, rhs.unsqueeze(-1)).squeeze(-1)
            cands = torch.empty(W, 64, 6, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_act)
            pc = rff(cands)
            mu = torch.bmm(pc, mu_w.unsqueeze(-1)).squeeze(-1)
            if method == "joint_6d_rff_greedy" or rem <= 1:
                idx = mu.argmax(-1)
            else:
                inc_idx = mu.argmax(-1)
                mu_max = mu[rows, inc_idx][:, None]
                regret = (mu_max - mu).clamp_min(0.0)
                S_c = torch.bmm(Sig, pc.transpose(1, 2))
                v_c = (pc.transpose(1, 2) * S_c).sum(1).clamp_min(1e-12)
                c1 = (torch.bmm(pc, S_c) / torch.sqrt(nv + v_c[:, None, :])).transpose(1, 2)
                c1_inc = c1[rows, :, inc_idx]
                best = -regret
                for k in (1, 2, 4):
                    if k >= rem:
                        continue
                    ak = torch.sqrt((nv + v_c) / (nv / float(k) + v_c))
                    ck = c1 * ak.unsqueeze(-1)
                    vals = mu[:, None, :, None] + ck.unsqueeze(-1) * _Z4[None, None, None, :]
                    inc_v = mu_max.unsqueeze(-1) + (c1_inc * ak).unsqueeze(-1) * _Z4[None, None, :]
                    evsi = ((vals.amax(dim=2) - inc_v) * _W4[None, None, :]).sum(-1).clamp_min(0.0)
                    best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                idx = best.argmax(-1)
            a_next = cands[rows, idx]
            r_next = reward_fn(a_next.unsqueeze(1)).squeeze(1)
            y_next = r_next + sigma_ale * torch.randn(W, device=DEV, dtype=torch.float64, generator=g_act)
            cum_reg += opt_val - r_next
            pn = rff(a_next.unsqueeze(1))[:, 0]
            Lam += torch.bmm(pn.unsqueeze(2), pn.unsqueeze(1)) / nv
            rhs += (y_next / nv).unsqueeze(-1) * pn
    else:
        raise ValueError(method)

    torch.cuda.synchronize()
    return cum_reg.cpu(), time.perf_counter() - t0


if __name__ == "__main__":
    test_a_aliasing(T=30, W=20_000)

    print("\n=== Test (b): 6-D Continuous Action Non-Separable Reward (W=64, T=50, sigma_ale=0.25) ===", flush=True)
    for c_couple in (0.0, 0.3, 1.0):
        rf, opt_v = make_6d_worlds(W=64, c_couple=c_couple, seed=123)
        print(f"--- Coupling c_couple={c_couple} (mean opt_val={opt_v.mean().item():.2f}) ---", flush=True)
        for m in ("factored_6x1d_llpb", "factored_6x1d_greedy", "joint_6d_rff_kg", "joint_6d_rff_greedy", "joint_6d_llpb"):
            reg, ts = run_6d_method(m, rf, opt_v, W=64, T=50, B_bins=16)
            print(f"  {m:<24} regret={reg.mean().item():6.2f} +/- {(reg.std(unbiased=True)/math.sqrt(64)).item():.2f}  ({ts:.2f}s)", flush=True)

    print("\n=== Test (c): Curse-of-Dimensionality Slope vs Bin Count B (6-D, c_couple=0.3, W=64, T=50) ===", flush=True)
    rf, opt_v = make_6d_worlds(W=64, c_couple=0.3, seed=123)
    for B in (4, 8, 16, 32, 64):
        r_j, _ = run_6d_method("joint_6d_llpb", rf, opt_v, W=64, T=50, B_bins=B)
        r_f, _ = run_6d_method("factored_6x1d_llpb", rf, opt_v, W=64, T=50, B_bins=B)
        print(
            f"  B={B:2d} | joint_6d_llpb={r_j.mean().item():6.2f} +/- {(r_j.std(unbiased=True)/math.sqrt(64)).item():.2f}  "
            f"| factored_6x1d_llpb={r_f.mean().item():6.2f} +/- {(r_f.std(unbiased=True)/math.sqrt(64)).item():.2f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Test (d): Claude's Contextual 12-D State x 6-D Action (= 18-D) Test
    # -----------------------------------------------------------------------
    print("\n=== Test (d): Contextual 12-D State x 6-D Action (18-D total, moving a*(z), W=64, T=60) ===", flush=True)
    W_d, T_d, Dz, Da = 64, 60, 12, 6
    sig_d = 0.25
    g_d = torch.Generator(device=DEV).manual_seed(2026)
    # Per-world optimal action shifts smoothly with 12-D context z: a*_i(z) = tanh(V_i . z)
    V_ctx = torch.randn(W_d, Da, Dz, device=DEV, dtype=torch.float64, generator=g_d) * (0.8 / math.sqrt(Dz))
    H_ctx = torch.empty(W_d, Da, device=DEV, dtype=torch.float64).uniform_(0.6, 1.2, generator=g_d)
    # Mild pairwise action coupling (c_couple = 0.3)
    idx_i, idx_j = torch.triu_indices(Da, Da, offset=1, device=DEV)
    w_pair = torch.randn(W_d, 15, device=DEV, dtype=torch.float64, generator=g_d) * (0.25 / math.sqrt(15.0))
    # Shared context stream Z: (W_d, T_d, Dz) on unit sphere / smooth Gaussian
    Z_stream = torch.randn(W_d, T_d, Dz, device=DEV, dtype=torch.float64, generator=g_d)
    Z_stream = Z_stream / Z_stream.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def ctx_reward(z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        # z_t: (W, Dz), a_t: (W, M, Da) -> (W, M)
        a_star = torch.tanh(torch.bmm(V_ctx, z_t.unsqueeze(-1)).squeeze(-1))  # (W, Da)
        main = (H_ctx[:, None, :] * torch.exp(-0.5 * ((a_t - a_star[:, None, :]) / 0.45).square())).sum(-1)
        pair = (w_pair[:, None, :] * torch.cos(1.5 * a_t[:, :, idx_i] + 1.5 * a_t[:, :, idx_j])).sum(-1)
        return main + 0.3 * pair

    # Oracle optimal value per step t
    opt_d = torch.zeros(W_d, T_d, device=DEV, dtype=torch.float64)
    grid1d = torch.linspace(-1.0, 1.0, 21, device=DEV, dtype=torch.float64)
    for t in range(T_d):
        zt = Z_stream[:, t]
        a_cur = torch.tanh(torch.bmm(V_ctx, zt.unsqueeze(-1)).squeeze(-1))
        for _ in range(2):
            for di in range(Da):
                pr = a_cur[:, None, :].expand(W_d, 21, Da).clone()
                pr[:, :, di] = grid1d[None, :]
                a_cur[:, di] = grid1d[ctx_reward(zt, pr).argmax(-1)]
        opt_d[:, t] = ctx_reward(zt, a_cur[:, None, :]).squeeze(1)

    def run_ctx_method(mode: str):
        t0 = time.perf_counter()
        rows = torch.arange(W_d, device=DEV)
        g_m = torch.Generator(device=DEV).manual_seed(777)
        cum_reg = torch.zeros(W_d, device=DEV, dtype=torch.float64)

        if mode == "factored_13d_llpb":
            # Tests Claude's prediction: tiling (z in R^12, a_i in R^1) in 13-D suffers context curse-of-dim!
            nodes, weights = gauss_hermite_nodes(8, mu0=0.45, sigma0=0.55)
            g_c = torch.Generator(device=DEV).manual_seed(911)
            # Random centers in [-0.6, 0.6]^12 x [-1, 1]^1
            c_z = torch.randn(8, 16, Dz, device=DEV, dtype=torch.float64, generator=g_c)
            c_z = c_z / c_z.norm(dim=-1, keepdim=True)
            c_a = torch.empty(8, 16, 1, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_c)
            centers_13 = torch.cat((c_z, c_a), dim=-1)
            blocks = [BatchedLLPB(W_d, x_dim=Dz + 1, L=8, B=16, K=8, bw=0.80, log_prior_w=weights.log(), centers=centers_13) for _ in range(Da)]
            sig_blk = 0.65
            ll_atom = -0.5 * ((nodes[:, None] - nodes[None, :]) / sig_blk).square()

            for t in range(T_d):
                rem = T_d - t
                zt = Z_stream[:, t]  # (W, 12)
                if t < 4:
                    a_next = torch.empty(W_d, Da, device=DEV, dtype=torch.float64).uniform_(-0.9, 0.9, generator=g_m)
                else:
                    a_next = torch.empty(W_d, Da, device=DEV, dtype=torch.float64)
                    z_rep = zt[:, None, :].expand(W_d, 21, Dz)
                    za_grid = torch.cat((z_rep, grid1d[None, :, None].expand(W_d, 21, 1)), dim=-1)  # (W, 21, 13)
                    phi_g = blocks[0].encode(za_grid)
                    pf = phi_g.reshape(W_d, 21, -1) / math.sqrt(8.0)
                    kap = torch.bmm(pf, pf.transpose(1, 2))
                    for i in range(Da):
                        ell = blocks[i].query_log_evidence(phi_g)
                        b = torch.softmax(blocks[i].log_prior[None, None, :] + ell, dim=-1)
                        mu = (b * nodes[None, None, :]).sum(-1)
                        if rem <= 1:
                            idx = mu.argmax(-1)
                        else:
                            inc = mu.argmax(-1)
                            mu_max = mu[rows, inc][:, None]
                            regret = (mu_max - mu).clamp_min(0.0)
                            log_b = blocks[i].log_prior[None, None, :] + ell
                            best = -regret
                            for k in (1, 2, 4):
                                if k >= rem:
                                    continue
                                evsi = torch.zeros(W_d, 21, device=DEV, dtype=torch.float64)
                                for m in range(8):
                                    delta = (float(k) * kap.transpose(1, 2)).unsqueeze(-1) * ll_atom[m][None, None, None, :]
                                    b_new = torch.softmax(log_b[:, None, :, :] + delta, dim=-1)
                                    mu_new = (b_new * nodes[None, None, None, :]).sum(-1)
                                    sw = (mu_new.amax(-1) - mu_new[rows[:, None], torch.arange(21, device=DEV)[None, :], inc[:, None]]).clamp_min(0.0)
                                    evsi += b[:, :, m] * sw
                                best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                            idx = best.argmax(-1)
                        a_next[:, i] = grid1d[idx]

                r_t = ctx_reward(zt, a_next[:, None, :]).squeeze(1)
                y_t = r_t + sig_d * torch.randn(W_d, device=DEV, dtype=torch.float64, generator=g_m)
                cum_reg += opt_d[:, t] - r_t
                phis = [blocks[i].encode(torch.cat((zt, a_next[:, i : i + 1]), dim=-1).unsqueeze(1))[:, 0] for i in range(Da)]
                mus = [(blocks[i].query_belief(phis[i].unsqueeze(1))[:, 0] * nodes[None, :]).sum(-1) for i in range(Da)]
                tot_mu = sum(mus)
                for i in range(Da):
                    resid_i = y_t - (tot_mu - mus[i])
                    ll_i = -0.5 * ((resid_i[:, None] - nodes[None, :]) / sig_blk).square()
                    blocks[i].update(phis[i], ll_i)

        elif mode in ("factored_bilinear_lam_kg", "factored_bilinear_lam_greedy"):
            # Per-block contextual bilinear+quadratic features phi(z, a_i) = [1, a_i, a_i^2, z, a_i*z, a_i^2*z] in R^{3 + 3*12 = 39}!
            # 6 tiny 39x39 precision matrices = 9.1K floats total, ZERO curse of dimensionality in 12-D context!
            P_blk = 3 + 3 * Dz
            eye_b = torch.eye(P_blk, device=DEV, dtype=torch.float64)[None]
            Lams = [eye_b.expand(W_d, P_blk, P_blk).clone() for _ in range(Da)]
            rhss = [torch.zeros(W_d, P_blk, device=DEV, dtype=torch.float64) for _ in range(Da)]
            nv_b = 0.50**2

            def blk_feat(z_t, a_1d):
                # z_t: (W, Dz), a_1d: (W, M) -> (W, M, 3 + 3*Dz)
                M = a_1d.shape[1]
                ones = torch.ones(W_d, M, 1, device=DEV, dtype=torch.float64)
                a1 = a_1d.unsqueeze(-1)
                a2 = a1.square()
                z_exp = z_t[:, None, :].expand(W_d, M, Dz)
                return torch.cat((ones, a1, a2, z_exp, a1 * z_exp, a2 * z_exp), dim=-1)

            for t in range(T_d):
                rem = T_d - t
                zt = Z_stream[:, t]
                Sigs = [torch.linalg.solve(0.5 * (Lams[i] + Lams[i].transpose(-1, -2)), eye_b.expand(W_d, P_blk, P_blk)) for i in range(Da)]
                mu_ws = [torch.bmm(Sigs[i], rhss[i].unsqueeze(-1)).squeeze(-1) for i in range(Da)]
                if t < 4:
                    a_next = torch.empty(W_d, Da, device=DEV, dtype=torch.float64).uniform_(-0.9, 0.9, generator=g_m)
                else:
                    a_next = torch.empty(W_d, Da, device=DEV, dtype=torch.float64)
                    pf = blk_feat(zt, grid1d[None, :].expand(W_d, 21))  # (W, 21, P_blk)
                    for i in range(Da):
                        mu = torch.bmm(pf, mu_ws[i].unsqueeze(-1)).squeeze(-1)  # (W, 21)
                        if mode == "factored_bilinear_lam_greedy" or rem <= 1:
                            idx = mu.argmax(-1)
                        else:
                            inc = mu.argmax(-1)
                            mu_max = mu[rows, inc][:, None]
                            regret = (mu_max - mu).clamp_min(0.0)
                            S_c = torch.bmm(Sigs[i], pf.transpose(1, 2))
                            v_c = (pf.transpose(1, 2) * S_c).sum(1).clamp_min(1e-12)
                            c1 = (torch.bmm(pf, S_c) / torch.sqrt(nv_b + v_c[:, None, :])).transpose(1, 2)
                            c1_inc = c1[rows, :, inc]
                            best = -regret
                            for k in (1, 2, 4):
                                if k >= rem:
                                    continue
                                ak = torch.sqrt((nv_b + v_c) / (nv_b / float(k) + v_c))
                                ck = c1 * ak.unsqueeze(-1)
                                vals = mu[:, None, :, None] + ck.unsqueeze(-1) * _Z4[None, None, None, :]
                                inc_v = mu_max.unsqueeze(-1) + (c1_inc * ak).unsqueeze(-1) * _Z4[None, None, :]
                                evsi = ((vals.amax(dim=2) - inc_v) * _W4[None, None, :]).sum(-1).clamp_min(0.0)
                                best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                            idx = best.argmax(-1)
                        a_next[:, i] = grid1d[idx]

                r_t = ctx_reward(zt, a_next[:, None, :]).squeeze(1)
                y_t = r_t + sig_d * torch.randn(W_d, device=DEV, dtype=torch.float64, generator=g_m)
                cum_reg += opt_d[:, t] - r_t
                # Gauss-Seidel residual update per block
                feats = [blk_feat(zt, a_next[:, i : i + 1])[:, 0] for i in range(Da)]
                preds = [(feats[i] * mu_ws[i]).sum(-1) for i in range(Da)]
                tot_p = sum(preds)
                for i in range(Da):
                    res_i = y_t - (tot_p - preds[i])
                    Lams[i] += torch.bmm(feats[i].unsqueeze(2), feats[i].unsqueeze(1)) / nv_b
                    rhss[i] += (res_i / nv_b).unsqueeze(-1) * feats[i]

        elif mode in ("joint_18d_rff_kg", "joint_18d_rff_greedy"):
            P = 128
            g_r = torch.Generator(device=DEV).manual_seed(915)
            rff_w = torch.randn(Dz + Da, P, device=DEV, dtype=torch.float64, generator=g_r) * (1.2 / math.sqrt(Dz + Da))
            rff_b = torch.empty(P, device=DEV, dtype=torch.float64).uniform_(0.0, 2.0 * math.pi, generator=g_r)
            nv = sig_d**2
            Lam = torch.eye(P, device=DEV, dtype=torch.float64)[None].expand(W_d, P, P).clone()
            rhs = torch.zeros(W_d, P, device=DEV, dtype=torch.float64)

            def rff18(z_t, a_c):
                za = torch.cat((z_t[:, None, :].expand(W_d, a_c.shape[1], Dz), a_c), dim=-1)
                return math.sqrt(2.0 / P) * torch.cos(za @ rff_w + rff_b)

            eye18 = torch.eye(P, device=DEV, dtype=torch.float64)[None].expand(W_d, P, P)
            for t in range(T_d):
                rem = T_d - t
                zt = Z_stream[:, t]
                Sig = torch.linalg.solve(0.5 * (Lam + Lam.transpose(-1, -2)), eye18)
                mu_w = torch.bmm(Sig, rhs.unsqueeze(-1)).squeeze(-1)
                if t < 4:
                    a_next = torch.empty(W_d, Da, device=DEV, dtype=torch.float64).uniform_(-0.9, 0.9, generator=g_m)
                else:
                    cands = torch.empty(W_d, 64, Da, device=DEV, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g_m)
                    pc = rff18(zt, cands)
                    mu = torch.bmm(pc, mu_w.unsqueeze(-1)).squeeze(-1)
                    if mode == "joint_18d_rff_greedy" or rem <= 1:
                        idx = mu.argmax(-1)
                    else:
                        inc = mu.argmax(-1)
                        mu_max = mu[rows, inc][:, None]
                        regret = (mu_max - mu).clamp_min(0.0)
                        S_c = torch.bmm(Sig, pc.transpose(1, 2))
                        v_c = (pc.transpose(1, 2) * S_c).sum(1).clamp_min(1e-12)
                        c1 = (torch.bmm(pc, S_c) / torch.sqrt(nv + v_c[:, None, :])).transpose(1, 2)
                        c1_inc = c1[rows, :, inc]
                        best = -regret
                        for k in (1, 2, 4):
                            if k >= rem:
                                continue
                            ak = torch.sqrt((nv + v_c) / (nv / float(k) + v_c))
                            ck = c1 * ak.unsqueeze(-1)
                            vals = mu[:, None, :, None] + ck.unsqueeze(-1) * _Z4[None, None, None, :]
                            inc_v = mu_max.unsqueeze(-1) + (c1_inc * ak).unsqueeze(-1) * _Z4[None, None, :]
                            evsi = ((vals.amax(dim=2) - inc_v) * _W4[None, None, :]).sum(-1).clamp_min(0.0)
                            best = torch.maximum(best, -float(k) * regret + float(rem - k) * evsi)
                        idx = best.argmax(-1)
                    a_next = cands[rows, idx]
                r_t = ctx_reward(zt, a_next[:, None, :]).squeeze(1)
                y_t = r_t + sig_d * torch.randn(W_d, device=DEV, dtype=torch.float64, generator=g_m)
                cum_reg += opt_d[:, t] - r_t
                pn = rff18(zt, a_next[:, None, :])[:, 0]
                Lam += torch.bmm(pn.unsqueeze(2), pn.unsqueeze(1)) / nv
                rhs += (y_t / nv).unsqueeze(-1) * pn
        else:
            raise ValueError(mode)

        torch.cuda.synchronize()
        return cum_reg.cpu(), time.perf_counter() - t0

    for m in ("factored_bilinear_lam_kg", "factored_bilinear_lam_greedy", "factored_13d_llpb", "joint_18d_rff_kg", "joint_18d_rff_greedy"):
        reg, ts = run_ctx_method(m)
        print(f"  {m:<30} regret={reg.mean().item():6.2f} +/- {(reg.std(unbiased=True)/math.sqrt(W_d)).item():.2f}  ({ts:.2f}s)", flush=True)
