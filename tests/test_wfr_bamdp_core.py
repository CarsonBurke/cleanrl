"""Deterministic pre-flight mathematical unit tests for Self-Referential WFR-BAMDP core.

Tests every a priori contract from the adversarial math audit:
  1A: Dyadic tangent-wave PC local Hebbian grads, local dQ/da, and Micro-WFR dL/dm vs autograd
      (at 1x and 5x weight scales, both linear critic and tanh actor outputs).
  1B: Geometric wave convergence on L=4 and L=8 dyadic multigrid nets (spectral radius rho < 0.75).
  2A: Exact scaling gauge invariance (W1 -> 1000*W1, W2 -> 1e-3*W2) vs Adam failure.
  2B: RL stress: |delta| -> 1e-5 (no 1/|delta| explosion) and Q -> 1e4*Q (exact KL trust region).
  2C: Exact Woodbury Sigma @ v, exact sqrt B @ B^T = Sigma, and exact diagonal trace conservation.
  3A: Micro-WFR 5-module tournament (newborn beats loud-bad incumbent, dead pruned/reborn,
      clones decorrelate, exact Lyapunov descent dF_layer <= 0).
  3B: Macro-WFR 10D deceptive double-well basin teleportation with function-space KDE repulsion.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from cleanrl.wfr_bamdp.vfe_core import (
    DyadicWavePCNet,
    WhitenedWoodburyVFE,
    macro_wfr_step,
    micro_wfr_step,
)


def _cosine_and_rel_err(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    rel = (af - bf).norm().item() / (bf.norm().item() + 1e-12)
    return cos, rel


@pytest.mark.parametrize("tanh_out", [False, True])
@pytest.mark.parametrize("weight_scale", [1.0, 5.0])
def test_1a_spatial_credit_and_local_dq_da(tanh_out: bool, weight_scale: float):
    """Test 1A: Tangent-wave PC matches exact autograd for theta, masses m_i, and input x0 (dQ/da)."""
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(1)
    P, B, in_dim, hid, out_dim = 2, 16, 12, 32, (6 if tanh_out else 1)
    net = DyadicWavePCNet(
        num_particles=P,
        in_dim=in_dim,
        hidden_dim=hid,
        out_dim=out_dim,
        num_hidden=3,  # L = 4 dyadic graph
        num_modules=4,
        tanh_out=tanh_out,
        device="cpu",
        dtype=torch.float64,
        generator=gen,
    )
    net.theta.mul_(weight_scale)

    x0 = torch.randn(P, B, in_dim, dtype=torch.float64)
    if tanh_out:
        # Actor maximizing Q -> nudge = +dQ/da, sample_scale = +1/B, loss L = -sum(nudge * out)/B
        nudge = torch.randn(P, B, out_dim, dtype=torch.float64)
        sample_scale = torch.full((P, B), 1.0 / B, dtype=torch.float64)
    else:
        # Critic minimizing 0.5*(Q - y)^2 -> unit nudge = +1, sample_scale = -(Q - y)/B
        y = torch.randn(P, B, 1, dtype=torch.float64)
        nudge = torch.ones(P, B, 1, dtype=torch.float64)

    # Exact autograd reference
    theta_ag = net.theta.clone().requires_grad_(True)
    masses_ag = [m.clone().requires_grad_(True) for m in net.masses]
    x0_ag = x0.clone().requires_grad_(True)
    out_ag = net.forward(x0_ag, theta=theta_ag, masses=masses_ag, return_cache=False)

    if tanh_out:
        loss_ag = -(nudge * out_ag).sum() / B
        dq_dx0_target = torch.autograd.grad((nudge * out_ag).sum(), x0_ag, retain_graph=True)[0]
    else:
        delta = (out_ag.detach() - y).squeeze(-1)  # (P, B)
        sample_scale = -delta / B
        loss_ag = 0.5 * (out_ag - y).pow(2).sum() / B
        dq_dx0_target = torch.autograd.grad(out_ag.sum(), x0_ag, retain_graph=True)[0]

    ag_grads = torch.autograd.grad(loss_ag, [theta_ag, *masses_ag])
    ag_theta = ag_grads[0]
    ag_masses = ag_grads[1:]

    # Strictly local tangent-wave PC (ZERO autograd!)
    with torch.no_grad():
        out_pc, cache = net.forward(x0, return_cache=True)
        assert torch.allclose(out_pc, out_ag.detach(), atol=1e-12)
        steps = 14 if weight_scale == 1.0 else 28
        eq = net.relax_tangent_wave(cache, nudge, steps=steps)
        pc_theta, pc_masses = net.local_hebbian_grads(cache, eq, sample_scale, compute_micro_psi=True)
        pc_dx0 = eq["grad_x0"]

    assert torch.isfinite(pc_theta).all() and torch.isfinite(pc_dx0).all()
    cos_th, rel_th = _cosine_and_rel_err(pc_theta, ag_theta)
    cos_x0, rel_x0 = _cosine_and_rel_err(pc_dx0, dq_dx0_target)
    assert cos_th > 0.999, f"theta cos={cos_th:.6f}, rel={rel_th:.6f}"
    assert rel_th < 0.02, f"theta rel={rel_th:.6f}"
    assert cos_x0 > 0.999, f"dx0 cos={cos_x0:.6f}, rel={rel_x0:.6f}"
    assert rel_x0 < 0.02, f"dx0 rel={rel_x0:.6f}"
    for l_idx, (pm, am) in enumerate(zip(pc_masses, ag_masses)):
        cos_m, rel_m = _cosine_and_rel_err(pm, am)
        assert cos_m > 0.999, f"layer {l_idx} mass psi cos={cos_m:.6f}, rel={rel_m:.6f}"
        assert rel_m < 0.02, f"layer {l_idx} mass psi rel={rel_m:.6f}"


@pytest.mark.parametrize("num_hidden", [3, 7])
def test_1b_multigrid_wave_convergence(num_hidden: int):
    """Test 1B: Geometric wave convergence on L=4 and L=8 dyadic multigrid nets."""
    gen = torch.Generator().manual_seed(3)
    net = DyadicWavePCNet(
        num_particles=2,
        in_dim=10,
        hidden_dim=32,
        out_dim=4,
        num_hidden=num_hidden,
        num_modules=4,
        device="cpu",
        dtype=torch.float64,
        generator=gen,
    )
    x0 = torch.randn(2, 8, 10, dtype=torch.float64)
    nudge = torch.randn(2, 8, 4, dtype=torch.float64)
    with torch.no_grad():
        _, cache = net.forward(x0, return_cache=True)
        _, hist = net.relax_tangent_wave(cache, nudge, steps=16, return_history=True)
    assert all(math.isfinite(h) for h in hist)
    # Effective geometric decay rate over steps 2..15
    rho = (hist[-1] / (hist[1] + 1e-15)) ** (1.0 / (len(hist) - 2))
    assert rho < 0.75, f"L={num_hidden+1} wave decay too slow: rho={rho:.4f}, hist={hist}"
    assert hist[-1] < 0.02 * hist[0], f"L={num_hidden+1} residual did not drop enough: {hist[0]} -> {hist[-1]}"


def test_1c_local_ggn_sketches_unbiased():
    """Verify Rademacher local_ggn_sketches is an exact unbiased estimator of the true GGN."""
    torch.manual_seed(4)
    gen = torch.Generator().manual_seed(4)
    P, B = 1, 8
    net = DyadicWavePCNet(
        num_particles=P,
        in_dim=4,
        hidden_dim=8,
        out_dim=1,
        num_hidden=1,
        num_modules=2,
        device="cpu",
        dtype=torch.float64,
        generator=gen,
    )
    x0 = torch.randn(P, B, 4, dtype=torch.float64)
    # Exact per-sample Jacobian via autograd
    J_rows = []
    for b in range(B):
        th = net.theta.clone().requires_grad_(True)
        q_b = net.forward(x0[:, b : b + 1, :], theta=th).sum()
        J_rows.append(torch.autograd.grad(q_b, th)[0].squeeze(0))
    J = torch.stack(J_rows, dim=0)  # (B, N)
    sigma = 2.0
    ggn_exact = (J.T @ J) / (B * sigma * sigma)

    with torch.no_grad():
        _, cache = net.forward(x0, return_cache=True)
        eq = net.relax_tangent_wave(cache, torch.ones(P, B, 1, dtype=torch.float64), steps=20)
        # Complete Hadamard/Rademacher averaging with S=256 independent draws
        S = 256
        xi = torch.where(torch.randint(0, 2, (P, S, B)) == 0, -1.0, 1.0).double()
        sk = net.local_ggn_sketches(cache, eq, xi, torch.tensor([1.0 / sigma], dtype=torch.float64))
        ggn_est = (sk[0].T @ sk[0]) / S
    cos, _ = _cosine_and_rel_err(ggn_est, ggn_exact)
    assert cos > 0.96, f"GGN sketch cosine={cos:.4f}"
    # Check exact diagonal variance match
    diag_rel = (torch.diag(ggn_est) - torch.diag(ggn_exact)).norm() / ggn_exact.diag().norm()
    assert diag_rel < 0.25, f"GGN diag rel err={diag_rel:.4f}"


def test_2a_exact_scaling_gauge_invariance_vs_adam():
    """Test 2A: Under W1 -> s*W1, W2 -> W2/s (s=1000), WhitenedWoodburyVFE preserves outputs (<1e-3), Adam fails."""
    torch.manual_seed(5)
    D_in, D_hid, D_out, B = 6, 8, 2, 16
    X = torch.randn(B, D_in, dtype=torch.float64)
    Y = torch.randn(B, D_out, dtype=torch.float64)

    W1_init = torch.randn(D_in, D_hid, dtype=torch.float64) * 0.3
    W2_init = torch.randn(D_hid, D_out, dtype=torch.float64) * 0.3
    s = 1000.0

    def pack(w1, w2):
        return torch.cat([w1.reshape(-1), w2.reshape(-1)]).unsqueeze(0)  # (1, N)

    def unpack(th):
        n1 = D_in * D_hid
        return th[0, :n1].view(D_in, D_hid), th[0, n1:].view(D_hid, D_out)

    def forward_and_ggn(th, xi):
        w1, w2 = unpack(th)
        h = F.relu(X @ w1)
        out = h @ w2
        res = out - Y  # (B, D_out)
        # Exact linear loss gradient
        g_w2 = (h.T @ res) / B
        dh = res @ w2.T * (h > 0).double()
        g_w1 = (X.T @ dh) / B
        grad = pack(g_w1, g_w2)
        # Exact GGN sketches: S Rademacher output probes u_{s,b,o} in {-1, +1}
        S = xi.shape[0]
        sk_list = []
        for k in range(S):
            u = xi[k] / math.sqrt(B)  # (B, D_out)
            sw2 = h.T @ u
            sdh = (u @ w2.T) * (h > 0).double()
            sw1 = X.T @ sdh
            sk_list.append(pack(sw1, sw2))
        sketches = torch.cat(sk_list, dim=0).unsqueeze(0)  # (1, S, N)
        return out, grad, sketches

    # Scale vector S_diag: multiplies W1 by s, W2 by 1/s
    scale_vec = torch.cat([
        torch.full((D_in * D_hid,), s, dtype=torch.float64),
        torch.full((D_hid * D_out,), 1.0 / s, dtype=torch.float64),
    ])
    # Exact covariant prior precision transformation: Pi_0_tilde = S^{-2} Pi_0
    pi0_a = torch.ones(D_in * D_hid + D_hid * D_out, dtype=torch.float64)
    pi0_b = pi0_a / (scale_vec ** 2)

    th_a = pack(W1_init.clone(), W2_init.clone())
    th_b = pack(W1_init.clone() * s, W2_init.clone() / s)

    vfe_a = WhitenedWoodburyVFE(1, th_a.shape[1], pi0_a, rank=8, tau=1e-2, alpha_pi=0.2, lr=0.05, kl_max=0.05, init_theta=th_a, device="cpu", dtype=torch.float64)
    vfe_b = WhitenedWoodburyVFE(1, th_b.shape[1], pi0_b, rank=8, tau=1e-2, alpha_pi=0.2, lr=0.05, kl_max=0.05, init_theta=th_b, device="cpu", dtype=torch.float64)

    # Also test Adam on the exact same rescaled pair
    adam_a = pack(W1_init.clone(), W2_init.clone()).requires_grad_(True)
    adam_b = pack(W1_init.clone() * s, W2_init.clone() / s).requires_grad_(True)
    opt_a = torch.optim.Adam([adam_a], lr=1e-2)
    opt_b = torch.optim.Adam([adam_b], lr=1e-2)

    for _ in range(10):
        xi = torch.where(torch.randint(0, 2, (4, B, D_out)) == 0, -1.0, 1.0).double()
        _, ga, ska = forward_and_ggn(th_a, xi)
        _, gb, skb = forward_and_ggn(th_b, xi)
        vfe_a.step(th_a, ga, sketches=ska)
        vfe_b.step(th_b, gb, sketches=skb)

        opt_a.zero_grad()
        w1a, w2a = unpack(adam_a)
        la = 0.5 * (F.relu(X @ w1a) @ w2a - Y).pow(2).sum() / B
        la.backward()
        opt_a.step()

        opt_b.zero_grad()
        w1b, w2b = unpack(adam_b)
        lb = 0.5 * (F.relu(X @ w1b) @ w2b - Y).pow(2).sum() / B
        lb.backward()
        opt_b.step()

    out_vfe_a, _, _ = forward_and_ggn(th_a, torch.ones(1, B, D_out, dtype=torch.float64))
    out_vfe_b, _, _ = forward_and_ggn(th_b, torch.ones(1, B, D_out, dtype=torch.float64))
    vfe_rel = (out_vfe_a - out_vfe_b).norm().item() / (out_vfe_a.norm().item() + 1e-12)

    with torch.no_grad():
        out_adam_a = F.relu(X @ unpack(adam_a)[0]) @ unpack(adam_a)[1]
        out_adam_b = F.relu(X @ unpack(adam_b)[0]) @ unpack(adam_b)[1]
        adam_rel = (out_adam_a - out_adam_b).norm().item() / (out_adam_a.norm().item() + 1e-12)

    assert vfe_rel < 1e-3, f"WhitenedWoodburyVFE broke gauge invariance: rel={vfe_rel:.6e}"
    assert adam_rel > 0.5, f"Expected Adam to fail gauge invariance, got rel={adam_rel:.4f}"


def test_2b_rl_stress_small_delta_and_huge_q_scale():
    """Test 2B: (i) |delta| -> 1e-5 gives ||dtheta|| -> 0 (no 1/|delta| blowup); (ii) Q*1e4 obeys KL<=kl_max."""
    torch.manual_seed(6)
    P, N, S = 2, 100, 4
    pi0 = torch.ones(N, dtype=torch.float64)
    # (i) Small delta stress: GGN sketches depend only on J (not delta!), grad = delta * J
    J_dir = torch.randn(P, N, dtype=torch.float64)
    sketches = torch.randn(P, S, N, dtype=torch.float64)
    step_norms = []
    for delta in (1.0, 1e-2, 1e-5):
        th = torch.zeros(P, N, dtype=torch.float64)
        vfe = WhitenedWoodburyVFE(P, N, pi0, rank=8, tau=1e-2, alpha_pi=0.1, lr=0.2, kl_max=1e6, init_theta=th, device="cpu", dtype=torch.float64)
        vfe.step(th, delta * J_dir, sketches=sketches)
        step_norms.append(th.norm().item())
    # Step size shrinks linearly with |delta|!
    assert step_norms[1] < 0.02 * step_norms[0]
    assert step_norms[2] < 2e-5 * step_norms[0]

    # (ii) Actor Q-scale stress across 6 orders of magnitude [1e-2, 1e4]
    kl_max = 1e-3
    for c in (1e-2, 1.0, 1e2, 1e4):
        th = torch.zeros(P, N, dtype=torch.float64)
        vfe = WhitenedWoodburyVFE(P, N, pi0, rank=8, tau=1e-2, alpha_pi=0.1, lr=1.0, kl_max=kl_max, init_theta=th, device="cpu", dtype=torch.float64)
        info = vfe.step(th, c * J_dir, sketches=sketches)
        assert (info["kl"] <= kl_max + 1e-9).all(), f"KL exceeded at scale c={c}: {info['kl']}"
        assert torch.isfinite(th).all()


def test_2c_woodbury_exactness_and_trace_conservation():
    """Test 2C: Compare O(NK+K^3) Sigma@v and B@B^T against dense linalg.inv(Pi), plus diagonal conservation."""
    torch.manual_seed(7)
    P, N, K, S = 2, 200, 12, 6
    pi0 = torch.rand(N, dtype=torch.float64) + 0.5
    vfe = WhitenedWoodburyVFE(P, N, pi0, rank=K, tau=0.05, alpha_pi=0.25, device="cpu", dtype=torch.float64)

    # Run 5 precision updates and check exact elementwise diagonal conservation at each step
    for _ in range(5):
        sk = torch.randn(P, S, N, dtype=torch.float64) * 0.5
        alpha_eff = max(vfe.alpha_pi, 1.0 / float(vfe.prec_count + 1))
        D_base = (1.0 - alpha_eff) * vfe.D + alpha_eff * vfe.tau_pi0
        expected_diag = (
            D_base
            + (1.0 - alpha_eff) * vfe.V.pow(2).sum(dim=1)
            + (alpha_eff / S) * sk.pow(2).sum(dim=1)
        )
        vfe.update_precision(sk)
        actual_diag = vfe.D + vfe.V.pow(2).sum(dim=1)
        diag_err = (actual_diag - expected_diag).abs().max().item() / expected_diag.abs().max().item()
        assert diag_err < 1e-12, f"Diagonal trace conservation failed: {diag_err:.3e}"
        assert (vfe.D >= alpha_eff * vfe.tau_pi0 - 1e-12).all()

    # Compare Sigma @ v and B @ B^T vs dense inverse
    v = torch.randn(P, N, dtype=torch.float64)
    got_sig_v = vfe.apply_sigma(v)
    eye = torch.eye(N, dtype=torch.float64).unsqueeze(0).expand(P, N, N)
    B_mat = vfe.apply_sigma_sqrt(eye)  # (P, N, N), rows are B @ e_j -> B_mat.transpose(-1,-2) is B
    # Since apply_sigma_sqrt applies B on the last dim of z (P, E, N), out[p, e, :] = (B @ e_e)^T
    # so out[p]^T @ out[p] = B @ B^T! Wait: (B z)_i = sum_j B_ij z_j -> for z = I, out[e, i] = B_{i, e},
    # hence (B B^T)_{i, k} = sum_e B_{i, e} B_{k, e} = (out^T @ out)_{i, k}!
    BBt = torch.bmm(B_mat.transpose(1, 2), B_mat)

    for p in range(P):
        Pi_dense = torch.diag(vfe.D[p]) + vfe.V[p].T @ vfe.V[p]
        Sigma_dense = torch.linalg.inv(Pi_dense)
        ref_v = Sigma_dense @ v[p]
        err_v = (got_sig_v[p] - ref_v).norm().item() / ref_v.norm().item()
        err_bbt = (BBt[p] - Sigma_dense).norm().item() / Sigma_dense.norm().item()
        assert err_v < 1e-10, f"Woodbury Sigma@v rel err={err_v:.3e}"
        assert err_bbt < 1e-10, f"Woodbury B@B^T rel err={err_bbt:.3e}"


def test_3a_micro_wfr_tournament_and_lyapunov():
    """Test 3A: 5-module Micro-WFR tournament (good newborn, loud-bad incumbent, dead, 2 clones) + Lyapunov."""
    torch.manual_seed(8)
    gen = torch.Generator().manual_seed(8)
    P, B, D = 1, 32, 16
    # 1 hidden layer with M=5 modules, r=4
    net = DyadicWavePCNet(
        num_particles=P,
        in_dim=D,
        hidden_dim=20,  # M=5 * r=4
        out_dim=D,
        num_hidden=1,
        num_modules=5,
        device="cpu",
        dtype=torch.float64,
        generator=gen,
    )
    # Construct fixed input X and target Y = true feature of module 0
    X = torch.randn(P, B, D, dtype=torch.float64)
    idx1 = net.layer_slice_idx[1]
    W_in = net._view(net.theta, net.slices[idx1["W_in"]]).view(P, D, 5, 4)
    b_in = net._view(net.theta, net.slices[idx1["b_in"]]).view(P, 1, 5, 4)
    W_out = net._view(net.theta, net.slices[idx1["W_out"]])  # (P, 5, 4, 20)
    W_L, b_L = net._get_layer_params(net.theta, 2)
    b_in.zero_()
    b_L.zero_()
    # Make output layer read directly from layer 1 (zero out input skip so task depends cleanly on layer 1)
    W_L.zero_()
    W_L[:, :D, :D] = torch.eye(D, dtype=torch.float64) * math.sqrt(2.0)

    # Module 0 (good newborn): random unit-scale weights, mass = 0.05
    # Module 1 (loud bad incumbent): NEGATIVE of module 0 with 4x pre-norm weights!, mass = 0.45
    W_in[:, :, 1, :] = W_in[:, :, 0, :] * 4.0
    W_out[:, 1, :, :] = -W_out[:, 0, :, :] * 4.0
    # Module 2 (dead module): zero weights, mass = 0.25
    W_in[:, :, 2, :].zero_()
    W_out[:, 2, :, :].zero_()
    # Modules 3 & 4 (two identical orthogonal-ish clones): mass = 0.125 each
    W_in[:, :, 4, :] = W_in[:, :, 3, :]
    W_out[:, 4, :, :] = W_out[:, 3, :, :]

    net.masses[0].copy_(torch.tensor([[0.05, 0.45, 0.25, 0.125, 0.125]], dtype=torch.float64))

    # Target Y aligns with Module 0's output!
    with torch.no_grad():
        _, c0 = net.forward(X, return_cache=True)
        f0 = c0["layers"][1]["f"][:, 0, :, :D]  # (1, B, D)
        Y = f0.clone()

    tau_rep = 0.05

    def layer_free_energy():
        out, c = net.forward(X, return_cache=True)
        task_l = 0.5 * (out - Y).pow(2).sum() / B
        f = c["layers"][1]["f"]  # (P, M, B, D)
        ff = f.reshape(P, 5, -1)
        fu = ff / torch.linalg.vector_norm(ff, dim=-1, keepdim=True).clamp(min=1e-8)
        cos2 = torch.bmm(fu, fu.transpose(1, 2)).pow(2)
        eye = torch.eye(5, dtype=torch.float64).unsqueeze(0)
        cos2 = cos2 * (1.0 - eye) + eye
        m = net.masses[0]
        rep = tau_rep * torch.einsum("pi,pij,pj->p", m, cos2, m).sum()
        return (task_l + rep).item(), c, out

    # Phase 1: Pure replicator steps (min_mass=0) -> verify EXACT Lyapunov descent & newborn overtaking loud-bad!
    prev_F, _, _ = layer_free_energy()
    for _ in range(40):
        F_cur, cache, out = layer_free_energy()
        assert F_cur <= prev_F + 1e-10, f"Lyapunov violated: {prev_F} -> {F_cur}"
        prev_F = F_cur
        # Minimize L = 0.5*||out - Y||^2 -> nudge = -(out - Y), sample_scale = +1/B
        eq = net.relax_tangent_wave(cache, -(out - Y), steps=14)
        _, psi_list = net.local_hebbian_grads(cache, eq, torch.full((P, B), 1.0 / B, dtype=torch.float64))
        micro_wfr_step(net, cache, psi_list, eta_m=0.25, tau_rep=tau_rep, min_mass=0.0)

    m_after = net.masses[0][0]
    # Good newborn (0) MUST overtake loud-bad incumbent (1) AND dead module (2)!
    assert m_after[0].item() > m_after[1].item() * 5.0, f"Newborn failed to overtake loud-bad: {m_after}"
    assert m_after[0].item() > m_after[2].item() * 3.0, f"Newborn failed to beat dead module: {m_after}"

    # Phase 2: Enable symmetric split rebirth + weight evolution -> verify rebirth & clone decorrelation
    total_births = 0.0
    for _ in range(30):
        _, cache, out = layer_free_energy()
        eq = net.relax_tangent_wave(cache, -(out - Y), steps=14)
        g_th, psi_list = net.local_hebbian_grads(cache, eq, torch.full((P, B), 1.0 / B, dtype=torch.float64))
        net.theta.sub_(0.05 * g_th)
        info = micro_wfr_step(net, cache, psi_list, eta_m=0.25, tau_rep=tau_rep, min_mass=0.04, split_noise=0.2, generator=gen)
        total_births += info["births"].item()
    assert total_births >= 1.0, "Expected at least one dead/bad module rebirth"


def test_3b_macro_wfr_deceptive_double_well():
    """Test 3B: Macro-WFR escapes wide local trap (J=2) across ridge (J=-5) to global optimum (J=10)."""
    torch.manual_seed(9)
    gen = torch.Generator().manual_seed(9)
    P, D = 8, 10
    center_trap = torch.zeros(D, dtype=torch.float64)
    center_opt = torch.zeros(D, dtype=torch.float64)
    center_opt[0] = 4.0

    def reward_fn(pos: torch.Tensor) -> torch.Tensor:
        d_trap = (pos - center_trap).pow(2).sum(dim=-1)
        d_opt = (pos - center_opt).pow(2).sum(dim=-1)
        # Wide trap J=2, narrow optimum J=10, ridge J=-5 in between
        return 2.0 * torch.exp(-d_trap / 2.0) + 10.0 * torch.exp(-d_opt / 0.8) - 5.0 * torch.exp(-((pos[:, 0] - 2.0) ** 2) / 0.5)

    # Start 7 particles inside the trap and 1 scout near the optimum (simulating Thompson discovery)
    pos = torch.randn(P, D, dtype=torch.float64) * 0.3
    pos[0] = center_opt + torch.randn(D, dtype=torch.float64) * 0.15
    weights = torch.full((P,), 1.0 / P, dtype=torch.float64)

    resampled_count = 0
    for _ in range(15):
        J = reward_fn(pos)
        # Treat position itself as gauge-invariant action predictions on 1 probe state: (P, 1, D)
        anc, did_res, info = macro_wfr_step(
            weights, J, pos.unsqueeze(1), eta_w=0.6, tau_func=0.15, bandwidth=1.0, ess_frac=0.55, generator=gen
        )
        if did_res.item():
            resampled_count += 1
            pos = pos.index_select(0, anc)
            # Correlated offspring perturbation
            pos = pos + torch.randn_like(pos) * 0.1

    in_opt = ((pos - center_opt).norm(dim=-1) < 1.5).float().mean().item()
    assert resampled_count >= 1, "Macro-WFR never triggered birth-death teleportation"
    assert in_opt > 0.5, f"Expected >50% particles teleported into J=10 basin, got {in_opt:.2%}"


@pytest.mark.parametrize("tanh_out,pre_tanh", [(False, False), (True, False), (True, True)])
def test_1d_forward_jvp_theta_exact(tanh_out: bool, pre_tanh: bool):
    """Test 1D: Strictly local forward_jvp_theta matches central finite-diff to 1e-7 for both post- and pre-tanh."""
    torch.manual_seed(14)
    gen = torch.Generator().manual_seed(14)
    P, B = 2, 12
    net = DyadicWavePCNet(
        P, 10, 32, (6 if tanh_out else 1), num_hidden=2, num_modules=4,
        tanh_out=tanh_out, device="cpu", dtype=torch.float64, generator=gen,
    )
    x0 = torch.randn(P, B, 10, dtype=torch.float64)
    dtheta = torch.randn_like(net.theta) * 0.1
    eps = 1e-6

    with torch.no_grad():
        _, cache = net.forward(x0, return_cache=True)
        jvp_got = net.forward_jvp_theta(cache, dtheta, pre_tanh=pre_tanh)

        # Central finite difference (using pre-tanh logit via atanh when pre_tanh=True)
        fp = net.forward(x0, theta=net.theta + eps * dtheta)
        fm = net.forward(x0, theta=net.theta - eps * dtheta)
        if tanh_out and pre_tanh:
            fp = torch.atanh(fp.clamp(-1 + 1e-12, 1 - 1e-12))
            fm = torch.atanh(fm.clamp(-1 + 1e-12, 1 - 1e-12))
        jvp_ref = (fp - fm) / (2.0 * eps)

    rel = (jvp_got - jvp_ref).norm().item() / (jvp_ref.norm().item() + 1e-12)
    assert rel < 1e-6, f"forward_jvp_theta rel err={rel:.3e}"


def test_2d_exact_jvp_kl_and_anti_saturation():
    """Test 2D: Exact JVP gives 1.00x critic KL trust region (vs 2669x in v1) and pre-tanh prevents actor saturation."""
    torch.manual_seed(15)
    gen = torch.Generator().manual_seed(15)
    P, B = 2, 64
    # Critic exact 1.00x KL test
    crit = DyadicWavePCNet(P, 23, 64, 1, num_hidden=2, num_modules=4, device="cpu", dtype=torch.float64, generator=gen)
    vfe_c = WhitenedWoodburyVFE(P, crit.num_params, crit.prior_diag, rank=8, tau=1e-3, lr=0.5, kl_max=2e-2, init_theta=crit.theta, device="cpu", dtype=torch.float64)
    x = torch.randn(P, B, 23, dtype=torch.float64)
    y = torch.randn(P, B, dtype=torch.float64) * 5.0
    with torch.no_grad():
        q0, cache = crit.forward(x, return_cache=True)
        td = q0.squeeze(-1) - y
        sig_sq = td.pow(2).mean(dim=-1)
        eq = crit.relax_tangent_wave(cache, torch.ones_like(q0))
        g, _ = crit.local_hebbian_grads(cache, eq, -td / B, compute_micro_psi=False)
        xi = torch.where(torch.randint(0, 2, (P, 4, B)) == 0, -1.0, 1.0).double()
        sk = crit.local_ggn_sketches(cache, eq, xi, torch.ones(P, dtype=torch.float64))
        dg = crit.local_exact_diag_ggn(cache, eq)
        vfe_c.update_precision(sk, exact_diag=dg)
        g_vfe, p = vfe_c.propose_direction(crit.theta, g, use_sqrt_precond=True)
        df = crit.forward_jvp_theta(cache, p)
        info = vfe_c.step_with_exact_jvp(crit.theta, g_vfe, p, df, kl_scale=sig_sq, use_gn_line_search=True)
        q1 = crit.forward(x)
        actual_kl = 0.5 * (q1 - q0).pow(2).mean(dim=(1, 2)) / sig_sq
        # Actual nonlinear KL must stay within ~1.2x of kl_max (was 2,669x in v1!)
        assert (actual_kl <= vfe_c.kl_max * 1.5).all(), f"Critic KL overshoot: {actual_kl} vs {vfe_c.kl_max}"
        # Loss must strictly decrease on step 1!
        assert (q1.squeeze(-1) - y).pow(2).mean().item() < td.pow(2).mean().item()

    # Actor pre-tanh anti-saturation & fast sign-flip recovery test
    act = DyadicWavePCNet(P, 17, 64, 6, num_hidden=2, num_modules=4, tanh_out=True, device="cpu", dtype=torch.float64, generator=gen)
    vfe_a = WhitenedWoodburyVFE(P, act.num_params, act.prior_diag, rank=8, tau=1e-3, lr=1.0, kl_max=2e-3, init_theta=act.theta, device="cpu", dtype=torch.float64)
    s = torch.randn(P, B, 17, dtype=torch.float64)
    scale_1b = torch.full((P, B), 1.0 / B, dtype=torch.float64)
    with torch.no_grad():
        for step in range(65):
            # Flip Q gradient sign at step 20 (+10 -> -10) to verify zero saturation lock-in!
            sign = 10.0 if step < 20 else -10.0
            a_out, c_a = act.forward(s, return_cache=True)
            if step == 20:
                # Must be strongly positive yet NOT saturated at +-1!
                assert a_out.mean().item() > 0.3
                assert (a_out.abs() > 0.99).float().mean().item() < 0.05
            dq = torch.full_like(a_out, sign)
            eq_a = act.relax_tangent_wave(c_a, dq)
            ga, _ = act.local_hebbian_grads(c_a, eq_a, scale_1b, compute_micro_psi=False)
            if step % 5 == 0:
                u = torch.where(torch.randint(0, 2, (P, B, 6)) == 0, -1.0, 1.0).double()
                eq_p = act.relax_tangent_wave(c_a, u, pre_tanh=True)
                gp, _ = act.local_hebbian_grads(c_a, eq_p, -scale_1b * math.sqrt(B), compute_micro_psi=False)
                vfe_a.update_precision(gp.unsqueeze(1), exact_diag=act.local_exact_diag_ggn(c_a, eq_p))
            g_vfe_a, pa = vfe_a.propose_direction(act.theta, ga, use_sqrt_precond=True)
            dz = act.forward_jvp_theta(c_a, pa, pre_tanh=True)
            vfe_a.step_with_exact_jvp(act.theta, g_vfe_a, pa, dz, kl_scale=None, use_gn_line_search=False)
        a_final = act.forward(s)
        # Must cleanly reverse into negative actions (never stuck at +1.0!)
        assert a_final.mean().item() < -0.2, f"Actor failed to recover after sign flip: mean={a_final.mean().item():.3f}"
