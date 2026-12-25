"""Consolidated GPU verification & throughput suite for cleanrl/leap_bng/td7_clean_v1.py.

Verifies in ONE consolidated GPU pytest run:
  1. legacy_elu exact CUDA-graphed parity against epinet_belief_v2_fast bp_ctrl.
  2. ln_elu & ln_situglu critic health under 5x weight stress (vs legacy_elu collapse) + CUDA-graphed updates.
  3. traj_max_backup (Wall B1) boundary masking, monotonicity, and matched-smoothing unbiasedness (~0.5).
  4. nonlocal_pull (Wall B2) exact Q -> 100*Q + 500 scale invariance (< 1e-3) + 1D & 6D bimodal basin-leaping toy.
  5. End-to-end HalfCheetah-v4 CUDA-graphed training + eval telemetry + throughput report across all 4 configs.
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief import epinet_belief_v2_fast as v2f
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _fill_synthetic_replay(
    replay, obs_dim: int, act_dim: int, n: int, device: torch.device, seed: int = 7, *, with_next_a: bool = False
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device=device).manual_seed(seed)
    s = torch.randn(n, obs_dim, device=device, generator=g)
    a = torch.empty(n, act_dim, device=device).uniform_(-1.0, 1.0, generator=g)
    sn = s + 0.1 * torch.randn(n, obs_dim, device=device, generator=g)
    r = (s[:, :act_dim] * a).sum(dim=-1) + torch.sin(s[:, act_dim : 2 * act_dim]).sum(dim=-1) + 0.2 * torch.randn(n, device=device, generator=g)
    term = (torch.rand(n, device=device, generator=g) < 0.05).float()
    if with_next_a:
        na = torch.empty(n, act_dim, device=device).uniform_(-1.0, 1.0, generator=g)
        has_na = (1.0 - term)
        replay.add_batch(s, a, sn, r, term, na, has_na)
        return s, a, sn, r, term, na, has_na
    replay.add_batch(s, a, sn, r, term)
    return s, a, sn, r, term


# ---------------------------------------------------------------------------
# 1. legacy_elu Exact Parity with epinet_belief_v2_fast bp_ctrl
# ---------------------------------------------------------------------------


def _sync_agent_from_ref(ref, new, obs_mean, obs_inv_std) -> None:
    with torch.no_grad():
        new.mu.copy_(ref.mu)
        new.actor_target_w.copy_(ref.actor_target_w)
        new.encoder.load_state_dict(ref.encoder.state_dict())
        new.fixed_encoder.load_state_dict(ref.fixed_encoder.state_dict())
        new.fixed_encoder_target.load_state_dict(ref.fixed_encoder_target.state_dict())
        new.critic.load_state_dict(ref.critic.state_dict())
        new.critic_target.load_state_dict(ref.critic_target.state_dict())
        new.sync_all_shadows()
        ref.obs_mean.copy_(obs_mean)
        ref.obs_inv_std.copy_(obs_inv_std)
        new.obs_mean.copy_(obs_mean)
        new.obs_inv_std.copy_(obs_inv_std)
        ref.max_target.fill_(50.0)
        ref.min_target.fill_(-10.0)
        new.max_target.fill_(50.0)
        new.min_target.fill_(-10.0)


def test_legacy_elu_exact_parity_with_v2_fast_bp_ctrl():
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6

    # 1a. Exact deterministic step-for-step parity vs epinet_belief_v2_fast bp_ctrl (identical RNG draws)
    torch.manual_seed(11)
    torch.cuda.manual_seed_all(11)
    args_ref = v2f.Args(
        mode="bp_ctrl",
        output_bound="proj_box",
        train_epinet_in_ctrl=False,
        buffer_size=4096,
        batch_size=256,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=256,
        compile=False,
        use_cuda_graphs=False,
    )
    args_new = td7.Args(
        critic_arch="legacy_elu",
        traj_max_backup=False,
        nonlocal_pull=False,
        buffer_size=4096,
        batch_size=256,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=256,
        compile=False,
        use_cuda_graphs=False,
    )

    ref = v2f.EpinetBeliefAgent(obs_dim, act_dim, args_ref, device)
    new = td7.TD7CleanAgent(obs_dim, act_dim, args_new, device)
    assert ref.use_fast_triton and new.use_triton_critic and new.use_triton_encoder

    obs_mean = torch.randn(obs_dim, device=device) * 0.2
    obs_inv_std = torch.ones(obs_dim, device=device) * 0.8
    _sync_agent_from_ref(ref, new, obs_mean, obs_inv_std)

    s, a, sn, r, term = _fill_synthetic_replay(ref.replay, obs_dim, act_dim, 2048, device, seed=99)
    new.replay.add_batch(s, a, sn, r, term)

    # Run 1 full block (4 critic + 4 enc + 2 actor steps) before priority resampling avoids
    # benign duplicate-index write races in _update_lap_prio_metrics_kernel on small replays.
    torch.manual_seed(777)
    torch.cuda.manual_seed_all(777)
    ref.run_updates(4)
    torch.cuda.synchronize()

    torch.manual_seed(777)
    torch.cuda.manual_seed_all(777)
    new.run_updates(4)
    torch.cuda.synchronize()

    for slot, name in ((0, "enc_loss"), (1, "crit_loss"), (2, "q_mean"), (3, "abs_td"), (4, "floor"), (6, "actor_loss")):
        v_ref = float(ref.metrics[slot].item())
        v_new = float(new.metrics[slot].item())
        assert math.isfinite(v_new), f"nonfinite {name}"
        assert abs(v_ref - v_new) < 1e-5, f"{name} mismatch: ref={v_ref:.6f} vs new={v_new:.6f}"

    mu_diff = (ref.mu - new.mu).abs().max().item()
    crit_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(ref.critic.parameters(), new.critic.parameters()))
    enc_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(ref.encoder.parameters(), new.encoder.parameters()))
    print(f"[parity vs v2_fast bp_ctrl] mu_diff={mu_diff:.2e} crit_diff={crit_diff:.2e} enc_diff={enc_diff:.2e}")
    assert mu_diff < 1e-5
    assert crit_diff < 1e-5
    assert enc_diff < 1e-5

    # 1b. Verify CUDA-graphed + compiled legacy_elu runs cleanly with identical initial state
    args_cg = td7.Args(
        critic_arch="legacy_elu",
        traj_max_backup=False,
        nonlocal_pull=False,
        buffer_size=4096,
        batch_size=256,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=256,
        compile=True,
        use_cuda_graphs=True,
    )
    new_cg = td7.TD7CleanAgent(obs_dim, act_dim, args_cg, device)
    assert new_cg._graphs is not None and len(new_cg._graphs) == 3
    _sync_agent_from_ref(ref, new_cg, obs_mean, obs_inv_std)
    new_cg.replay.add_batch(s, a, sn, r, term)
    new_cg.run_updates(16)
    torch.cuda.synchronize()
    for slot in (0, 1, 2, 3, 4, 6):
        assert math.isfinite(float(new_cg.metrics[slot].item())), f"cuda-graph nonfinite metric[{slot}]"


# ---------------------------------------------------------------------------
# 2. ln_elu & ln_situglu Critic Health Under 5x Weight Stress + CUDA Graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("critic_arch", ["ln_elu", "ln_situglu"])
def test_ln_critics_health_and_cuda_graph_training(critic_arch: str):
    device = torch.device("cuda")
    obs_dim, act_dim = 17, 6

    torch.manual_seed(21)
    torch.cuda.manual_seed_all(21)
    args = td7.Args(
        critic_arch=critic_arch,
        traj_max_backup=(critic_arch == "ln_situglu"),
        nonlocal_pull=(critic_arch == "ln_situglu"),
        buffer_size=4096,
        batch_size=256,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=16,
        compile=True,
        use_cuda_graphs=True,
    )
    agent = td7.TD7CleanAgent(obs_dim, act_dim, args, device)
    assert agent.use_triton_encoder and not agent.use_triton_critic
    _fill_synthetic_replay(agent.replay, obs_dim, act_dim, 2048, device, seed=42, with_next_a=True)

    # Run CUDA-graphed training including hard target updates
    agent.run_updates(32)
    torch.cuda.synchronize()
    for slot in (0, 1, 2, 3, 4, 6):
        assert math.isfinite(float(agent.metrics[slot].item())), f"{critic_arch} nonfinite metric[{slot}]"
    if critic_arch == "ln_situglu":
        for slot in (8, 9, 10, 11):
            assert math.isfinite(float(agent.metrics[slot].item())), f"ln_situglu+b1+b2 nonfinite metric[{slot}]"
        assert float(agent.tau_a.item()) >= 1e-3, f"tau_a failed to initialize: {agent.tau_a.item()}"

    # Full-rank nonlinear SALE embeddings representing learned dynamics features
    g = torch.Generator(device=device).manual_seed(303)
    x_eval = torch.randn(512, obs_dim, device=device, generator=g)
    a_eval = torch.empty(512, act_dim, device=device).uniform_(-1.0, 1.0, generator=g)
    zs_rich = td7.avg_l1_norm(torch.randn(512, args.zs_dim, device=device, generator=g))
    zsa_rich = torch.randn(512, args.zs_dim, device=device, generator=g)

    diag_base = td7.inspect_critic_health(agent.critic, x_eval, a_eval, zsa_rich, zs_rich)
    rank_base = float(diag_base["critic/h2_eff_rank"].item())
    assert diag_base["critic/dead_q1_frac"].item() < 0.05
    assert diag_base["critic/dead_q2_frac"].item() < 0.05
    assert rank_base > 20.0

    # Apply 5x linear weight stress (where legacy_elu collapses!)
    with torch.no_grad():
        for layer in (agent.critic.q0, agent.critic.q1, agent.critic.q2):
            layer.weight.mul_(5.0)
            layer.bias.mul_(5.0)

    diag_5x = td7.inspect_critic_health(agent.critic, x_eval, a_eval, zsa_rich, zs_rich)
    dq1 = float(diag_5x["critic/dead_q1_frac"].item())
    dq2 = float(diag_5x["critic/dead_q2_frac"].item())
    rank_5x = float(diag_5x["critic/h2_eff_rank"].item())
    print(f"[health 5x stress {critic_arch}] dead_q1={dq1:.5f} dead_q2={dq2:.5f} h2_eff_rank={rank_5x:.1f} (base={rank_base:.1f})")
    assert dq1 < 0.05, f"{critic_arch} dead_q1_frac={dq1} >= 0.05"
    assert dq2 < 0.05, f"{critic_arch} dead_q2_frac={dq2} >= 0.05"
    assert rank_5x > 20.0, f"{critic_arch} h2_eff_rank={rank_5x} <= 20"
    assert abs(rank_5x - rank_base) / rank_base < 1e-3, "LN critic should be scale-invariant to 5x weight stress"

    # Contrast: verify legacy_elu suffers massive dead neurons under the exact same 5x weight stress
    if critic_arch == "ln_elu":
        leg = td7.TwinQCritic(obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        with torch.no_grad():
            for layer in (leg.q0, leg.q1, leg.q2):
                layer.weight.mul_(5.0)
                layer.bias.mul_(5.0)
            leg_diag = td7.inspect_critic_health(leg, x_eval, a_eval, zsa_rich, zs_rich)
        print(
            f"[health 5x stress legacy_elu] dead_q1={leg_diag['critic/dead_q1_frac'].item():.4f} "
            f"dead_q2={leg_diag['critic/dead_q2_frac'].item():.4f} "
            f"h2_eff_rank={leg_diag['critic/h2_eff_rank'].item():.1f}"
        )
        assert leg_diag["critic/dead_q2_frac"].item() > 0.15


# ---------------------------------------------------------------------------
# 3. traj_max_backup (Wall B1) Mechanics & Matched-Smoothing Unbiasedness
# ---------------------------------------------------------------------------


def test_traj_max_backup_mechanics_and_unbiased_smoothing():
    device = torch.device("cuda")
    T, E, A = 16, 4, 6
    torch.manual_seed(33)

    # 3a. Rollout boundary, termination, and truncation masking
    actions = torch.randn(T, E, A, device=device)
    terms = torch.zeros(T, E, device=device)
    truncs = torch.zeros(T, E, device=device)
    terms[3, 0] = 1.0
    truncs[7, 1] = 1.0
    terms[10, 2] = 1.0
    truncs[10, 2] = 1.0

    next_a, has_next = td7.compute_rollout_next_actions(actions, terms, truncs)
    # Last step T-1 is strictly 0 across all envs
    assert (has_next[-1] == 0.0).all()
    assert (next_a[-1] == 0.0).all()
    # Episode termination & truncation steps are strictly 0
    for t_b, e_b in ((3, 0), (7, 1), (10, 2)):
        assert has_next[t_b, e_b].item() == 0.0
        assert (next_a[t_b, e_b] == 0.0).all()
    # All non-boundary steps strictly 1 and match actions[t+1]
    expected_valid = torch.ones(T, E, device=device)
    expected_valid[-1] = 0.0
    expected_valid[3, 0] = 0.0
    expected_valid[7, 1] = 0.0
    expected_valid[10, 2] = 0.0
    assert torch.equal(has_next, expected_valid)
    valid_mask = expected_valid[:-1].bool()
    assert torch.equal(next_a[:-1][valid_mask], actions[1:][valid_mask])

    # 3b. Monotonicity & matched-smoothing unbiasedness (~0.5 when next_a_rep == mu(s'))
    obs_dim = 17
    args = td7.Args(
        critic_arch="legacy_elu",
        traj_max_backup=True,
        nonlocal_pull=False,
        buffer_size=4096,
        batch_size=256,
        compile=False,
        use_cuda_graphs=False,
    )
    agent = td7.TD7CleanAgent(obs_dim, A, args, device)
    N = 4096
    x_next = torch.randn(N, obs_dim, device=device)
    r = torch.zeros(N, 1, device=device)
    nd = torch.ones(N, 1, device=device)
    min_t = torch.tensor(-1e4, device=device)
    max_t = torch.tensor(1e4, device=device)

    with torch.no_grad():
        ft_zs = agent.fixed_encoder_target.zs(x_next)
        mu_next = agent.actor_target_eval(x_next)
        n1 = torch.randn(N, A, device=device)
        n2 = torch.randn(N, A, device=device)

        # Case 1: next_a_rep == mu(s') with has_next == 1 -> matched smoothing => replay_max_frac ~ 0.5
        has_all = torch.ones(N, 1, device=device)
        q_targ_same, rmax_frac_same = agent._compute_bellman_targets(
            x_next, r, nd, mu_next, has_all, n1, n2, min_t, max_t, ft_zs, use_legacy_eval=True
        )
        frac_val = float(rmax_frac_same.item())
        print(f"[traj_max matched smoothing] replay_max_frac={frac_val:.4f} (expected ~0.50)")
        assert 0.45 <= frac_val <= 0.55, f"unbiasedness failed: replay_max_frac={frac_val}"

        # Case 2: Monotonicity q_next >= q_next_mu when has_next == 1, and exact equality when has_next == 0
        rand_next_a = torch.empty(N, A, device=device).uniform_(-1.0, 1.0)
        has_half = torch.cat([torch.ones(N // 2, 1, device=device), torch.zeros(N // 2, 1, device=device)], dim=0)
        q_targ_b1, _ = agent._compute_bellman_targets(
            x_next, r, nd, rand_next_a, has_half, n1, n2, min_t, max_t, ft_zs, use_legacy_eval=True
        )
        eps1 = (n1 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        q_mu_only = agent._eval_target_critic_legacy(x_next, (mu_next + eps1).clamp(-1.0, 1.0), ft_zs).squeeze(-1)
        q_mu_targ = args.gamma * q_mu_only
        # Valid half: strictly >= q_mu_targ
        assert (q_targ_b1[: N // 2] >= q_mu_targ[: N // 2] - 1e-5).all()
        # Masked half (has_next == 0): strictly == q_mu_targ
        assert (q_targ_b1[N // 2 :] - q_mu_targ[N // 2 :]).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. nonlocal_pull (Wall B2) Exact Scale Invariance & 1D/6D Bimodal Basin Leap
# ---------------------------------------------------------------------------


def test_nonlocal_pull_scale_invariance_and_bimodal_basin_leap():
    device = torch.device("cuda")
    torch.manual_seed(55)
    B, obs_dim, act_dim = 256, 17, 6

    # 4a. Exact scale invariance under Q -> 100*Q + 500
    layout = td7.SiTUGLUActorLayout(obs_dim, act_dim, hidden_dim=64)
    mu = layout.init_single(device, readout_gain=0.2).requires_grad_(True)
    x = torch.randn(B, obs_dim, device=device)
    a_rep = torch.empty(B, act_dim, device=device).uniform_(-1.0, 1.0)
    # Smooth quadratic-plus-sinusoid surrogate critic Q1, Q2
    w1 = torch.randn(obs_dim, act_dim, device=device) * 0.5
    w2 = torch.randn(obs_dim, act_dim, device=device) * 0.5

    def eval_q_pair(states: torch.Tensor, acts: torch.Tensor, scale: float, shift: float):
        proj = states @ w1
        q1 = -(acts - 0.5 * torch.tanh(proj)).square().sum(dim=-1) + 0.3 * torch.sin(acts * 2.0).sum(dim=-1)
        q2 = q1 - 0.1 * (acts @ w2.T).abs().mean(dim=-1)
        return scale * q1 + shift, scale * q2 + shift

    def grad_ratio_under_transform(scale: float, shift: float) -> tuple[float, torch.Tensor]:
        a_0 = layout.forward_single(x, mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        q1_0, q2_0 = eval_q_pair(x, a_leaf, scale, shift)
        q_bar_0 = 0.5 * (q1_0 + q2_0)
        (da_q,) = torch.autograd.grad(-q_bar_0.mean(), (a_leaf,))

        with torch.no_grad():
            q1_r, q2_r = eval_q_pair(x, a_rep, scale, shift)
            q_min_r = torch.minimum(q1_r, q2_r)
            tau_zero = torch.zeros((), device=device)
            da_nl, _, _, _, _, ratio_a = td7.compute_nonlocal_pull_terms(
                q_min_r, q_bar_0.detach(), a_0.detach(), a_rep, da_q, tau_zero,
                beta_awr=0.25, lambda_nl=0.5, w_max=15.0,
            )

        (g_mu_q,) = torch.autograd.grad(a_0, (mu,), grad_outputs=da_q, retain_graph=True)
        (g_mu_nl,) = torch.autograd.grad(a_0, (mu,), grad_outputs=da_nl)
        param_ratio = float((g_mu_nl.norm() / g_mu_q.norm()).item())
        return param_ratio, ratio_a

    r1, ra1 = grad_ratio_under_transform(1.0, 0.0)
    r2, ra2 = grad_ratio_under_transform(100.0, 500.0)
    rel_err = abs(r1 - r2) / max(abs(r1), 1e-8)
    print(f"[scale invariance] Q(1,0) ratio={r1:.6f}, Q(100,500) ratio={r2:.6f}, rel_err={rel_err:.2e}")
    assert r1 > 0.01, "test setup must have active non-local pull"
    assert rel_err < 1e-3, f"scale invariance violated: rel_err={rel_err}"
    assert abs(float(ra1.item()) - float(ra2.item())) / max(float(ra1.item()), 1e-8) < 1e-3

    # 4b. 1D and 6D Bimodal Basin-Leaping Toy
    # Local peak at a = -0.7 (height 1.0), deep valley at a = 0, global peak at a = +0.8 (height 2.2)
    for dim in (1, 6):
        c_local = torch.full((dim,), -0.7, device=device)
        c_global = torch.full((dim,), +0.8, device=device)
        sigma2 = 0.22 * 0.22

        def q_bimodal(a: torch.Tensor) -> torch.Tensor:
            d1 = (a - c_local).square().mean(dim=-1)
            d2 = (a - c_global).square().mean(dim=-1)
            return 1.0 * torch.exp(-d1 / (2.0 * sigma2)) + 2.2 * torch.exp(-d2 / (2.0 * sigma2))

        # Replay mixture with both modes present (50% local peak, 50% global peak)
        n_rep = 256
        g = torch.Generator(device=device).manual_seed(100 + dim)
        n_glob = n_rep // 2
        rep_loc = (c_local + 0.08 * torch.randn(n_rep - n_glob, dim, device=device, generator=g)).clamp(-1.0, 1.0)
        rep_glb = (c_global + 0.08 * torch.randn(n_glob, dim, device=device, generator=g)).clamp(-1.0, 1.0)
        a_rep_toy = torch.cat([rep_loc, rep_glb], dim=0)
        q_rep_toy = q_bimodal(a_rep_toy)

        # Plain dQ/da baseline starting inside left basin (-0.62)
        u_plain = torch.full((dim,), -0.62, device=device, requires_grad=True)
        opt_plain = torch.optim.Adam([u_plain], lr=0.05)
        for _ in range(300):
            opt_plain.zero_grad()
            a0 = td7.ProjectedBoxClamp.apply(u_plain).unsqueeze(0).expand(n_rep, -1)
            loss = -q_bimodal(a0).mean()
            loss.backward()
            opt_plain.step()
        a_plain_final = float(td7.ProjectedBoxClamp.apply(u_plain).detach().mean().item())

        # Non-local pull starting from the EXACT same left-basin point (-0.62)
        u_nl = torch.full((dim,), -0.62, device=device, requires_grad=True)
        opt_nl = torch.optim.Adam([u_nl], lr=0.05)
        tau_a = torch.zeros((), device=device)
        final_w_mean = 1.0
        for _ in range(300):
            opt_nl.zero_grad()
            a0 = td7.ProjectedBoxClamp.apply(u_nl).unsqueeze(0).expand(n_rep, -1)
            a_leaf = a0.detach().requires_grad_(True)
            q0 = q_bimodal(a_leaf)
            (da_q,) = torch.autograd.grad(-q0.mean(), (a_leaf,))
            with torch.no_grad():
                da_nl, new_tau, _, _, w_mean, _ = td7.compute_nonlocal_pull_terms(
                    q_rep_toy, q0.detach(), a0.detach(), a_rep_toy, da_q, tau_a,
                    beta_awr=0.25, lambda_nl=0.5, w_max=15.0,
                )
                tau_a.copy_(new_tau)
                final_w_mean = float(w_mean.item())
            a0.backward(da_q + da_nl)
            opt_nl.step()
        a_nl_final = float(td7.ProjectedBoxClamp.apply(u_nl).detach().mean().item())
        print(
            f"[bimodal toy {dim}D] plain_final={a_plain_final:+.4f} (trapped~-0.70) | "
            f"nl_final={a_nl_final:+.4f} (target~+0.80) | final_w_nl={final_w_mean:.6f}"
        )
        assert abs(a_plain_final - (-0.7)) < 0.05, f"{dim}D plain should stay trapped at -0.7, got {a_plain_final}"
        assert abs(a_nl_final - (+0.8)) < 0.05, f"{dim}D nonlocal_pull should leap to +0.8, got {a_nl_final}"
        assert final_w_mean < 1e-2, f"{dim}D w_nl should vanish at global peak, got {final_w_mean}"


# ---------------------------------------------------------------------------
# 5. End-to-End HalfCheetah-v4 CUDA-Graphed Run + Throughput Benchmark
# ---------------------------------------------------------------------------


def test_end_to_end_halfcheetah_and_throughput_report(tmp_path: Path):
    configs = [
        ("legacy_elu", False, False),
        ("ln_elu", False, False),
        ("ln_situglu", False, False),
        ("legacy_elu", True, True),
    ]
    rows = []
    for critic_arch, traj_max, nl_pull in configs:
        label = f"{critic_arch}" + ("+b1+b2" if (traj_max and nl_pull) else "")
        run_dir = tmp_path / label
        args = td7.Args(
            exp_name=f"test_{label}",
            seed=1,
            env_id="HalfCheetah-v4",
            total_timesteps=28_672,  # warmup(0) + 14 rollouts of 2048 -> 4096 learning_starts + 12 updated rollouts
            num_envs=16,
            num_steps=128,
            env_threads=2,
            stagger_phases=False,
            critic_arch=critic_arch,
            traj_max_backup=traj_max,
            nonlocal_pull=nl_pull,
            buffer_size=100_000,
            batch_size=256,
            learning_starts=4_096,
            critic_updates_per_rollout=512,
            policy_freq=2,
            target_update_rate=256,
            graph_block_size=16,
            compile=True,
            use_cuda_graphs=True,
            eval_freq=20_000,
            eval_eps=4,
            diag_interval_rollouts=6,
            log_interval_rollouts=4,
            save_model=False,
            run_dir=str(run_dir),
        )
        summary = td7.train(args)
        agent = summary["agent"]
        assert summary["training_steps"] > 0
        assert len(summary["eval_returns"]) >= 1
        assert "critic/dead_q1_frac" in summary["last_diag"]
        assert "critic/h2_eff_rank" in summary["last_diag"]
        if traj_max:
            assert "leap/replay_max_frac" in summary["last_logged"]
        if nl_pull:
            for k in ("leap/nl_jump_frac", "leap/nl_w_mean", "leap/nl_grad_ratio", "leap/tau_a"):
                assert k in summary["last_logged"]

        # Steady-state CUDA-graphed update timing (5 rollouts = 5 * 512 critic steps)
        agent.run_updates(512)  # warm steady state
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_bench = 5
        for _ in range(n_bench):
            agent.run_updates(512)
        torch.cuda.synchronize()
        update_ms = (time.perf_counter() - t0) * 1000.0 / n_bench
        # Projected steady-state SPS at 2048 steps/rollout (including ~15ms host env/rollout overhead)
        proj_sps_update_only = 2048.0 / (update_ms / 1000.0)
        proj_sps_e2e = 2048.0 / ((update_ms + 15.0) / 1000.0)
        rows.append((
            label,
            update_ms,
            proj_sps_update_only,
            proj_sps_e2e,
            summary["last_diag"]["critic/dead_q1_frac"],
            summary["last_diag"]["critic/dead_q2_frac"],
            summary["last_diag"]["critic/h2_eff_rank"],
        ))

    print("\n=== TD7 Clean v1 Throughput Report (512 critic + 256 actor + 512 enc steps/rollout) ===")
    print(f"{'config':<24} {'update_ms/roll':>14} {'upd_only_SPS':>14} {'proj_e2e_SPS':>14} {'dead1':>8} {'dead2':>8} {'h2_rank':>9}")
    for label, ms, sps_u, sps_e, d1, d2, rank in rows:
        print(f"{label:<24} {ms:14.2f} {sps_u:14.0f} {sps_e:14.0f} {d1:8.4f} {d2:8.4f} {rank:9.1f}")
    # Sanity check: legacy_elu should be fast!
    assert rows[0][1] < 250.0, f"legacy_elu update_ms unexpectedly slow: {rows[0][1]:.2f}ms"
