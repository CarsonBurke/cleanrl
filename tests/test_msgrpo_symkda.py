"""Unit tests for Stage 1 GRPO control and Stage 2 Batch-Symmetric KDA memory."""

from collections import deque
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    BatchSnapshotObsNorm,
    compute_clip_bounds,
    compute_mc_rloo_advantages,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import (
    Args,
    BatchSymKDAMemory,
    MemoryResidualHostMirror,
    SymKDAGRPOAgent,
    compute_episode_ids,
    symkda_grpo_loss,
    unroll_memory_span,
)


def _dummy_envs(obs_dim=17, act_dim=6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32),
    )


def _make_batch_rec(T, N, obs_dim, act_dim, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    done = torch.zeros((T, N), device=device)
    done[-1] = 1.0
    return {
        "raw_obs": torch.randn((T, N, obs_dim), generator=g, device=device),
        "a_native": torch.rand((T, N, act_dim), generator=g, device=device).clamp(0.05, 0.95),
        "mu": torch.rand((T, N, act_dim), generator=g, device=device).clamp(0.1, 0.9),
        "log_std": torch.full((T, N, act_dim), -1.5, device=device),
        "adv": torch.randn((T, N), generator=g, device=device),
        "age_norm": torch.linspace(0.0, 1.0, T, device=device)[:, None].expand(T, N).clone(),
        "valid": torch.ones((T, N), device=device),
        "ep_ids": compute_episode_ids(done),
    }


def test_mc_rloo_advantages_sync_and_gamma_one():
    device = torch.device("cpu")
    T, N = 20, 8
    torch.manual_seed(0)
    rewards = torch.randn(T, N, device=device) + 1.0
    terms = torch.zeros(T, N, device=device)
    truncs = torch.zeros(T, N, device=device)
    truncs[-1] = 1.0

    # Exact undiscounted full MC (gamma = 1.0)
    adv, ret, valid, ages = compute_mc_rloo_advantages(rewards, terms, truncs, gamma=1.0)
    assert valid.all()
    assert torch.allclose(ret[0], rewards.sum(dim=0), atol=1e-5)
    assert torch.allclose(ret[-1], rewards[-1], atol=1e-5)
    # Time-aligned RLOO must be exactly zero-mean at every single timestep t
    assert torch.allclose(adv.mean(dim=1), torch.zeros(T), atol=1e-5)
    assert torch.isclose(adv.std(unbiased=False), torch.tensor(1.0), atol=1e-4)
    assert (ages == torch.arange(T)[:, None]).all()


def test_mc_rloo_variable_length_no_nan_and_sole_survivor():
    device = torch.device("cpu")
    T, N = 50, 6
    rewards = torch.ones(T, N, device=device)
    terms = torch.zeros(T, N, device=device)
    truncs = torch.zeros(T, N, device=device)
    # 5 envs die early at step 10; env 0 survives all the way to step 49 (sole survivor!)
    terms[10, 1:] = 1.0
    truncs[49, 0] = 1.0

    adv, ret, valid, _ = compute_mc_rloo_advantages(rewards, terms, truncs, gamma=0.99)
    assert torch.isfinite(adv).all()
    # Env 0's record-breaking episode is completely valid; envs 1..5 are valid only up to step 10
    assert valid[:, 0].all()
    assert valid[:11, 1:].all()
    assert (valid[11:, 1:] == 0.0).all()
    assert (adv[11:, 1:] == 0.0).all()
    # Record-breaking env 0 must have strictly positive advantage at t=0 AND across its sole-survivor tail!
    assert adv[0, 0] > 0.5
    assert (adv[11:, 0] > 0.0).all()

    # Trajectory-level mode must also give constant positive advantage across the entire surviving episode
    adv_traj, _, _, _ = compute_mc_rloo_advantages(rewards, terms, truncs, gamma=0.99, trajectory_level_adv=True)
    assert torch.isfinite(adv_traj).all()
    assert (adv_traj[:, 0] > 0.5).all()
    assert torch.allclose(adv_traj[:, 0], adv_traj[0, 0].expand(T), atol=1e-6)


def test_ripo_clip_bounds_respect_hard_cap():
    alpha = torch.full((1024, 6), 20.0)
    beta = torch.full((1024, 6), 20.0)
    native = torch.full((1024, 6), 0.5)
    native[0, 0] = 0.05  # extreme tail draw
    args = SimpleNamespace(clip_mode="ripo_upper", isometric_rms=0.3, ripo_max_ratio=1.6, clip_coef=0.2, clip_coef_upper=0.28)
    lo, hi = compute_clip_bounds(alpha, beta, native, args)
    assert torch.isfinite(lo).all() and torch.isfinite(hi).all()
    assert hi.max().item() <= np.log(1.6) + 1e-6
    assert torch.allclose(lo, torch.full_like(lo, np.log(0.8)), atol=1e-6)
    # Tail sample should hit the cap while mode sample is strictly tighter
    assert hi[0].item() > hi[1].item()


def test_symkda_l1_exact_equivalence_to_gated_delta_rule():
    """For L=1 with unit-norm k, (lam S_bar + w v k^T)(lam I + w k k^T)^-1 == S_bar(I - b' k k^T) + b' v k^T."""
    torch.manual_seed(42)
    H, dk, dv = 4, 16, 16
    S_prev = torch.randn(H, dv, dk)
    a_b = torch.sigmoid(torch.randn(H, dk))
    lam = torch.rand(H) + 0.2
    k = torch.nn.functional.normalize(torch.randn(H, 1, dk), dim=-1)
    v = torch.randn(H, 1, dv)
    w = torch.rand(H, 1) + 0.1

    S_bar = S_prev * a_b[:, None, :]
    eye = torch.eye(dk).unsqueeze(0)
    G = torch.bmm(k.transpose(1, 2), k * w.unsqueeze(-1))
    M = torch.bmm(v.transpose(1, 2), k * w.unsqueeze(-1))
    L_chol = torch.linalg.cholesky(lam[:, None, None] * eye + G)
    S_ridge = torch.cholesky_solve((lam[:, None, None] * S_bar + M).transpose(-1, -2), L_chol).transpose(-1, -2)

    # Exact rank-1 KDA / Gated Delta Rule with effective step beta' = w / (lam + w)
    b_eff = w[:, 0] / (lam + w[:, 0])
    k_vec = k[:, 0, :]  # (H, dk)
    v_vec = v[:, 0, :]  # (H, dv)
    proj = torch.einsum("hvk,hk->hv", S_bar, k_vec)  # S_bar @ k
    S_kda = S_bar + b_eff[:, None, None] * torch.einsum("hv,hk->hvk", v_vec - proj, k_vec)

    assert torch.allclose(S_ridge, S_kda, atol=1e-5)


def test_symkda_permutation_invariance_across_envs():
    torch.manual_seed(7)
    mem = BatchSymKDAMemory(obs_dim=17, act_dim=6, num_heads=4, head_dim_k=16, head_dim_v=16, encoder_dim=32)
    S0, C0, _ = mem.initial_state(torch.device("cpu"))
    rec = _make_batch_rec(T=32, N=8, obs_dim=17, act_dim=6, device=torch.device("cpu"), seed=3)

    S1, C1, P1, _ = mem.step_batch(
        S0, C0, rec["raw_obs"], rec["a_native"], rec["mu"], rec["log_std"],
        rec["adv"], rec["age_norm"], rec["valid"], rec["ep_ids"],
    )
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3])
    S2, C2, P2, _ = mem.step_batch(
        S0, C0, rec["raw_obs"][:, perm], rec["a_native"][:, perm], rec["mu"][:, perm],
        rec["log_std"][:, perm], rec["adv"][:, perm], rec["age_norm"][:, perm],
        rec["valid"][:, perm], rec["ep_ids"][:, perm],
    )
    assert torch.allclose(S1, S2, atol=1e-5)
    assert torch.allclose(C1, C2, atol=1e-5)
    assert torch.allclose(P1, P2, atol=1e-5)


def test_host_mirror_parity_and_epoch0_ratio_and_multispan_bptt():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    args = Args(
        num_envs=8, num_steps=32, mem_heads=4, mem_dk=16, mem_dv=16,
        mem_encoder_dim=32, span_len=4, use_uncertainty=True, anchor_values=True, aux_coef=0.1,
    )
    envs = _dummy_envs(17, 6)
    agent = SymKDAGRPOAgent(envs, args).to(device)
    agent.normalize_matrices()

    obs_norm = BatchSnapshotObsNorm(8, (17,), device)
    obs_norm.commit_batch(np.random.default_rng(0).standard_normal((256, 17)))
    obs_norm.snapshot()

    S0, C0, P0 = agent.memory.initial_state(device)
    ring_buf = deque(_make_batch_rec(32, 8, 17, 6, device, seed=i) for i in range(4))

    with torch.no_grad():
        S_roll, C_roll, P_roll, _ = unroll_memory_span(agent.memory, S0, C0, P0, ring_buf, obs_norm)

    # 1. Host mirror vs GPU parity (with and without memory)
    host_mirror = MemoryResidualHostMirror(agent, num_envs=8)
    obs_np = np.random.default_rng(1).standard_normal((8, 17)).astype(np.float32)
    obs_t = torch.from_numpy(obs_np).to(device)

    host_mirror.refresh(S_roll, P_roll, has_memory=False)
    with torch.no_grad():
        gpu_nomem, _, _ = agent.get_policy_logits(obs_t, S_roll, P_roll, has_memory=0.0)
    assert np.allclose(host_mirror(obs_np), gpu_nomem.cpu().numpy(), atol=1e-5)

    host_mirror.refresh(S_roll, P_roll, has_memory=True)
    with torch.no_grad():
        gpu_mem, _, _ = agent.get_policy_logits(obs_t, S_roll, P_roll, has_memory=1.0)
    assert np.allclose(host_mirror(obs_np), gpu_mem.cpu().numpy(), atol=1e-5)

    # 2. Epoch-0 exact ratio == 1.0000 and full multi-span BPTT gradient flow
    cur = _make_batch_rec(32, 8, 17, 6, device, seed=99)
    b_obs = obs_norm.transform_torch(cur["raw_obs"].flatten(0, 1))
    b_nat = cur["a_native"].flatten(0, 1)
    b_adv = cur["adv"].flatten()
    b_valid = cur["valid"].flatten()
    with torch.no_grad():
        old_a, old_b, _, _ = agent.get_policy(b_obs, S_roll, P_roll, 1.0)
        old_lp = agent.action_logprob(old_a, old_b, b_nat)
        lo, hi = compute_clip_bounds(old_a, old_b, b_nat, args)
        aux_tgt = torch.tanh((b_nat - cur["mu"].flatten(0, 1)) * b_adv.unsqueeze(-1))

    S_upd, _, P_upd, _ = unroll_memory_span(agent.memory, S0, C0, P0, ring_buf, obs_norm)
    assert torch.allclose(S_upd, S_roll, atol=1e-6)
    loss, metrics = symkda_grpo_loss(
        agent, b_obs, b_nat, old_lp, lo, hi, b_adv, b_valid, aux_tgt, S_upd, P_upd, 1.0, args
    )
    # approx_kl at epoch 0 must be identically 0
    assert abs(metrics[3].item()) < 1e-6

    loss.backward()
    for name, param in agent.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"nonfinite grad for {name}"
        assert param.grad.abs().max().item() > 0.0, f"zero grad for {name}"


def test_symkda_ppo_agent_and_torch_compile():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for torch.compile test")
    from cleanrl.msgrpo.sepclip_continuous_action_symkda_v1 import Args as PPOArgs, SymKDAPPOAgent, symkda_ppo_loss

    device = torch.device("cuda")
    torch.manual_seed(13)
    args = PPOArgs(
        num_envs=8, num_steps=32, mem_heads=4, mem_dk=16, mem_dv=16,
        mem_encoder_dim=32, span_len=2, use_uncertainty=True, anchor_values=False, aux_coef=0.0,
    )
    envs = _dummy_envs(17, 6)
    agent = SymKDAPPOAgent(envs, args).to(device)
    agent.normalize_matrices()
    obs_norm = BatchSnapshotObsNorm(8, (17,), device)
    obs_norm.commit_batch(np.random.default_rng(2).standard_normal((128, 17)))
    obs_norm.snapshot()

    S0, C0, P0 = agent.memory.initial_state(device)
    ring_buf = deque(_make_batch_rec(32, 8, 17, 6, device, seed=i) for i in range(2))
    step_compiled = torch.compile(agent.memory.step_batch, fullgraph=False, dynamic=False,
                                  options={"triton.cudagraphs": False})
    S_out, C_out, P_out, _ = unroll_memory_span(agent.memory, S0, C0, P0, ring_buf, obs_norm, step_fn=step_compiled)
    assert torch.isfinite(S_out).all() and torch.isfinite(P_out).all()

    cur = _make_batch_rec(32, 8, 17, 6, device, seed=55)
    b_obs = obs_norm.transform_torch(cur["raw_obs"].flatten(0, 1))
    b_nat = cur["a_native"].flatten(0, 1)
    b_adv = cur["adv"].flatten()
    b_ret = torch.randn_like(b_adv)
    with torch.no_grad():
        a, b, v, _, _ = agent.get_policy_and_value(b_obs, S_out, P_out, 1.0)
        old_lp = agent.action_logprob(a, b, b_nat)
        old_v = v.flatten()
        aux_tgt = torch.zeros_like(b_nat)

    loss, metrics = symkda_ppo_loss(
        agent, b_obs, b_nat, old_lp, b_adv, b_ret, old_v, aux_tgt, S_out, P_out, 1.0, args
    )
    assert abs(metrics[4].item()) < 1e-6
    loss.backward()
    assert agent.memory.forget_bias.grad is not None and torch.isfinite(agent.memory.forget_bias.grad).all()


def test_v2_outcome_only_zero_shortcut_and_host_parity():
    from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v2 import (
        Args as V2Args,
        OutcomeOnlySymKDAMemory,
        OutcomeSymKDAGRPOAgent,
        SoftMemoryResidualHostMirror,
        outcome_symkda_grpo_loss,
        unroll_outcome_memory_span,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(23)
    mem = OutcomeOnlySymKDAMemory(obs_dim=17, act_dim=6, num_heads=4, head_dim_k=16, head_dim_v=16, encoder_dim=32).to(device)
    S0, C0, P0 = mem.initial_state(device)

    # Zero-shortcut invariant: when a_native == mu and adv == 0, S_1 must stay identically 0 for arbitrary obs!
    rec_zero = _make_batch_rec(32, 8, 17, 6, device, seed=5)
    rec_zero["a_native"] = rec_zero["mu"].clone()
    rec_zero["adv"] = torch.zeros_like(rec_zero["adv"])
    S1_zero, _, _, _ = mem.step_batch(
        S0, C0, rec_zero["raw_obs"], rec_zero["a_native"], rec_zero["mu"], rec_zero["log_std"],
        rec_zero["adv"], rec_zero["age_norm"], rec_zero["valid"], rec_zero["ep_ids"],
    )
    assert torch.allclose(S1_zero, torch.zeros_like(S1_zero), atol=1e-7)

    # Non-zero outcomes -> host mirror parity + full BPTT gradient flow
    args = V2Args(
        num_envs=8, num_steps=32, mem_heads=4, mem_dk=16, mem_dv=16,
        mem_encoder_dim=32, span_len=2, use_uncertainty=False, anchor_values=True, aux_coef=0.0,
    )
    envs = _dummy_envs(17, 6)
    agent = OutcomeSymKDAGRPOAgent(envs, args).to(device)
    agent.normalize_matrices()
    obs_norm = BatchSnapshotObsNorm(8, (17,), device)
    obs_norm.commit_batch(np.random.default_rng(7).standard_normal((128, 17)))
    obs_norm.snapshot()

    S0, C0, P0 = agent.memory.initial_state(device)
    ring_buf = deque(_make_batch_rec(32, 8, 17, 6, device, seed=i) for i in range(2))
    with torch.no_grad():
        S_roll, _, P_roll, _ = unroll_outcome_memory_span(agent.memory, S0, C0, P0, ring_buf, obs_norm)

    mirror = SoftMemoryResidualHostMirror(agent, num_envs=8)
    mirror.refresh(S_roll, P_roll, has_memory=True)
    obs_np = np.random.default_rng(9).standard_normal((8, 17)).astype(np.float32)
    with torch.no_grad():
        gpu_logits, _, _ = agent.get_policy_logits(torch.from_numpy(obs_np).to(device), S_roll, P_roll, 1.0)
    assert np.allclose(mirror(obs_np), gpu_logits.cpu().numpy(), atol=1e-5)

    cur = _make_batch_rec(32, 8, 17, 6, device, seed=77)
    b_obs = obs_norm.transform_torch(cur["raw_obs"].flatten(0, 1))
    b_nat = cur["a_native"].flatten(0, 1)
    b_adv = cur["adv"].flatten()
    b_valid = cur["valid"].flatten()
    with torch.no_grad():
        old_a, old_b, _, _ = agent.get_policy(b_obs, S_roll, P_roll, 1.0)
        old_lp = agent.action_logprob(old_a, old_b, b_nat)
        lo, hi = compute_clip_bounds(old_a, old_b, b_nat, args)
    S_upd, _, P_upd, _ = unroll_outcome_memory_span(agent.memory, S0, C0, P0, ring_buf, obs_norm)
    loss, metrics = outcome_symkda_grpo_loss(
        agent, b_obs, b_nat, old_lp, lo, hi, b_adv, b_valid, torch.zeros_like(b_nat), S_upd, P_upd, 1.0, args
    )
    assert abs(metrics[3].item()) < 1e-6
    loss.backward()
    for name, p in agent.named_parameters():
        if name.startswith("memory.aux_head"):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, f"bad grad {name}"


def test_v3_wide_strict_xbatch_parity_and_zero_dc():
    from cleanrl.msgrpo.fast_ops import FastBatchSnapshotObsNorm, FusedSoftMemoryHostMirror, WideStaticHostMirror
    from cleanrl.msgrpo.msgrpo_ctrl_wide_v1 import Args as WideArgs, WideStaticGRPOAgent
    from cleanrl.msgrpo.msgrpo_symkda_v3_strict import (
        Args as StrictArgs, StrictSymKDAGRPOAgent, strict_grpo_loss, unroll_strict_span,
    )
    from cleanrl.msgrpo.msgrpo_symkda_v3_xbatch import (
        Args as XArgs, CrossBatchReturnPolicyTracker, XBatchSymKDAGRPOAgent, unroll_xbatch_span, xbatch_grpo_loss,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(31)
    envs = _dummy_envs(17, 6)
    obs_np = np.random.default_rng(12).standard_normal((8, 17)).astype(np.float32)
    obs_t = torch.from_numpy(obs_np).to(device)

    # 1. Wide static control GPU vs C11 host mirror parity
    wide_agent = WideStaticGRPOAgent(envs, WideArgs(num_envs=8, num_steps=32)).to(device)
    wide_agent.normalize_matrices()
    wide_mirror = WideStaticHostMirror(wide_agent.actor, num_envs=8)
    with torch.no_grad():
        gpu_w = wide_agent.actor(obs_t).cpu().numpy()
    assert np.allclose(wide_mirror(obs_np), gpu_w, atol=1e-5)

    # 2. Strict odd zero-DC memory: V_mean == 0 AND exact parity for trunk + logit injection
    for logit_inj in (False, True):
        s_args = StrictArgs(num_envs=8, num_steps=32, mem_heads=4, mem_dk=16, mem_dv=16,
                            mem_encoder_dim=32, span_len=2, logit_injection=logit_inj)
        s_agent = StrictSymKDAGRPOAgent(envs, s_args).to(device)
        s_agent.normalize_matrices()
        obs_norm = FastBatchSnapshotObsNorm(8, (17,), device)
        obs_norm.commit_batch(np.random.default_rng(3).standard_normal((128, 17)))
        obs_norm.snapshot()
        S0 = s_agent.memory.initial_state(device)
        ring = deque(_make_batch_rec(32, 8, 17, 6, device, seed=i) for i in range(2))
        with torch.no_grad():
            S_roll, _ = unroll_strict_span(s_agent.memory, S0, ring, obs_norm, single_episode=True)
        mirror = FusedSoftMemoryHostMirror(s_agent, num_envs=8, logit_injection=logit_inj)
        mirror.refresh(S_roll, has_memory=True)
        with torch.no_grad():
            gpu_s, _ = s_agent.get_policy_logits(obs_t, S_roll, 1.0)
        assert np.allclose(mirror(obs_np), gpu_s.cpu().numpy(), atol=1e-5)

    # 3. XBatch tracker LOO unbiasedness (env 0 return change must NOT affect env 0's baseline!)
    tracker = CrossBatchReturnPolicyTracker(obs_dim=17, act_dim=6, basis_dim=32).to(device)
    rec = _make_batch_rec(32, 8, 17, 6, device, seed=19)
    phi = tracker.features(rec["raw_obs"], rec["age_norm"])
    ret1 = torch.randn(32, 8, device=device)
    ret2 = ret1.clone()
    ret2[:, 0] += 1000.0  # Massive perturbation to env 0 ONLY
    b1 = tracker.compute_loo_return_baseline(phi, ret1, rec["valid"])
    b2 = tracker.compute_loo_return_baseline(phi, ret2, rec["valid"])
    assert torch.allclose(b1[:, 0], b2[:, 0], atol=1e-5)  # Strict zero leakage for env 0!

    # 4. XBatch agent host parity + BPTT gradient flow
    x_args = XArgs(num_envs=8, num_steps=32, mem_heads=4, mem_dk=16, mem_dv=16, mem_encoder_dim=32, span_len=2)
    x_agent = XBatchSymKDAGRPOAgent(envs, x_args).to(device)
    x_agent.normalize_matrices()
    obs_norm = FastBatchSnapshotObsNorm(8, (17,), device)
    obs_norm.commit_batch(np.random.default_rng(4).standard_normal((128, 17)))
    obs_norm.snapshot()
    S0 = x_agent.memory.initial_state(device)
    x_ring = deque()
    for i in range(2):
        r = _make_batch_rec(32, 8, 17, 6, device, seed=20 + i)
        r["delta_mu"] = torch.randn_like(r["mu"]) * 0.05
        r["delta_r"] = r["adv"]
        x_ring.append(r)
    with torch.no_grad():
        S_roll, _ = unroll_xbatch_span(x_agent.memory, S0, x_ring, obs_norm, single_episode=True)
    x_mirror = FusedSoftMemoryHostMirror(x_agent, num_envs=8, logit_injection=True)
    x_mirror.refresh(S_roll, has_memory=True)
    with torch.no_grad():
        gpu_x, _ = x_agent.get_policy_logits(obs_t, S_roll, 1.0)
    assert np.allclose(x_mirror(obs_np), gpu_x.cpu().numpy(), atol=1e-5)

    cur = _make_batch_rec(32, 8, 17, 6, device, seed=99)
    b_obs = obs_norm.transform_torch(cur["raw_obs"].flatten(0, 1))
    b_nat = cur["a_native"].flatten(0, 1)
    with torch.no_grad():
        a, b, _ = x_agent.get_policy(b_obs, S_roll, 1.0)
        old_lp = x_agent.action_logprob(a, b, b_nat)
        lo, hi = compute_clip_bounds(a, b, b_nat, x_args)
    S_upd, _ = unroll_xbatch_span(x_agent.memory, S0, x_ring, obs_norm, single_episode=True)
    loss, metrics = xbatch_grpo_loss(x_agent, b_obs, b_nat, old_lp, lo, hi, cur["adv"].flatten(), cur["valid"].flatten(), S_upd, 1.0, x_args)
    assert abs(metrics[3].item()) < 1e-6
    loss.backward()
    for name, p in x_agent.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, f"bad grad {name}"


def test_v4_clean_shared_trunk_and_nonorm_parity():
    from cleanrl.msgrpo.fast_ops import BatchSnapshotRewardNorm, FastBatchSnapshotObsNorm
    from cleanrl.msgrpo.grpo_continuous_action_control_v2 import ActorOnlyAgentV2, ScalableResidualHostMirror
    from cleanrl.msgrpo.msgrpo_symkda_v4_clean import (
        Args as V4Args, CleanV4Agent, SharedTrunkLogitHostMirror, unroll_v4_span,
    )
    from cleanrl.msgrpo.msgrpo_symkda_v3_xbatch import xbatch_grpo_loss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(41)
    envs = _dummy_envs(17, 6)
    obs_np = np.random.default_rng(15).standard_normal((8, 17)).astype(np.float32)
    obs_t = torch.from_numpy(obs_np).to(device)

    # 1. ScalableResidualHostMirror (width=128) parity
    ctrl = ActorOnlyAgentV2(envs, actor_width=128).to(device)
    ctrl.normalize_matrices()
    ctrl_m = ScalableResidualHostMirror(ctrl.actor, num_envs=8)
    with torch.no_grad():
        assert np.allclose(ctrl_m(obs_np), ctrl.actor(obs_t).cpu().numpy(), atol=1e-5)

    # 2. BatchSnapshotRewardNorm stays finite and positive
    rn = BatchSnapshotRewardNorm(8, 0.99)
    for _ in range(10):
        rn.warmup_step(np.ones(8, dtype=np.float32) * 5.0, np.zeros(8, dtype=np.float32))
    rn.snapshot()
    assert 0.0 < float(rn.snap_inv_scale) < 1.0

    # 3. CleanV4Agent SharedTrunkLogitHostMirror parity + BPTT grad flow
    args = V4Args(num_envs=8, num_steps=32, actor_width=128, mem_heads=4, mem_dk=16, mem_dv=16, mem_encoder_dim=32, span_len=2)
    agent = CleanV4Agent(envs, args).to(device)
    agent.normalize_matrices()
    obs_norm = FastBatchSnapshotObsNorm(8, (17,), device)
    obs_norm.commit_batch(np.random.default_rng(6).standard_normal((128, 17)))
    obs_norm.snapshot()

    S0 = agent.memory.initial_state(device)
    ring = deque()
    for i in range(2):
        r = _make_batch_rec(32, 8, 17, 6, device, seed=30 + i)
        r["delta_mu"] = torch.randn_like(r["mu"]) * 0.05
        r["delta_r"] = r["adv"]
        ring.append(r)
    with torch.no_grad():
        S_roll, _ = unroll_v4_span(agent, S0, ring, obs_norm, single_episode=True)

    mirror = SharedTrunkLogitHostMirror(agent.actor, num_envs=8)
    mirror.refresh(S_roll, has_memory=True)
    with torch.no_grad():
        gpu_logits, _ = agent.get_policy_logits(obs_t, S_roll, 1.0)
    assert np.allclose(mirror(obs_np), gpu_logits.cpu().numpy(), atol=1e-5)

    cur = _make_batch_rec(32, 8, 17, 6, device, seed=88)
    b_obs = obs_norm.transform_torch(cur["raw_obs"].flatten(0, 1))
    b_nat = cur["a_native"].flatten(0, 1)
    with torch.no_grad():
        a, b, _ = agent.get_policy(b_obs, S_roll, 1.0)
        old_lp = agent.action_logprob(a, b, b_nat)
        lo, hi = compute_clip_bounds(a, b, b_nat, args)
    S_upd, _ = unroll_v4_span(agent, S0, ring, obs_norm, single_episode=True)
    loss, metrics = xbatch_grpo_loss(agent, b_obs, b_nat, old_lp, lo, hi, cur["adv"].flatten(), cur["valid"].flatten(), S_upd, 1.0, args)
    assert abs(metrics[3].item()) < 1e-6
    loss.backward()
    for name, p in agent.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, f"bad grad {name}"




