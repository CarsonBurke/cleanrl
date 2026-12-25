"""Lean, fast GPU unit test suite for cleanrl/epinet_belief/epinet_belief_v2.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import tyro

from cleanrl.epinet_belief.epinet_belief_v2 import (
    Args,
    BilinearEpinet,
    BilinearPrior,
    EpinetBeliefAgent,
    SALEEncoder,
    SiTUGLUActorLayout,
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    TwinQCritic,
    evaluate,
    lift_obs_np,
    save_checkpoint,
    train,
)
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import make_raw_continuous_env

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

REQUIRED_EPINET_DIAG_KEYS = {
    "epinet/g_id",
    "epinet/g_dc",
    "epinet/g_ood",
    "epinet/ood_id_ratio",
    "epinet/g_opp",
    "epinet/opp_id_ratio",
    "epinet/g_xood",
    "epinet/xood_id_ratio",
    "epinet/alpha",
}


@pytest.fixture(scope="module", autouse=True)
def _init_runtime():
    configure_runtime()


def _device() -> torch.device:
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# 1. BilinearPrior: zero-mean, unit-norm, frozen, multiplicative non-leakage
# ---------------------------------------------------------------------------


def test_bilinear_prior_calibration_frozen_and_non_leakage():
    dev = _device()
    torch.manual_seed(17)
    obs_dim, act_dim, feat_dim, d_z = 17, 6, 64, 16

    prior = BilinearPrior(obs_dim, act_dim, d_z=d_z, hidden=256, input_gain=2.0).to(dev)
    assert all(not p.requires_grad for p in prior.parameters())
    assert not prior.mean_shift.requires_grad

    # Fresh large probe batch -> exact zero-mean (||mean|| < 0.05) and unit-norm (0.95..1.05)
    with torch.no_grad():
        s_probe = torch.randn(16_384, obs_dim, device=dev)
        a_probe = torch.rand(16_384, act_dim, device=dev) * 2.0 - 1.0
        p_out = prior(s_probe, a_probe)
        mean_norm = p_out.mean(dim=0).norm().item()
        avg_norm = p_out.norm(dim=-1).mean().item()
    assert mean_norm < 0.05, f"expected ||E[p_prior]|| < 0.05, got {mean_norm:.4f}"
    assert 0.95 <= avg_norm <= 1.05, f"expected E[||p_prior||] in [0.95, 1.05], got {avg_norm:.4f}"

    # Verify action gradients still flow through frozen BilinearPrior for actor backprop
    a_req = (torch.rand(32, act_dim, device=dev) * 2.0 - 1.0).requires_grad_(True)
    prior(torch.randn(32, obs_dim, device=dev), a_req).square().sum().backward()
    assert a_req.grad is not None and torch.isfinite(a_req.grad).all() and a_req.grad.norm().item() > 0.0
    assert all(p.grad is None for p in prior.parameters())

    # Strict gradient isolation for both use_phi=False and use_phi=True
    enc = SALEEncoder(obs_dim, act_dim, zs_dim=32, hdim=feat_dim).to(dev)
    critic = TwinQCritic(obs_dim, act_dim, zs_dim=32, hdim=feat_dim).to(dev)
    for use_phi in (False, True):
        epi_iso = BilinearEpinet(obs_dim, act_dim, feat_dim, d_z=d_z, hidden=128, use_phi=use_phi).to(dev)
        assert epi_iso.f_learn.out.weight.abs().max().item() == 0.0
        assert epi_iso.f_learn.out.bias.abs().max().item() == 0.0
        s = torch.randn(32, obs_dim, device=dev)
        a = torch.rand(32, act_dim, device=dev) * 2.0 - 1.0
        zs = enc.zs(s)
        zsa = enc.zsa(zs, a)
        q, phi = critic.forward_with_feat(s, a, zsa, zs)
        critic.zero_grad(set_to_none=True)
        enc.zero_grad(set_to_none=True)
        g = epi_iso(s, a, phi if use_phi else None)
        F.mse_loss(g, torch.zeros_like(g)).backward()
        assert all(p.grad is None for p in critic.parameters())
        assert all(p.grad is None for p in enc.parameters())
        assert all(p.grad is None for p in epi_iso.prior.parameters())
        assert epi_iso.f_learn.out.weight.grad is not None and epi_iso.f_learn.out.weight.grad.norm().item() > 0.0

    # Multiplicative non-leakage on non-terminating gait + random warmup data (gamma_epi=0.85, sigma_boot=0.0)
    torch.manual_seed(1)
    n_gait_tr, n_gait_ev, n_warm = 6000, 1000, 2000
    w_s_gait, _ = torch.linalg.qr(torch.randn(obs_dim, 4, device=dev), mode="reduced")
    w_s_gait = w_s_gait.T * math.sqrt(obs_dim / 4.0)  # (4, obs_dim)
    w_a_gait = torch.randn(4, act_dim, device=dev) * 1.4

    def _gait_features(theta: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.cos(theta), torch.sin(theta), torch.cos(2.0 * theta), torch.sin(2.0 * theta)], dim=-1)

    def _make_gait(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        th = torch.rand(n, device=dev) * (2.0 * math.pi)
        th_next = th + 0.18
        f_cur = _gait_features(th)
        f_nxt = _gait_features(th_next)
        x_g = f_cur @ w_s_gait + 0.08 * torch.randn(n, obs_dim, device=dev)
        a_g = torch.tanh(f_cur @ w_a_gait)
        x_gn = f_nxt @ w_s_gait + 0.08 * torch.randn(n, obs_dim, device=dev)
        a_gn = torch.tanh(f_nxt @ w_a_gait)
        return x_g, a_g, x_gn, a_gn

    xg_tr, ag_tr, xgn_tr, agn_tr = _make_gait(n_gait_tr)
    ag_tr_noisy = (ag_tr + 0.05 * torch.randn_like(ag_tr)).clamp(-1.0, 1.0)
    xg_ev, ag_ev, _, _ = _make_gait(n_gait_ev)

    # Distinct warmup state distribution with uniform random actions (must NOT cancel p(x_gait, -a_pi)!)
    warm_center = torch.randn(1, obs_dim, device=dev) * 1.2
    xw = warm_center + 0.6 * torch.randn(n_warm, obs_dim, device=dev)
    aw = torch.rand(n_warm, act_dim, device=dev) * 2.0 - 1.0
    xwn = warm_center + 0.6 * torch.randn(n_warm, obs_dim, device=dev)
    awn = torch.tanh(xwn[:, :4] @ w_a_gait)

    x_tr = torch.cat([xg_tr, xw], dim=0)
    a_tr = torch.cat([ag_tr_noisy, aw], dim=0)
    xn_tr = torch.cat([xgn_tr, xwn], dim=0)
    an_tr = torch.cat([agn_tr, awn], dim=0)
    n_tr = x_tr.shape[0]

    epi = BilinearEpinet(obs_dim, act_dim, d_z=d_z, hidden=256, prior_hidden=256, prior_gain=2.0, use_phi=False).to(dev)
    epi_t = BilinearEpinet(obs_dim, act_dim, d_z=d_z, hidden=256, use_phi=False, shared_prior=epi.prior).to(dev)
    epi_t.f_learn.load_state_dict(epi.f_learn.state_dict())
    epi_t.requires_grad_(False)
    opt = torch.optim.AdamW(epi.f_learn.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)

    gamma_epi, cap = 0.85, 1.5
    for step in range(1, 2001):
        idx = torch.randint(0, n_tr, (256,), device=dev)
        with torch.no_grad():
            g_next = epi_t(xn_tr[idx], an_tr[idx])
            g_next = g_next * (cap / g_next.norm(dim=-1, keepdim=True).clamp_min(cap))
            y_g = gamma_epi * g_next
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(epi(x_tr[idx], a_tr[idx]), y_g)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            epi_t.f_learn.load_state_dict(epi.f_learn.state_dict())

    with torch.no_grad():
        g_id_vec = epi(xg_ev, ag_ev)
        g_id = g_id_vec.norm(dim=-1).mean().item()
        g_dc = g_id_vec.mean(dim=0).norm().item()
        g_unif = epi(xg_ev, torch.rand_like(ag_ev) * 2.0 - 1.0).norm(dim=-1).mean().item()
        g_opp = epi(xg_ev, -ag_ev).norm(dim=-1).mean().item()
        g_xood = epi(xg_ev + 2.0 * torch.randn_like(xg_ev), ag_ev).norm(dim=-1).mean().item()

    unif_ratio = g_unif / max(g_id, 1e-8)
    opp_ratio = g_opp / max(g_id, 1e-8)
    xood_ratio = g_xood / max(g_id, 1e-8)
    print(
        f"[Test1 BilinearPrior] cal_mean={mean_norm:.4f} cal_norm={avg_norm:.4f} | "
        f"g_id={g_id:.3f} g_dc={g_dc:.3f} | unif={g_unif:.3f} ({unif_ratio:.2f}x) | "
        f"opp={g_opp:.3f} ({opp_ratio:.2f}x) | xood={g_xood:.3f} ({xood_ratio:.2f}x)"
    )
    assert g_dc < 0.15, f"expected g_dc < 0.15, got {g_dc:.4f}"
    assert unif_ratio > 2.5, f"expected ood_id_ratio > 2.5x, got {unif_ratio:.2f}x"
    assert opp_ratio > 2.5, f"expected opp_id_ratio > 2.5x, got {opp_ratio:.2f}x"
    assert xood_ratio > 3.5, f"expected xood_id_ratio > 3.5x, got {xood_ratio:.2f}x"


# ---------------------------------------------------------------------------
# 2. 1/sqrt(d_z) scaling invariance, epinet_use_phi toggle, e2_exploiter_envs
# ---------------------------------------------------------------------------


def test_dimension_invariance_use_phi_and_e2_env_assignment():
    dev = _device()

    # Verify v2 defaults & tyro CLI resolution of mode-dependent beta_lcb
    a_e1 = Args(mode="e1")
    a_e2 = Args(mode="e2")
    a_e2_cli = tyro.cli(Args, args=["--mode", "e2"])
    a_e2_override = tyro.cli(Args, args=["--mode", "e2", "--beta-lcb", "0.22"])
    assert a_e1.alpha_coef == 0.03 and a_e1.lambda_u_rel == 0.005 and a_e1.beta_lcb == 0.10
    assert a_e2.beta_lcb == 0.15 and a_e2_cli.beta_lcb == 0.15 and a_e2_override.beta_lcb == 0.22
    assert a_e1.gamma_epi == 0.85 and a_e1.sigma_boot == 0.0 and a_e1.epinet_use_phi is False
    assert a_e1.epinet_hidden_dim == 256 and a_e1.epinet_prior_hidden_dim == 256
    assert a_e1.epinet_prior_gain == 2.0 and a_e1.epinet_lr == 1e-3
    assert a_e2.e2_radius_min == 0.25 and a_e2.e2_radius_max == 2.00 and a_e2.e2_exploiter_envs == 4

    # --- A. 1/sqrt(d_z) dimension invariance across d_z=8 vs d_z=16 ---
    e2_max_bonuses: dict[int, torch.Tensor] = {}
    e1_max_ratios: dict[int, float] = {}
    for d_z in (8, 16):
        torch.manual_seed(10 + d_z)
        args_e2 = Args(mode="e2", d_z=d_z, buffer_size=512, batch_size=32, use_cuda_graphs=False, compile=False)
        ag_e2 = EpinetBeliefAgent(17, 6, args_e2, dev)
        assert not hasattr(ag_e2.replay, "xi")

        # Check Z_exp orthogonality and exact log-spaced effective radii [0.25 .. 2.00]
        z_exp = ag_e2.Z_exp
        norms = z_exp.norm(dim=-1)
        u_dirs = z_exp / norms.unsqueeze(-1)
        torch.testing.assert_close(u_dirs @ u_dirs.T, torch.eye(7, device=dev), atol=1e-5, rtol=1e-5)

        expected_radii = torch.exp(torch.linspace(math.log(0.25), math.log(2.00), 7, device=dev))
        # For unit-norm g aligned with u_dirs[k], E(x, a, Z_exp[k]) = (alpha / sqrt(d_z)) * (u_dirs[k] . Z_exp[k])
        alpha_val = torch.tensor(3.0, device=dev)
        e_max = (alpha_val * ag_e2._inv_sqrt_dz) * (u_dirs * z_exp).sum(dim=-1)
        torch.testing.assert_close(e_max, alpha_val * expected_radii, atol=1e-5, rtol=1e-5)
        e2_max_bonuses[d_z] = e_max

        # E1 exact _actor_loss_fn formula verification + aligned max-bonus dimension invariance
        args_e1 = Args(mode="e1", d_z=d_z, buffer_size=512, batch_size=32, use_cuda_graphs=False, compile=False)
        ag_e1 = EpinetBeliefAgent(17, 6, args_e1, dev)
        with torch.no_grad():
            z_mc = torch.randn(8192, d_z, device=dev)
            g_aligned = z_mc / z_mc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            e1_max = (alpha_val * ag_e1._inv_sqrt_dz) * (g_aligned * z_mc).sum(dim=-1)
            e1_max_ratios[d_z] = (e1_max.mean() / alpha_val).item()

            # Check _actor_loss_fn matches manual formula with (alpha / sqrt(d_z)) * (g . z)
            x_b = torch.randn(32, 17, device=dev)
            zs_b = ag_e1.fixed_encoder.zs(x_b)
            z_b = torch.randn(32, d_z, device=dev)
            loss_fn_val, _ = ag_e1._actor_loss_fn(x_b, zs_b, z_b, alpha_val)

            a_0, a_pair = ag_e1.layout.forward_antithetic_lowrank(x_b, ag_e1.mu, ag_e1.U, z_b, args_e1.output_bound)
            a_all = torch.cat([a_0, a_pair], dim=0)
            x_all = x_b.repeat(3, 1)
            zs_all = zs_b.repeat(3, 1)
            q_all, phi_all = ag_e1.critic.forward_with_feat(x_all, a_all, ag_e1.fixed_encoder.zsa(zs_all, a_all), zs_all)
            g_all = ag_e1.epinet(x_all, a_all, phi_all)
            q_bar = q_all.mean(dim=1)
            z_pair = torch.cat([z_b, -z_b], dim=0)
            j_0_ref = (q_bar[:32] - ag_e1.beta_lcb * alpha_val * g_all[:32].norm(dim=-1)).mean()
            j_z_ref = (q_bar[32:] + (alpha_val / math.sqrt(d_z)) * (g_all[32:] * z_pair).sum(dim=-1)).mean()
            prior_ref = 0.5 * (args_e1.lambda_u_rel * alpha_val) * ag_e1.U.square().sum()
            loss_ref = -(0.5 * j_0_ref + 0.5 * j_z_ref) + prior_ref
            torch.testing.assert_close(loss_fn_val, loss_ref, atol=1e-4, rtol=1e-4)

    torch.testing.assert_close(e2_max_bonuses[8], e2_max_bonuses[16], atol=1e-5, rtol=1e-5)
    assert 0.94 <= e1_max_ratios[8] <= 1.02 and 0.94 <= e1_max_ratios[16] <= 1.02
    assert abs(e1_max_ratios[8] - e1_max_ratios[16]) < 0.05

    # --- B. epinet_use_phi=False and True both run cleanly with CUDA graphs ---
    for use_phi in (False, True):
        args_p = Args(
            mode="e1",
            epinet_use_phi=use_phi,
            buffer_size=512,
            batch_size=32,
            graph_block_size=4,
            policy_freq=2,
            target_update_rate=8,
            use_cuda_graphs=True,
            compile=False,
        )
        ag_p = EpinetBeliefAgent(17, 6, args_p, dev)
        expected_in = (args_p.critic_hidden_dim + 17 + 6) if use_phi else (17 + 6)
        assert ag_p.epinet.f_learn.fc1.in_features == expected_in
        assert ag_p.epinet_target.f_learn.fc1.in_features == expected_in

        s = torch.randn(128, 17, device=dev)
        a = torch.rand(128, 6, device=dev) * 2.0 - 1.0
        sn = s + 0.1 * torch.randn_like(s)
        r = torch.randn(128, device=dev)
        t = torch.zeros(128, device=dev)
        ag_p.replay.add_batch(s, a, sn, r, t)
        ag_p.run_updates(8)
        torch.cuda.synchronize()
        assert ag_p.epinet.f_learn.out.weight.norm().item() > 0.0
        diag = ag_p.compute_diagnostics(num_states=64, num_z_probes=16)
        assert REQUIRED_EPINET_DIAG_KEYS.issubset(diag.keys())
        assert all(torch.isfinite(v).all().item() for v in diag.values())

    # --- C. e2_exploiter_envs=4 assignment on 16 envs + small-env clamping ---
    layout = SiTUGLUActorLayout(17, 6, hidden_dim=64)
    w_modes = torch.stack([layout.init_single(dev, readout_gain=0.1) for _ in range(8)], dim=0)
    host16 = SiTUGLUHostPolicy(
        layout, num_envs=16, mode="e2", output_bound="proj_box", w_modes_src=w_modes, num_modes=8, e2_exploiter_envs=4
    )
    host16.refresh()
    assert list(host16.env_modes[:4]) == [0, 0, 0, 0]
    assert all(m > 0 for m in host16.env_modes[4:])
    assert set(host16.env_modes[4:].tolist()) == {1, 2, 3, 4, 5, 6, 7}
    assert np.allclose(host16.w_env[:4], host16.w_modes_np[0][None, :])
    for i in range(16):
        assert np.allclose(host16.w_env[i], host16.w_modes_np[host16.env_modes[i]])

    # Small num_envs clamps n_exploit <= num_envs - 1 so at least 1 env explores
    host4 = SiTUGLUHostPolicy(
        layout, num_envs=4, mode="e2", output_bound="proj_box", w_modes_src=w_modes, num_modes=8, e2_exploiter_envs=4
    )
    assert list(host4.env_modes[:3]) == [0, 0, 0] and host4.env_modes[3] == 1


# ---------------------------------------------------------------------------
# 3. End-to-end CUDA-graphed short runs (bp_ctrl, e1, e2, e2+perdim_fourier)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,obs_lift,use_compile",
    [
        ("bp_ctrl", "none", False),
        ("e1", "none", True),
        ("e2", "none", True),
        ("e2", "perdim_fourier", False),
    ],
)
def test_cuda_graph_short_runs_and_checkpoint_roundtrip(
    tmp_path: Path, mode: str, obs_lift: str, use_compile: bool
):
    run_dir = tmp_path / f"run_{mode}_{obs_lift}"
    # 4 envs x 1000 warmup = 4000 steps; add 5 rollouts of 4x32=128 -> 4640 steps total
    args = Args(
        exp_name=f"test_v2_{mode}_{obs_lift}",
        seed=1,
        env_id="HalfCheetah-v4",
        total_timesteps=4000 + 5 * 128,
        num_envs=4,
        num_steps=32,
        env_threads=1,
        stagger_phases=True,
        run_dir=str(run_dir),
        mode=mode,
        obs_lift=obs_lift,
        output_bound="proj_box",
        buffer_size=4096,
        batch_size=64,
        learning_starts=64,
        critic_updates_per_rollout=32,
        policy_freq=2,
        target_update_rate=64,
        graph_block_size=8,
        use_cuda_graphs=True,
        compile=use_compile,
        e2_exploiter_envs=1,
        eval_freq=4640,
        eval_eps=2,
        log_interval_rollouts=1,
        diag_interval_rollouts=5,
        save_model=True,
        checkpoint_interval=0,
    )

    res = train(args)
    assert res["training_steps"] == 5 * 32
    assert res["replay_size"] == 5 * 128
    assert len(res["eval_returns"]) >= 1
    _, eval_ret, eval_len = res["eval_returns"][-1]
    assert math.isfinite(eval_ret) and eval_len == 1000.0

    # Verify all new epinet/* tags + existing belief/* tags are present and finite
    assert res["last_logged"] and res["last_diag"]
    assert REQUIRED_EPINET_DIAG_KEYS.issubset(res["last_diag"].keys())
    for k, v in res["last_diag"].items():
        if k != "critic/prefit_ev":
            assert math.isfinite(v), f"nonfinite diagnostic {k}: {v}"
    assert "belief/sat99_frac" in res["last_diag"]
    assert "belief/act_std" in res["last_diag"]
    if mode == "e1":
        assert "belief/u_norm" in res["last_diag"]
    if mode == "e2":
        assert "belief/mode_spread" in res["last_diag"]
        assert "belief/jump_frac" in res["last_diag"]

    # Frozen obs_norm evaluation check (no stat mutation + exact action determinism)
    agent: EpinetBeliefAgent = res["agent"]
    obs_norm: TrackingPooledObsNorm = res["obs_norm"]
    host_policy: SiTUGLUHostPolicy = res["host_policy"]
    assert obs_norm.clip is None
    counts_before = obs_norm.counts.copy()
    ev_envs = [make_raw_continuous_env("HalfCheetah-v4", i, False, "")() for i in range(2)]
    try:
        r2, l2 = evaluate(
            host_policy,
            obs_norm,
            ev_envs,
            obs_lift,
            np.zeros(6, dtype=np.float32),
            np.ones(6, dtype=np.float32),
            eval_seed=1001,
        )
    finally:
        for e in ev_envs:
            e.close()
    assert np.array_equal(obs_norm.counts, counts_before)
    assert abs(r2 - eval_ret) < 1e-4 and l2 == 1000.0

    # Checkpoint round-trip: exact actor action parity AND exact BilinearEpinet (incl. prior.mean_shift) parity
    dev = _device()
    ckpt_path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, res["global_step"], 5), "roundtrip")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["version"] == 2
    fresh_args = Args(**ckpt["args"])
    fresh_args.use_cuda_graphs = False
    fresh_args.compile = False
    fresh_agent = EpinetBeliefAgent(17, 6, fresh_args, dev)
    fresh_norm = TrackingPooledObsNorm(4, (17,), clip=None)
    fresh_agent.load_checkpoint_state(ckpt, fresh_norm)
    fresh_host = fresh_agent.make_host_policy(4)
    fresh_host.refresh()

    probe_raw = np.random.default_rng(123).standard_normal((16, 17)).astype(np.float32)
    obs_a = lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, obs_lift)
    obs_b = lift_obs_np(fresh_norm.freeze_normalize(probe_raw), probe_raw, obs_lift)
    act_a = host_policy.forward_single(obs_a)
    act_b = fresh_host.forward_single(obs_b)
    assert np.max(np.abs(act_a - act_b)) < 1e-6

    with torch.no_grad():
        x_t = torch.from_numpy(obs_a).to(dev)
        a_t = torch.from_numpy(act_a).to(dev)
        g_a = agent.epinet(x_t, a_t)
        g_b = fresh_agent.epinet(x_t, a_t)
        assert (g_a - g_b).abs().max().item() < 1e-6
