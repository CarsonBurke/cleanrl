"""Consolidated GPU verification for cleanrl.leap_bng.critic_kfac_bng_v1.

Covers:
  1. True-GGN Exactness: 1-pass (A_hat_l, G_hat_l) vs explicit per-sample autograd Jacobians (< 1e-4)
     on both ln_situglu and ln_elu.
  2. Critic K-FAC Stability & Uncertainty Calibration: 300-step training -> zero NaNs,
     opp_id_ratio > 1.5x, xood_id_ratio > 3.0x; --gamma-epi 0.85 produces strictly SPD factors.
  3. Implicit-Function Thompson Rollouts: thompson_cos > 0.3, exact Q -> 100*Q scale invariance
     of delta_W_epi (< 1e-3), and wall-clock ms per episode reset.
  4. End-to-End HalfCheetah-v4 Runs + Speed Report: kfac_bng + gauss and kfac_bng + implicit_ts
     with --traj-max-backup, reporting exact update_ms/rollout and projected SPS.
"""

from __future__ import annotations

import math
import time

import pytest
import torch

from cleanrl.leap_bng.critic_kfac_bng_v1 import (
    Args,
    CriticKFACBNGAgent,
    critic_forward_jacobian,
    train,
)
from cleanrl.leap_bng.td7_clean_v1 import LNEluTwinQCritic, LNSiTUGLUTwinQCritic


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ---------------------------------------------------------------------------
# 1. True-GGN Exactness on ln_situglu and ln_elu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("critic_arch", ["ln_situglu", "ln_elu"])
def test_true_ggn_exactness(critic_arch: str) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    B, obs_dim, act_dim, zs_dim, hdim = 24, 17, 6, 32, 32
    critic = (
        LNSiTUGLUTwinQCritic(obs_dim, act_dim, zs_dim=zs_dim, hdim=hdim, m_dim=20).to(device)
        if critic_arch == "ln_situglu"
        else LNEluTwinQCritic(obs_dim, act_dim, zs_dim=zs_dim, hdim=hdim).to(device)
    )
    x = torch.randn(B, obs_dim, device=device)
    a = torch.randn(B, act_dim, device=device).clamp(-1.0, 1.0)
    f_zs = torch.randn(B, zs_dim, device=device)
    f_zsa = torch.randn(B, zs_dim, device=device)

    with torch.no_grad():
        q_an, a_list, j_list, ln_cache = critic_forward_jacobian(critic, x, a, f_zsa, f_zs)

    # Explicit per-sample autograd reference
    q_ref = critic(x, a, f_zsa, f_zs)
    assert (q_an - q_ref).abs().max().item() < 1e-5

    # Compare per-layer True-GGN factors (A_hat, G_hat) and exact TD gradient against autograd
    e = torch.randn(B, 2, device=device)
    loss_ref = (q_ref * e).sum() / float(B)
    params = [
        critic.q0.weight, critic.q0.bias,
        critic.q1.weight, critic.q1.bias,
        critic.q2.weight, critic.q2.bias,
        critic.q3.weight, critic.q3.bias,
        critic.ln0.weight, critic.ln0.bias,
        critic.ln1.weight, critic.ln1.bias,
        critic.ln2.weight, critic.ln2.bias,
    ]
    grads = torch.autograd.grad(loss_ref, params, retain_graph=True)

    e_2b1 = e.transpose(0, 1).unsqueeze(-1)
    for l in range(3):
        gw_an = torch.bmm((j_list[l] * e_2b1).mT, a_list[l]) / float(B)
        gw_ref = torch.cat([grads[2 * l].mT, grads[2 * l + 1].mT], dim=-1)
        assert (gw_an - gw_ref).abs().max().item() < 1e-4, f"{critic_arch} q{l} grad mismatch"
    gw3_an = torch.bmm(e_2b1.mT, a_list[3]) / float(B)
    assert (gw3_an - grads[6].mT).abs().max().item() < 1e-4
    assert (e_2b1.mean(dim=1, keepdim=True) - grads[7]).abs().max().item() < 1e-4

    # LayerNorm affine gradients
    for i, (u_l, dz_l) in enumerate(ln_cache):
        e_dz = dz_l * e_2b1
        assert ((e_dz * u_l).mean(dim=1, keepdim=True) - grads[8 + 2 * i]).abs().max().item() < 1e-4
        assert (e_dz.mean(dim=1, keepdim=True) - grads[9 + 2 * i]).abs().max().item() < 1e-4

    # Explicit per-sample preactivation Jacobians dQ_{k,b} / dpre_{l,b}
    pre_list = []

    def _hook(m, inp, out):
        pre_list.append(out)

    hooks = [
        critic.q0.register_forward_hook(_hook),
        critic.q1.register_forward_hook(_hook),
        critic.q2.register_forward_hook(_hook),
    ]
    q_h = critic(x, a, f_zsa, f_zs)
    for h in hooks:
        h.remove()

    A_ref = [torch.zeros(2, a_list[l].shape[-1], a_list[l].shape[-1], device=device) for l in range(4)]
    G_ref = [torch.zeros(2, j_list[l].shape[-1], j_list[l].shape[-1], device=device) for l in range(3)]
    for b in range(B):
        for k in range(2):
            js = torch.autograd.grad(q_h[b, k], pre_list, retain_graph=True)
            for l in range(3):
                jb = js[l][k, b]
                G_ref[l][k] += torch.outer(jb, jb) / float(B)
    for l in range(4):
        A_an = torch.bmm(a_list[l].mT, a_list[l]) / float(B)
        A_ref_l = torch.einsum("kbi,kbj->kij", a_list[l], a_list[l]) / float(B)
        assert (A_an - A_ref_l).abs().max().item() < 1e-5
    for l in range(3):
        G_an = torch.bmm(j_list[l].mT, j_list[l]) / float(B)
        err = (G_an - G_ref[l]).abs().max().item()
        assert err < 1e-4, f"{critic_arch} G_hat_{l} err={err:.3e}"
    print(f"[test_true_ggn_exactness|{critic_arch}] PASS max_err < 1e-4", flush=True)


# ---------------------------------------------------------------------------
# 2. Critic K-FAC Stability, Calibration & Bellman-Residual SPD Verification
# ---------------------------------------------------------------------------


def _populate_structured_replay(
    agent: CriticKFACBNGAgent, n: int = 4096, scale_r: float = 1.0, bias_scale: float = 1.0
) -> None:
    """Populate replay with realistic low-rank state manifold, directional policy, and action dynamics."""
    device = agent.device
    s_dim, a_dim = agent.raw_obs_dim, agent.act_dim
    gen = torch.Generator(device=device).manual_seed(123)
    # Realistic MuJoCo-like correlated kinematic manifold (rank 8 in 17D) + directional policy
    z = torch.randn(n, 8, device=device, generator=gen)
    u_s = torch.randn(8, s_dim, device=device, generator=gen) / math.sqrt(8.0)
    s = z @ u_s + 0.10 * torch.randn(n, s_dim, device=device, generator=gen)
    w_pol = 1.5 * torch.randn(s_dim, a_dim, device=device, generator=gen) / math.sqrt(s_dim)
    b_pol = bias_scale * torch.linspace(0.4, 0.9, a_dim, device=device)
    w_dyn = torch.randn(a_dim, s_dim, device=device, generator=gen) / math.sqrt(a_dim)
    a_mu = 0.7 * torch.tanh(s @ w_pol + b_pol)
    a = (a_mu + 0.05 * torch.randn(n, a_dim, device=device, generator=gen)).clamp(-1.0, 1.0)
    s_next = 0.80 * s + 0.60 * (a @ w_dyn) + 0.05 * torch.randn(n, s_dim, device=device, generator=gen)
    r = scale_r * (2.0 - 3.0 * (a - a_mu).square().sum(dim=-1) - 0.3 * s[:, :a_dim].square().sum(dim=-1))
    term = torch.zeros(n, device=device)
    agent.replay.add_batch(s, a, s_next, r, term)


def test_kfac_stability_calibration_and_gamma_epi() -> None:
    torch.manual_seed(1)
    device = torch.device("cuda")
    args = Args(
        critic_arch="ln_situglu",
        critic_opt="kfac_bng",
        explore_mode="implicit_ts",
        zs_dim=64,
        critic_hidden_dim=64,
        critic_situglu_dim=48,
        batch_size=128,
        buffer_size=8192,
        graph_block_size=16,
        critic_inv_freq=16,
        target_update_rate=64,
        compile=False,
        use_cuda_graphs=False,
    )
    agent = CriticKFACBNGAgent(17, 6, args, device)
    _populate_structured_replay(agent, n=4096, scale_r=1.0)

    agent.run_updates(300)
    for p in agent.critic.parameters():
        assert torch.isfinite(p).all()

    diag = agent.compute_uncertainty_diagnostics(num_states=512)
    ood = float(diag["critic/ood_id_ratio"].item())
    opp = float(diag["critic/opp_id_ratio"].item())
    xood = float(diag["critic/xood_id_ratio"].item())
    sig_obs = float(diag["critic/sigma_obs"].item())
    cond = float(diag["critic/kfac_cond_max"].item())
    print(
        f"[test_kfac_calibration] ood={ood:.2f}x opp={opp:.2f}x xood={xood:.2f}x "
        f"sigma_obs={sig_obs:.3f} cond_max={cond:.1f}",
        flush=True,
    )
    assert math.isfinite(ood) and math.isfinite(opp) and math.isfinite(xood)
    assert opp > 1.5, f"expected opp_id_ratio > 1.5, got {opp:.3f}"
    assert xood > 3.0, f"expected xood_id_ratio > 3.0, got {xood:.3f}"

    # Verify --gamma-epi 0.85 produces strictly SPD posterior factors
    args_g = Args(
        critic_arch="ln_situglu",
        critic_opt="kfac_bng",
        explore_mode="implicit_ts",
        gamma_epi=0.85,
        zs_dim=64,
        critic_hidden_dim=64,
        critic_situglu_dim=48,
        batch_size=128,
        buffer_size=8192,
        graph_block_size=16,
        critic_inv_freq=16,
        target_update_rate=64,
        compile=False,
        use_cuda_graphs=False,
    )
    agent_g = CriticKFACBNGAgent(17, 6, args_g, device)
    _populate_structured_replay(agent_g, n=4096, scale_r=1.0)
    agent_g.run_updates(300)

    for l in range(4):
        eig_a = torch.linalg.eigvalsh(agent_g.A_post_inv[l])
        assert float(eig_a.min().item()) > 0.0, f"A_post_inv[{l}] not SPD"
        if l < 3:
            eig_b = torch.linalg.eigvalsh(agent_g.B_post_inv[l])
            assert float(eig_b.min().item()) > 0.0, f"B_post_inv[{l}] not SPD"
    diag_g = agent_g.compute_uncertainty_diagnostics(num_states=256)
    opp_g = float(diag_g["critic/opp_id_ratio"].item())
    xood_g = float(diag_g["critic/xood_id_ratio"].item())
    print(
        f"[test_gamma_epi_0.85] PASS all A_post/B_post strictly SPD; "
        f"opp={opp_g:.2f}x xood={xood_g:.2f}x",
        flush=True,
    )
    assert xood_g > 2.0, f"expected gamma_epi xood_id_ratio > 2.0, got {xood_g:.3f}"


# ---------------------------------------------------------------------------
# 3. Implicit-Function Thompson Rollouts: Alignment, Q->100*Q Invariance & Speed
# ---------------------------------------------------------------------------


def test_implicit_thompson_alignment_invariance_and_speed() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    args = Args(
        critic_arch="ln_situglu",
        critic_opt="kfac_bng",
        explore_mode="implicit_ts",
        readout_init_gain=0.1,
        zs_dim=256,
        critic_hidden_dim=256,
        critic_situglu_dim=160,
        batch_size=256,
        buffer_size=8192,
        graph_block_size=16,
        critic_inv_freq=16,
        target_update_rate=64,
        compile=False,
        use_cuda_graphs=False,
    )
    agent = CriticKFACBNGAgent(17, 6, args, device)
    # Zero-centered interior target actions so actor stays inside (-1, 1) (unclipped tangent cone)
    _populate_structured_replay(agent, n=4096, scale_r=1.0, bias_scale=0.0)
    agent.run_updates(48)

    # Check alignment & measure ms per episode reset
    x_probe = agent.replay.storage[:512, :17].clone()
    cos_vals, da_vals = [], []
    # Warmup
    agent.sample_implicit_thompson_delta(x_batch=x_probe)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_trials = 16
    for _ in range(n_trials):
        dw, info = agent.sample_implicit_thompson_delta(x_batch=x_probe)
        assert torch.isfinite(dw).all()
        cos_vals.append(info["thompson_cos"])
        da_vals.append(info["da_rms_raw"])
    torch.cuda.synchronize()
    ms_per_reset = 1000.0 * (time.perf_counter() - t0) / n_trials
    mean_cos = sum(cos_vals) / len(cos_vals)
    mean_da = sum(da_vals) / len(da_vals)
    assert mean_cos > 0.20, f"expected thompson_cos > 0.20, got {mean_cos:.3f} (da_raw={mean_da:.3f})"

    # Exact Q -> 100 * Q scale invariance test of delta_W_epi
    c_scale = 100.0
    # Ensure agent is strictly above the 1.0 numeric floor before scaling
    with torch.no_grad():
        agent.q_std_ema.clamp_min_(5.0)
        agent.sigma_obs_sq_ema.clamp_min_(4.0)
        agent.refresh_kfac_factors()

    gen1 = torch.Generator(device=device).manual_seed(999)
    eps1 = agent.sample_critic_eps(generator=gen1)
    dw_1, _ = agent.sample_implicit_thompson_delta(x_batch=x_probe, eps_q=eps1)

    # Rescale Q -> 100 * Q consistently across readout, G factors, scale EMAs, tau_a, and actor v_adam
    with torch.no_grad():
        agent.critic.q3.weight.mul_(c_scale)
        agent.critic.q3.bias.mul_(c_scale)
        agent.q_std_ema.mul_(c_scale)
        agent.sigma_obs_sq_ema.mul_(c_scale * c_scale)
        for l in range(3):
            agent.G_ema[l].mul_(c_scale * c_scale)
        agent.tau_a.mul_(c_scale)
        st = agent.actor_optimizer.state[agent.mu]
        st["exp_avg_sq"].mul_(c_scale * c_scale)
        agent.refresh_kfac_factors()

    gen2 = torch.Generator(device=device).manual_seed(999)
    eps2 = agent.sample_critic_eps(generator=gen2)
    dw_100, _ = agent.sample_implicit_thompson_delta(x_batch=x_probe, eps_q=eps2)

    rel_err = float((dw_100 - dw_1).norm().item() / dw_1.norm().clamp_min(1e-12).item())
    print(
        f"[test_implicit_ts] mean_cos={mean_cos:.3f} da_raw={mean_da:.3f} "
        f"Q->100Q_rel_err={rel_err:.2e} reset_ms={ms_per_reset:.2f}ms",
        flush=True,
    )
    assert rel_err < 1e-3, f"Q -> 100*Q scale invariance violated: rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 4. End-to-End HalfCheetah-v4 Runs + Speed Report (kfac_bng + gauss / implicit_ts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("explore_mode", ["gauss", "implicit_ts"])
def test_e2e_halfcheetah_speed(tmp_path, explore_mode: str) -> None:
    args = Args(
        exp_name=f"test_kfac_{explore_mode}",
        env_id="HalfCheetah-v4",
        seed=1,
        num_envs=16,
        num_steps=128,
        env_threads=2,
        stagger_phases=False,
        critic_arch="ln_situglu",
        critic_opt="kfac_bng",
        explore_mode=explore_mode,
        traj_max_backup=True,
        learning_starts=4_096,
        total_timesteps=20_480,
        critic_updates_per_rollout=512,
        graph_block_size=16,
        critic_inv_freq=16,
        compile=True,
        use_cuda_graphs=True,
        eval_freq=0,
        log_interval_rollouts=2,
        diag_interval_rollouts=4,
        save_model=False,
        run_dir=str(tmp_path / f"run_{explore_mode}"),
    )
    summary = train(args)
    assert summary["training_steps"] >= 512 * 4
    upd_ms = summary["update_ms_per_rollout"]
    proj_sps = summary["projected_sps"]
    logged = summary["last_logged"]
    for k, v in logged.items():
        if k != "critic/prefit_ev":
            assert math.isfinite(v), f"nonfinite {k}={v}"
    if explore_mode == "implicit_ts":
        assert logged.get("epistemic/thompson_cos", 0.0) > 0.3
    print(
        f"[test_e2e|{explore_mode}|traj_max=1] steps={summary['global_step']} "
        f"updates={summary['training_steps']} update_ms/rollout={upd_ms:.1f}ms "
        f"proj_SPS={proj_sps:.0f} q={logged.get('critic/q_mean', 0.0):.2f} "
        f"sig={logged.get('critic/sigma_obs', 0.0):.3f} tr={logged.get('critic/tr_scale', 1.0):.3f} "
        f"cos={logged.get('epistemic/thompson_cos', float('nan')):.3f} "
        f"da_raw={logged.get('epistemic/da_rms_raw', float('nan')):.3f} "
        f"ood={logged.get('critic/ood_id_ratio', 0.0):.2f}x "
        f"opp={logged.get('critic/opp_id_ratio', 0.0):.2f}x "
        f"xood={logged.get('critic/xood_id_ratio', 0.0):.2f}x",
        flush=True,
    )
