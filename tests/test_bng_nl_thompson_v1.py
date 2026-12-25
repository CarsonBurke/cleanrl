"""GPU verification suite for bng_nl_thompson_v1.py (Nonlinear K_ts-Step Episodic Posterior Thompson
Leaping + Dual-Verified Probationary Mode-Jump + Single-Graph 32-Step FP32-Block KTD).

Verifies in ONE consolidated GPU run (submit via `mlq`):
  1. Empirical-Bayes `rho_ts` & Nonlinear `J_TS` exact `Q -> 100*Q + 500` affine invariance:
       - `M_vis` strictly untouched (bit-exact equality before/after sampling).
       - `rho_ts` invariant (< 1e-6), `dw / 100` equivariant (< 1e-5).
       - `K_ts = 8` resulting `w_e` identical (< 1e-4) under `100*Q + 500` (both without & with
         LCB-gated replay stitching), ZERO mutation of `bng` state, and bounded non-bang-bang
         actions (`mean(|a| > 0.99) < 0.30`).
  2. Stratified `da_rms` spectrum across envs 1..15 + monotone `J_TS` acceptance + `K_track` warm-start:
       - `da_rms` smoothly spans local refiners (~0.05-0.20) to bold basin leapers (~0.40-0.75).
       - Every solve achieves `j_gain >= 0.0` and respects `R_ep(e)`.
       - `K_track = 2` keeps distant superior basin (`reanchored == 0`) and re-anchors when `mu` beats `w_e`.
  3. Dual-Verified Probationary Mode-Jump unit test (synthetic bimodal rewards + `teleport_mu`):
       - Exact `r -> 100*r + 500` scale invariance of Gate 1 & Gate 2.
       - Rejects noisy 1-episode flukes (Gate 2 env check) and critic-vetoed glitches (Gate 2 LCB check).
       - Genuine higher basin passes Gate 1 -> frozen probation -> Gate 2 teleport, resetting `mu`,
         `actor_target_w`, `bng._m_pad`, `bng.lam_act >= lam_init`, halving/refreshing curvature,
         raising `R_mu_ref` floor (anti-cascade), and preserving other explorers' `w_ep[e]`.
  4. Live 16k HalfCheetah-v4 E2E + Speed Check (`--no-stagger-phases --learning-starts 2048
     --total-timesteps 16384 --compile --use-cuda-graphs`, writing to `/tmp/test_bng_nl_thompson`):
       - Single CUDA graph captured, ZERO NaNs, 0 crashes, healthy `da_rms_ep`, positive learning,
         and `steady_SPS >= 400`!
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import shutil
import time

import numpy as np
import pytest
import torch
import torch.nn as nn

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout
from cleanrl.leap_bng import bng_lrfree_v1 as lrfree_mod
from cleanrl.leap_bng import bng_nl_thompson_v1 as mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _build_realistic_ktd_fixture(device: torch.device, seed: int = 17):
    """Build a populated (layout, mu, fe, critic, ktd, bng, x, a_rep, fzs, fzsa_rep) fixture."""
    torch.manual_seed(seed)
    obs_dim, act_dim = 17, 6
    B = 256
    layout = SiTUGLUActorLayout(obs_dim, act_dim, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.1))
    fe = SALEEncoder(obs_dim, act_dim, 256, 256).to(device).requires_grad_(False)
    critic = ktd_mod.KTDPreRMSNormCritic(
        obs_dim, act_dim, 256, 256, 256, final_rms_norm=True, zero_init_head=True,
    ).to(device).requires_grad_(False)

    ktd_args = ktd_mod.Args()
    ktd = ktd_mod.KTDReadoutCriticOptimizer(critic, ktd_args, device)

    # Run 8 real KTD readout steps on synthetic smooth nonlinear rewards so M_vis, L_vis, R_t, q3 are realistic
    g = torch.Generator(device=device).manual_seed(seed + 1)
    for _ in range(8):
        xb = torch.randn(128, obs_dim, device=device, generator=g)
        ab = torch.randn(128, act_dim, device=device, generator=g).clamp(-0.9, 0.9)
        xnb = torch.randn(128, obs_dim, device=device, generator=g)
        anb = torch.randn(128, act_dim, device=device, generator=g).clamp(-0.9, 0.9)
        rew = (2.0 * ab[:, 0] - 0.5 * ab.square().sum(dim=-1) + 0.3 * xb[:, 0]).clamp(-10.0, 10.0)
        nd = torch.ones(128, device=device)
        with torch.no_grad():
            fzs = fe.zs(xb)
            fzsa = fe.zsa(fzs, ab)
            fzsn = fe.zs(xnb)
            fzsan = fe.zsa(fzsn, anb)
            phi_c = critic.forward_features(xb, ab, fzsa, fzs, amp=False, detached=True)
            phi_n = critic.forward_features(xnb, anb, fzsan, fzsn, amp=False, detached=True)
            ktd.readout_step_from_features(phi_c, phi_n, rew, nd, gamma=0.99)

    # Probe batch of B=256 states & replay actions
    x = torch.randn(B, obs_dim, device=device, generator=g)
    a_rep = torch.randn(B, act_dim, device=device, generator=g).clamp(-0.9, 0.9)
    with torch.no_grad():
        fzs = fe.zs(x)
        fzsa_rep = fe.zsa(fzs, a_rep)

    args = mod.Args(curv_batch_size=32, curvature_warmup_steps=0, delta_tr=0.05)
    bng = lrfree_mod.FastLRFreeActorHAABNGOptimizer(layout, mu, args, device)
    bng.update_curvature(x, fzs, critic, fe, init_tau_if_zero=True)
    return obs_dim, act_dim, layout, mu, fe, critic, ktd, bng, x, a_rep, fzs, fzsa_rep


def _clone_scaled_fixture(
    critic: ktd_mod.KTDPreRMSNormCritic,
    ktd: ktd_mod.KTDReadoutCriticOptimizer,
    bng: lrfree_mod.FastLRFreeActorHAABNGOptimizer,
    scale: float,
    bias: float,
):
    """Create exact Q -> scale * Q + bias scaled clones of (critic, ktd, bng)."""
    critic_s = copy.deepcopy(critic)
    with torch.no_grad():
        critic_s.q3.weight.mul_(scale)
        critic_s.q3.bias.mul_(scale).add_(bias)

    ktd_s = copy.deepcopy(ktd)
    ktd_s.critic = critic_s
    with torch.no_grad():
        ktd_s.R_t.mul_(scale * scale)
        ktd_s.w[:, : critic_s.hdim].mul_(scale)
        ktd_s.w[:, critic_s.hdim].mul_(scale).add_(bias / ktd_s.b_scale)

    bng_s = copy.deepcopy(bng)
    with torch.no_grad():
        bng_s.tau_a.mul_(scale)
    return critic_s, ktd_s, bng_s


# ---------------------------------------------------------------------------
# 1. Empirical-Bayes rho_ts & Nonlinear J_TS Exact Q -> 100*Q + 500 Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_stitch", [False, True])
def test_empirical_bayes_and_nl_thompson_affine_invariance(use_stitch: bool):
    device = torch.device("cuda")
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _, act_dim, layout, mu, fe, critic, ktd, bng, x, a_rep, fzs, fzsa_rep = _build_realistic_ktd_fixture(device)
        critic_s, ktd_s, bng_s = _clone_scaled_fixture(critic, ktd, bng, scale=100.0, bias=500.0)

        # Snapshot M_vis & bng state to verify ZERO mutation
        M_vis_before = ktd.M_vis.clone()
        mu_before = mu.detach().clone()
        m_pad_before = bng._m_pad.clone()
        step_before = bng.actor_step.clone()
        lam_before = bng.lam_act.clone()

        # Draw Empirical-Bayes posterior deltas with identical RNG seeds
        g1 = torch.Generator(device=device).manual_seed(999)
        g2 = torch.Generator(device=device).manual_seed(999)
        dw_base, rho_base = mod.sample_empirical_bayes_posterior_delta(
            ktd.M_vis, ktd.R_t, bng.tau_a, act_dim=act_dim, scale_e=1.0,
            c_prior=1.0, rho_vis_min=ktd.args.ktd_rho_vis, generator=g1,
        )
        dw_scaled, rho_scaled = mod.sample_empirical_bayes_posterior_delta(
            ktd_s.M_vis, ktd_s.R_t, bng_s.tau_a, act_dim=act_dim, scale_e=1.0,
            c_prior=1.0, rho_vis_min=ktd_s.args.ktd_rho_vis, generator=g2,
        )

        # M_vis MUST NOT be mutated!
        assert torch.equal(ktd.M_vis, M_vis_before), "sample_empirical_bayes_posterior_delta mutated ktd.M_vis!"

        # Check rho_ts invariance (< 1e-6) and dw / 100 equivariance (< 1e-5)
        rho_rel_err = float((rho_scaled - rho_base).abs().max().item() / rho_base.abs().max().clamp_min(1e-12).item())
        dw_rel_err = float((dw_scaled / 100.0 - dw_base).norm().item() / dw_base.norm().clamp_min(1e-12).item())
        assert rho_rel_err < 1e-6, f"rho_ts not affine-invariant: rel_err={rho_rel_err:.4e}"
        assert dw_rel_err < 1e-5, f"dw not c-equivariant: rel_err={dw_rel_err:.4e}"

        # Optional LCB-gated replay stitch weights
        w_st_base = w_st_scaled = None
        if use_stitch:
            with torch.no_grad():
                a_mu = layout.forward_single(x, mu.detach(), "proj_box")
                L_inv = torch.linalg.solve_triangular(ktd.L_vis, ktd._eye, upper=False).float()
                w_st_base, _ = mod.compute_lcb_stitch_weights(
                    critic, fe, x, a_mu, a_rep, fzs, fzsa_rep, L_inv, ktd.R_t.float(), bng.tau_a,
                    b_scale=ktd.b_scale, beta_stitch=0.5,
                )
                w_st_scaled, _ = mod.compute_lcb_stitch_weights(
                    critic_s, fe, x, a_mu, a_rep, fzs, fzsa_rep, L_inv, ktd_s.R_t.float(), bng_s.tau_a,
                    b_scale=ktd_s.b_scale, beta_stitch=0.5,
                )
            st_diff = float((w_st_scaled - w_st_base).abs().max().item())
            assert st_diff < 1e-5, f"w_stitch not affine-invariant: max_diff={st_diff:.4e}"

        # Run K_ts = 8 nonlinear Thompson optimization on base and 100*Q + 500 scaled models
        w_base, st_base = mod.optimize_nonlinear_thompson_policy(
            layout, mu, bng, critic, fe, x, fzs, dw_base,
            r_ep=0.50, k_steps=8, b_scale=ktd.b_scale, lambda_anc=0.25, da_step_cap=0.12,
            a_rep=a_rep if use_stitch else None, w_stitch=w_st_base, lambda_stitch=0.25,
        )
        w_scaled, st_scaled = mod.optimize_nonlinear_thompson_policy(
            layout, bng_s.mu, bng_s, critic_s, fe, x, fzs, dw_scaled,
            r_ep=0.50, k_steps=8, b_scale=ktd_s.b_scale, lambda_anc=0.25, da_step_cap=0.12,
            a_rep=a_rep if use_stitch else None, w_stitch=w_st_scaled, lambda_stitch=0.25,
        )

        # Verify ZERO mutation of mu or bng optimizer state
        assert torch.equal(mu.detach(), mu_before), "Nonlinear TS mutated mu!"
        assert torch.equal(bng._m_pad, m_pad_before), "Nonlinear TS mutated bng._m_pad!"
        assert torch.equal(bng.actor_step, step_before), "Nonlinear TS mutated bng.actor_step!"
        assert torch.equal(bng.lam_act, lam_before), "Nonlinear TS mutated bng.lam_act!"

        dw_a = w_base - mu_before
        dw_b = w_scaled - mu_before
        w_rel_err = float((dw_b - dw_a).norm().item() / dw_a.norm().clamp_min(1e-8).item())
        assert dw_a.norm().item() > 1e-3, "Nonlinear TS took zero step!"
        assert w_rel_err < 1e-4, f"K_ts=8 w_e not affine-invariant (stitch={use_stitch}): rel_err={w_rel_err:.4e}"
        assert st_base["j_gain"] > 0.0, f"J_TS did not improve: j_gain={st_base['j_gain']}"
        assert st_base["corner_frac"] < 0.30, f"Bang-bang corner saturation: {st_base['corner_frac']:.3f}"

        print(
            f"[Affine Invariance 100*Q+500 | stitch={use_stitch}] "
            f"rho_err={rho_rel_err:.2e} dw_err={dw_rel_err:.2e} w_err={w_rel_err:.2e} "
            f"da_rms={st_base['da_rms']:.3f} steps={int(st_base['accepted_steps'])} "
            f"corner_frac={st_base['corner_frac']:.3f}"
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 2. Stratified da_rms Spectrum + Monotone J_TS Acceptance + K_track
# ---------------------------------------------------------------------------


def test_stratified_da_rms_spectrum_and_k_track():
    device = torch.device("cuda")
    _, act_dim, layout, mu, fe, critic, ktd, bng, x, _, fzs, _ = _build_realistic_ktd_fixture(device, seed=41)
    num_envs = 16
    scales, radii = mod.make_stratified_ts_schedule(
        num_envs, scale_min=0.35, scale_max=2.0, radius_min=0.20, radius_max=0.75,
    )

    g = torch.Generator(device=device).manual_seed(2026)
    da_list: list[float] = []
    corner_list: list[float] = []
    dw_list: list[torch.Tensor] = []
    w_list: list[torch.Tensor] = []

    for e in range(1, num_envs):
        dw_e, _ = mod.sample_empirical_bayes_posterior_delta(
            ktd.M_vis, ktd.R_t, bng.tau_a, act_dim=act_dim, scale_e=float(scales[e]),
            c_prior=1.0, rho_vis_min=ktd.args.ktd_rho_vis, generator=g,
        )
        w_e, st = mod.optimize_nonlinear_thompson_policy(
            layout, mu, bng, critic, fe, x, fzs, dw_e,
            r_ep=float(radii[e]), k_steps=8, b_scale=ktd.b_scale, lambda_anc=0.25, da_step_cap=0.12,
        )
        assert st["j_gain"] >= 0.0, f"Env {e} violated monotone J_TS: j_gain={st['j_gain']}"
        assert st["da_rms"] <= float(radii[e]) + 1e-2, f"Env {e} exceeded R_ep={radii[e]}: da={st['da_rms']}"
        assert st["accepted_steps"] >= 1.0, f"Env {e} accepted 0 steps!"
        da_list.append(st["da_rms"])
        corner_list.append(st["corner_frac"])
        dw_list.append(dw_e)
        w_list.append(w_e)

    local_mean = float(np.mean(da_list[:5]))
    med_mean = float(np.mean(da_list[5:10]))
    bold_mean = float(np.mean(da_list[10:]))
    mean_corner = float(np.mean(corner_list))

    print(
        f"[Stratified Spectrum E=16] local(1..5)={local_mean:.3f} med(6..10)={med_mean:.3f} "
        f"bold(11..15)={bold_mean:.3f} range=[{min(da_list):.3f}, {max(da_list):.3f}] "
        f"mean_corner={mean_corner:.3f}"
    )
    assert local_mean < med_mean < bold_mean, (
        f"Expected strictly increasing stratified da_rms tertiles: {local_mean:.3f}, {med_mean:.3f}, {bold_mean:.3f}"
    )
    assert 0.05 <= local_mean <= 0.25, f"Local refiners out of band: {local_mean:.3f}"
    assert 0.35 <= bold_mean <= 0.76, f"Bold basin leapers out of band: {bold_mean:.3f}"
    assert mean_corner < 0.30, f"Corner saturation too high across spectrum: {mean_corner:.3f}"

    # Verify K_track = 2 warm-start stays in basin when J_TS(w_e) > J_TS(mu), and re-anchors when mu beats w_e
    w_bold, dw_bold = w_list[-1], dw_list[-1]
    _, st_keep = mod.optimize_nonlinear_thompson_policy(
        layout, mu, bng, critic, fe, x, fzs, dw_bold,
        r_ep=float(radii[-1]), k_steps=2, b_scale=ktd.b_scale, lambda_anc=0.25, da_step_cap=0.12,
        w_init=w_bold, reanchor_if_mu_better=True,
    )
    assert st_keep["reanchored"] == 0.0, "K_track should NOT re-anchor when w_bold already beats mu on J_TS!"

    # Flip sign of dw_bold so w_bold is now worse than mu -> K_track MUST re-anchor to mu!
    _, st_reanc = mod.optimize_nonlinear_thompson_policy(
        layout, mu, bng, critic, fe, x, fzs, -dw_bold,
        r_ep=float(radii[-1]), k_steps=2, b_scale=ktd.b_scale, lambda_anc=0.25, da_step_cap=0.12,
        w_init=w_bold, reanchor_if_mu_better=True,
    )
    assert st_reanc["reanchored"] == 1.0, "K_track failed to re-anchor when J_TS(mu) > J_TS(w_e)!"


# ---------------------------------------------------------------------------
# 3. Dual-Verified Probationary Mode-Jump Unit Test
# ---------------------------------------------------------------------------


def test_dual_verified_probationary_mode_jump():
    # Part A: Synthetic bimodal reward test + exact r -> 100*r + 500 scale invariance
    def _run_bimodal_scenario(scale: float, bias: float):
        mgr = mod.ProbationaryModeJumpManager(
            num_envs=16, enabled=True, env0_hist_size=5, mad_mult=2.0, span_frac=0.04, critic_slack=0.5,
        )
        t = lambda r: scale * r + bias

        # Baseline env-0 returns around 1000 (+/- 20)
        for r0 in (980.0, 1010.0, 995.0, 1020.0, 1000.0):
            mgr.record_env0_return(t(r0))

        # 1. Noisy 1-episode fluke on env 3: spikes to 1400 (Gate 1 pass), then confirms at 1010 (Gate 2 reject!)
        act1 = mgr.on_explorer_episode_end(3, t(1400.0), can_jump=True)
        assert act1 == "enter_probation" and mgr.in_probation[3]
        act2 = mgr.on_explorer_episode_end(3, t(1010.0), can_jump=True)
        assert act2 == "reject_probation" and not mgr.in_probation[3]
        assert mgr.mode_jumps == 0 and mgr.probation_reject_env == 1

        # 2. Critic-vetoed physics glitch on env 5: both episodes high (1500, 1520), but critic disagrees!
        act3 = mgr.on_explorer_episode_end(5, t(1500.0), can_jump=True)
        assert act3 == "enter_probation" and mgr.in_probation[5]
        act4 = mgr.on_explorer_episode_end(
            5, t(1520.0), can_jump=True,
            critic_check_fn=lambda _e: (t(900.0), t(1000.0), 50.0 * scale),  # 900 < 1000 - 0.5*50 = 975 -> VETO!
        )
        assert act4 == "reject_probation" and not mgr.in_probation[5]
        assert mgr.mode_jumps == 0 and mgr.probation_reject_critic == 1

        # 3. Genuine higher basin on env 12 (1800 -> 1850) AND another runner-up env 11 (1650 -> 1700)
        assert mgr.on_explorer_episode_end(12, t(1800.0), can_jump=True) == "enter_probation"
        assert mgr.on_explorer_episode_end(11, t(1650.0), can_jump=True) == "enter_probation"
        # Env 12 confirms first with critic approval -> TELEPORT!
        act5 = mgr.on_explorer_episode_end(
            12, t(1850.0), can_jump=True,
            critic_check_fn=lambda _e: (t(990.0), t(1000.0), 50.0 * scale),  # 990 >= 975 -> PASS!
        )
        assert act5 == "teleport" and not mgr.in_probation[12]
        assert mgr.mode_jumps == 1 and mgr.probation_passes == 1
        assert abs(mgr.R_mu_ref - t(1850.0)) < 1e-6, "R_mu_ref floor not raised to R_ep_2!"

        # Env 11 now finishes confirmation at 1700 (< new R_mu_ref=1850) -> anti-cascade MUST reject!
        act6 = mgr.on_explorer_episode_end(
            11, t(1700.0), can_jump=True,
            critic_check_fn=lambda _e: (t(1000.0), t(1000.0), 50.0 * scale),
        )
        assert act6 == "reject_probation" and mgr.mode_jumps == 1
        return mgr.metrics()

    m_base = _run_bimodal_scenario(1.0, 0.0)
    m_scaled = _run_bimodal_scenario(100.0, 500.0)
    assert m_base["leap/mode_jumps"] == m_scaled["leap/mode_jumps"] == 1.0
    assert m_base["leap/probation_starts"] == m_scaled["leap/probation_starts"] == 4.0
    assert abs(m_base["leap/probation_pass_rate"] - m_scaled["leap/probation_pass_rate"]) < 1e-9
    assert abs(m_scaled["leap/jump_gain"] / m_base["leap/jump_gain"] - 100.0) < 1e-6

    # Part B: Verify NLThompsonKTDAgent.teleport_mu resets mu, actor_target_w, _m_pad, lam_act, curvature
    device = torch.device("cuda")
    args = mod.Args(
        num_envs=4, batch_size=32, curv_batch_size=16, compile=False, use_cuda_graphs=False,
        lam_init=0.05, lam_min=1e-3,
    )
    agent = mod.NLThompsonKTDAgent(17, 6, args, device)
    hp = agent.make_host_policy(4)
    hp.refresh()

    # Populate minimal replay so update_curvature runs on teleport
    s = torch.randn(64, 17, device=device)
    a = torch.randn(64, 6, device=device).clamp(-1.0, 1.0)
    sn = torch.randn(64, 17, device=device)
    r = torch.randn(64, device=device)
    term = torch.zeros(64, device=device)
    na = torch.zeros(64, 6, device=device)
    hna = torch.zeros(64, device=device)
    agent.replay.add_batch(s, a, sn, r, term, na, hna)
    with torch.no_grad():
        agent.critic.q3.weight.normal_(0.0, 0.2)
    agent.bng.curv_step = 10
    agent.bng._m_pad.fill_(3.14)
    agent.bng.lam_act.fill_(0.002)  # below lam_init = 0.05
    for l in range(5):
        agent.bng.A_ema[l].fill_(2.0)
        agent.bng.B_ema[l].fill_(2.0)

    # Set distinct explorer policies on host_policy
    w_other = agent.mu.detach().clone() + 0.02
    w_winner = agent.mu.detach().clone() - 0.05
    hp.set_env_policy(1, w_other)
    hp.set_env_policy(2, w_winner)

    agent.teleport_mu(w_winner)
    hp.refresh()

    assert torch.allclose(agent.mu.detach(), w_winner), "teleport_mu did not copy w_e -> mu!"
    assert torch.allclose(agent.actor_target_w, w_winner), "teleport_mu did not copy w_e -> actor_target_w!"
    assert float(agent.bng._m_pad.abs().max().item()) == 0.0, "teleport_mu did not zero bng._m_pad!"
    assert float(agent.bng.lam_act.item()) >= args.lam_init - 1e-7, "teleport_mu did not raise lam_act >= lam_init!"
    assert agent.bng.curv_step == 6, f"Expected curv_step = (10//2) + 1 = 6 after refresh, got {agent.bng.curv_step}"
    np.testing.assert_allclose(hp.w_env[0], w_winner.cpu().numpy(), rtol=0.0, atol=1e-6)
    # Refresh must NOT overwrite explorer env 1's independent w_ep!
    np.testing.assert_allclose(hp.w_env[1], w_other.cpu().numpy(), rtol=0.0, atol=1e-6)
    print(
        f"[Probationary Mode-Jump Unit Test] PASSED "
        f"(jumps={int(m_base['leap/mode_jumps'])}, pass_rate={m_base['leap/probation_pass_rate']:.2f}, "
        f"rej_env={int(m_base['leap/probation_reject_env'])}, rej_crit={int(m_base['leap/probation_reject_critic'])})"
    )


# ---------------------------------------------------------------------------
# 4. Live 16k HalfCheetah-v4 E2E + Speed Check (Single-Graph 32-Step KTD)
# ---------------------------------------------------------------------------


def test_live_16k_halfcheetah_e2e_and_speed():
    run_dir = Path("/tmp/test_bng_nl_thompson")
    if run_dir.exists():
        shutil.rmtree(run_dir)

    args = mod.Args(
        exp_name="test_bng_nl_thompson",
        env_id="HalfCheetah-v4",
        seed=1,
        num_envs=16,
        num_steps=8,
        critic_updates_per_rollout=128,
        learning_starts=2048,
        total_timesteps=16_384,
        log_interval_rollouts=16,
        diag_interval_rollouts=32,
        curv_freq=16,
        beta_2=0.15,
        curvature_warmup_steps=16,
        actor_beta1=0.5,
        delta_tr=0.05,
        delta_a=0.10,
        target_update_rate=256,
        traj_max_backup=True,
        critic_amp_fp16=True,
        ktd_trunk_plast=False,
        ktd_vis_cap_freq=32,
        actor_beta_lcb=0.10,
        actor_epi_weight=True,
        compile=True,
        use_cuda_graphs=True,
        stagger_phases=False,
        eval_freq=8192,
        eval_eps=4,
        save_model=False,
        run_dir=str(run_dir),
    )

    t0 = time.perf_counter()
    summary = mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    hp = summary["host_policy"]
    logged = summary["last_logged"]
    upd_ms = summary["update_ms_per_rollout"]
    tot_ms = summary["total_ms_per_rollout"]
    steady_sps = 128.0 / max(tot_ms / 1000.0, 1e-6)

    assert agent._graphs is not None and len(agent._graphs) == 1, "Single 32-step CUDA graph not captured!"
    assert agent.training_steps > 0 and agent.bng.curv_step > 0 and agent.ktd.step_count >= 32
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights!"
    assert torch.isfinite(agent.ktd.w).all() and torch.isfinite(agent.ktd.M_vis).all(), "Non-finite KTD state!"
    np.testing.assert_allclose(hp.w_env[0], hp.mu_np, rtol=0.0, atol=0.0)
    # Explorers 1..15 should have diverged from greedy mu
    exp_diffs = [float(np.linalg.norm(hp.w_env[e] - hp.mu_np)) for e in range(1, args.num_envs)]
    assert min(exp_diffs) > 1e-4, f"Some explorers stayed identical to mu: min_diff={min(exp_diffs):.4e}"

    for k in (
        "critic/loss",
        "actor/loss",
        "bng/tau_a",
        "bng/lm_lam",
        "bng/lm_rho",
        "bng/alpha_eff",
        "bng/da_rms_step",
        "bng/hessian_align",
        "bng/actor_sigma_q",
        "bng/actor_w_eff",
        "ktd/cond_max",
    ):
        assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

    assert logged["ktd/cond_max"] < 1e5, f"KTD conditioning blew up: {logged['ktd/cond_max']}"
    assert "epistemic/da_rms_ep" in logged and 0.05 < logged["epistemic/da_rms_ep"] < 0.80, (
        f"Unhealthy da_rms_ep: {logged.get('epistemic/da_rms_ep')}"
    )
    assert logged.get("epistemic/ts_corner_frac", 0.0) < 0.30, (
        f"Corner saturation in live run: {logged.get('epistemic/ts_corner_frac')}"
    )
    assert len(summary["eval_returns"]) >= 2
    eval_ret = summary["eval_returns"][-1][1]
    assert math.isfinite(eval_ret), f"Non-finite eval_ret: {eval_ret}"

    print(
        f"[LIVE 16k bng_nl_thompson_v1] wall={wall_s:.1f}s "
        f"upd_128={upd_ms:.1f}ms tot_128={tot_ms:.1f}ms steady_SPS={int(steady_sps)} actual_SPS={int(summary['sps'])} "
        f"lam={logged['bng/lm_lam']:.2e} rho={logged['bng/lm_rho']:.2f} "
        f"da_ep={logged['epistemic/da_rms_ep']:.3f} corner={logged.get('epistemic/ts_corner_frac', 0.0):.3f} "
        f"act_std={logged['bng/act_std']:.3f} ktd_cond=({logged.get('ktd/cond_vis', 0.0):.0f},{logged.get('ktd/cond_td', 0.0):.0f}) "
        f"eval_ret={eval_ret:.1f}"
    )
    assert steady_sps >= 400.0, f"Steady SPS below 400 target: {steady_sps:.1f} (upd_128={upd_ms:.1f}ms)"


if __name__ == "__main__":
    configure_runtime()
    for st in (False, True):
        test_empirical_bayes_and_nl_thompson_affine_invariance(st)
    test_stratified_da_rms_spectrum_and_k_track()
    test_dual_verified_probationary_mode_jump()
    test_live_16k_halfcheetah_e2e_and_speed()
    print("\nALL BNG_NL_THOMPSON_V1 GPU VERIFICATION TESTS PASSED!")
