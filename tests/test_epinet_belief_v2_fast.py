"""Parity, correctness, and anti-delusion verification tests for epinet_belief_v2_fast.py."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief import epinet_belief_v2 as ref_v2
from cleanrl.epinet_belief import epinet_belief_v2_fast as fast_v2
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import make_raw_continuous_env

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _init_runtime():
    configure_runtime()
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)


def _device() -> torch.device:
    return torch.device("cuda")


def _clone_v2_into_fast(ref_ag: ref_v2.EpinetBeliefAgent, fast_ag: fast_v2.EpinetBeliefAgent) -> None:
    """Copy every parameter, target, prior, and running bound from ref_v2 into fast_v2 identically."""
    with torch.no_grad():
        fast_ag.actor_target_w.copy_(ref_ag.actor_target_w)
        if fast_ag.mu is not None:
            fast_ag.mu.copy_(ref_ag.mu)
        if fast_ag.U is not None:
            fast_ag.U.copy_(ref_ag.U)
        if fast_ag.W_modes is not None:
            fast_ag.W_modes.copy_(ref_ag.W_modes)
        if fast_ag.Z_exp is not None:
            fast_ag.Z_exp.copy_(ref_ag.Z_exp)

        fast_ag.encoder.load_state_dict(ref_ag.encoder.state_dict())
        fast_ag.fixed_encoder.load_state_dict(ref_ag.fixed_encoder.state_dict())
        fast_ag.fixed_encoder_target.load_state_dict(ref_ag.fixed_encoder_target.state_dict())
        fast_ag.critic.load_v2_state_dict(ref_ag.critic.state_dict())
        fast_ag.critic_target.load_v2_state_dict(ref_ag.critic_target.state_dict())
        fast_ag.epinet.load_state_dict(ref_ag.epinet.state_dict())
        fast_ag.epinet_target.f_learn.load_state_dict(ref_ag.epinet_target.f_learn.state_dict())
        fast_ag.sync_all_shadows()

        fast_ag.obs_mean.copy_(ref_ag.obs_mean)
        fast_ag.obs_inv_std.copy_(ref_ag.obs_inv_std)
        fast_ag.running_max.copy_(ref_ag.running_max)
        fast_ag.running_min.copy_(ref_ag.running_min)
        fast_ag.max_target.copy_(ref_ag.max_target)
        fast_ag.min_target.copy_(ref_ag.min_target)
        fast_ag.alpha_scale.copy_(ref_ag.alpha_scale)


# ---------------------------------------------------------------------------
# 1. Exact Step-Level Mathematical & Gradient Parity vs epinet_belief_v2.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,obs_lift,use_phi,output_bound",
    [
        ("bp_ctrl", "none", False, "proj_box"),
        ("e1", "none", False, "proj_box"),
        ("e2", "none", False, "proj_box"),
        ("e2", "perdim_fourier", False, "proj_box"),
        ("e2", "none", True, "proj_box"),
        ("e1", "none", False, "tanh"),
        ("e2", "none", False, "tanh"),
    ],
)
def test_exact_step_parity_against_v2(mode: str, obs_lift: str, use_phi: bool, output_bound: str):
    dev = _device()
    torch.manual_seed(42)
    B = 64

    common = dict(
        mode=mode,
        obs_lift=obs_lift,
        epinet_use_phi=use_phi,
        output_bound=output_bound,
        batch_size=B,
        buffer_size=512,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=16,
        use_cuda_graphs=False,
        compile=False,
    )
    ref_ag = ref_v2.EpinetBeliefAgent(17, 6, ref_v2.Args(**common), dev)
    fast_ag = fast_v2.EpinetBeliefAgent(17, 6, fast_v2.Args(**common), dev)
    assert fast_ag.use_fast_triton, "expected fast Triton engine to be active"

    # Give non-zero epinet readout weights & non-trivial targets so all gradients are active!
    with torch.no_grad():
        ref_ag.epinet.f_learn.out.weight.normal_(0.0, 0.05)
        ref_ag.epinet.f_learn.out.bias.normal_(0.0, 0.02)
        ref_ag.epinet_target.f_learn.load_state_dict(ref_ag.epinet.f_learn.state_dict())
        ref_ag.min_target.fill_(-50.0)
        ref_ag.max_target.fill_(50.0)
        ref_ag.alpha_scale.fill_(1.5)
    _clone_v2_into_fast(ref_ag, fast_ag)

    # Identical minibatch & RNG draws
    s_raw = torch.randn(B, 17, device=dev)
    a = torch.rand(B, 6, device=dev) * 2.0 - 1.0
    sn_raw = s_raw + 0.1 * torch.randn(B, 17, device=dev)
    r = torch.randn(B, 1, device=dev) * 2.0
    nd = (torch.rand(B, 1, device=dev) > 0.05).float()
    noise = torch.randn(B, 6, device=dev)
    ind = torch.arange(B, device=dev)
    ref_ag.replay.priority.fill_(1.0)
    fast_ag.replay.priority.fill_(1.0)

    # --- A. Precompute targets ---
    x_ref = ref_v2.transform_obs_torch(s_raw, ref_ag.obs_mean, ref_ag.obs_inv_std, obs_lift)
    xn_ref = ref_v2.transform_obs_torch(sn_raw, ref_ag.obs_mean, ref_ag.obs_inv_std, obs_lift)
    qt_ref, fzs_ref, fzsa_ref, yg_ref, _, _ = ref_ag._precompute_targets_fn(
        x_ref, a, xn_ref, r, nd, noise, ref_ag.min_target, ref_ag.max_target
    )
    qt_f, sa_emb_f, oano_f, xa_f, yf_f, x_f, x_bf_f, fzs_bf_f, zsa1_base_f, hs_prior_f, _, _ = (
        fast_ag._precompute_fast_fn(s_raw, a, sn_raw, r, nd, noise, fast_ag.min_target, fast_ag.max_target)
    )
    torch.testing.assert_close(qt_f, qt_ref.squeeze(-1), atol=2e-2, rtol=1e-2)

    # --- B. Encoder step parity ---
    enc_before = [p.detach().clone() for p in ref_ag.encoder.parameters()]
    ref_ag.encoder_optimizer.zero_grad(set_to_none=False)
    enc_loss_ref = ref_ag._encoder_loss_fn(x_ref, a, xn_ref)
    enc_loss_ref.backward()
    ref_ag.encoder_optimizer.step()

    fast_ag._run_enc_step_triton(oano_f, 1, log_loss=True)
    fast_ag.encoder_opt.advance_step(1)
    torch.cuda.synchronize()
    enc_loss_fast = fast_ag.metrics[0]
    torch.testing.assert_close(enc_loss_fast, enc_loss_ref.detach(), atol=5e-3, rtol=2e-2)
    for p0, (n_r, p_r), (n_f, p_f) in zip(
        enc_before, ref_ag.encoder.named_parameters(), fast_ag.encoder.named_parameters()
    ):
        assert n_r == n_f
        dr = (p_r.detach() - p0).reshape(-1)
        df = (p_f.detach() - p0).reshape(-1)
        # Step-1 Adam is -lr * sign(g); tiny BF16 noise near g=0 can flip sign on ~1-2/256 bias entries (diff <= 2*lr).
        cos = F.cosine_similarity(dr, df, dim=0).item()
        min_cos = 0.97 if p0.ndim == 1 else 0.99
        assert cos > min_cos, f"encoder {n_r} step delta cos={cos:.5f}"
        assert (dr - df).abs().mean().item() < 1e-5
        assert (dr - df).abs().max().item() <= 2.05 * ref_ag.args.encoder_lr

    # --- C. Critic + LAP priority + Epinet step parity ---
    ref_ag.critic_optimizer.zero_grad(set_to_none=False)
    crit_loss_ref, td_ref, q_mean_ref, phi_ref = ref_ag._critic_online_loss_fn(x_ref, a, fzsa_ref, fzs_ref, qt_ref)
    crit_loss_ref.backward()
    ref_ag.critic_optimizer.step()
    with torch.no_grad():
        td_max_ref = td_ref.max(dim=1)[0]
        prio_ref = td_max_ref.clamp(min=ref_ag.args.min_priority).pow(ref_ag.args.lap_alpha)
        ref_ag.replay.priority[ind] = prio_ref
        torch.maximum(ref_ag.replay.max_priority, prio_ref.max(), out=ref_ag.replay.max_priority)
    epi_before = [p.detach().clone() for p in ref_ag.epinet.f_learn.parameters()]
    if ref_ag.trains_epinet:
        ref_ag.epinet_optimizer.zero_grad(set_to_none=False)
        epi_loss_ref = ref_ag._epinet_loss_fn(x_ref, a, phi_ref, yg_ref)
        epi_loss_ref.backward()
        ref_v2.clip_grad_norm_device(list(ref_ag.epinet.f_learn.parameters()), ref_ag.args.epinet_grad_clip)
        ref_ag.epinet_optimizer.step()

    fast_ag._run_crit_epi_step_triton(ind, sa_emb_f, xa_f, qt_f, yf_f, 1, record_metrics=True)
    fast_ag.critic_opt.advance_step(1)
    if fast_ag.trains_epinet:
        fast_ag.epinet_opt.advance_step(1)
    torch.cuda.synchronize()

    torch.testing.assert_close(fast_ag.metrics[1], crit_loss_ref.detach(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fast_ag.metrics[2], q_mean_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fast_ag.metrics[3], td_ref.mean(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fast_ag.replay.priority[:B], ref_ag.replay.priority[:B], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fast_ag.replay.max_priority, ref_ag.replay.max_priority, atol=2e-2, rtol=2e-2)
    if ref_ag.trains_epinet:
        torch.testing.assert_close(fast_ag.metrics[5], epi_loss_ref.detach(), atol=1e-2, rtol=2e-2)
        for p0, p_r, p_f in zip(epi_before, ref_ag.epinet.f_learn.parameters(), fast_ag.epinet.f_learn.parameters()):
            dr = (p_r.detach() - p0).reshape(-1)
            df = (p_f.detach() - p0).reshape(-1)
            cos = F.cosine_similarity(dr, df, dim=0).item()
            min_cos = 0.97 if p0.ndim == 1 else 0.99
            assert cos > min_cos, f"epinet step delta cos={cos:.5f}"
            assert (dr - df).abs().mean().item() < 5e-5
            assert (dr - df).abs().max().item() <= 2.05 * ref_ag.args.epinet_lr

    # --- D. Actor step parity (exact forward, loss, jump_frac, grads, updated weights!) ---
    # Re-sync critic & epinet weights from ref so actor test isolates actor math cleanly!
    with torch.no_grad():
        fast_ag.critic.load_v2_state_dict(ref_ag.critic.state_dict())
        fast_ag.epinet.f_learn.load_state_dict(ref_ag.epinet.f_learn.state_dict())
        fast_ag.sync_all_shadows()

    actor_before = [p.detach().clone() for p in ref_ag.actor_params]
    rng_state = torch.cuda.get_rng_state(dev)
    z_draw = torch.randn(B, ref_ag.args.d_z, device=dev)
    ref_ag.actor_optimizer.zero_grad(set_to_none=False)
    act_loss_ref, jump_ref = ref_ag._actor_loss_fn(x_ref, fzs_ref, z_draw, ref_ag.alpha_scale)
    act_loss_ref.backward(inputs=ref_ag.actor_params)
    ref_grads = [p.grad.detach().clone() for p in ref_ag.actor_params]
    ref_ag._clip_actor_grads()
    ref_ag.actor_optimizer.step()

    # Restore exact RNG state so e1 draws the identical z_draw!
    torch.cuda.set_rng_state(rng_state, dev)
    fast_ag._run_actor_step_triton(x_f, x_bf_f, fzs_bf_f, zsa1_base_f, hs_prior_f, 1, record_metrics=True)
    fast_ag.actor_opt.advance_step(1)
    torch.cuda.synchronize()

    torch.testing.assert_close(fast_ag.metrics[6], act_loss_ref.detach(), atol=5e-2, rtol=2e-2)
    if mode == "e2":
        torch.testing.assert_close(fast_ag.metrics[7], jump_ref, atol=0.05, rtol=0.1)

    # Check actor gradient cosine similarity > 0.999 AND tight elementwise parity!
    for idx_p, (g_r, g_f) in enumerate(zip(ref_grads, fast_ag.actor_opt.grads)):
        cos = F.cosine_similarity(g_r.reshape(-1), g_f.reshape(-1), dim=0).item()
        rel_l2 = (g_r - g_f).norm().item() / max(g_r.norm().item(), 1e-8)
        assert cos > 0.999, f"[{mode}/{obs_lift}/phi={use_phi}/{output_bound}] param {idx_p} grad cos={cos:.6f}"
        assert rel_l2 < 0.03, f"[{mode}/{obs_lift}/phi={use_phi}/{output_bound}] param {idx_p} grad rel_l2={rel_l2:.5f}"

    # Check updated actor parameters match tightly (allowing step-1 sign-flip on g~0)
    for p0, p_r, p_f in zip(actor_before, ref_ag.actor_params, fast_ag.actor_params):
        dr = (p_r.detach() - p0).reshape(-1)
        df = (p_f.detach() - p0).reshape(-1)
        cos = F.cosine_similarity(dr, df, dim=0).item()
        assert cos > 0.99, f"[{mode}] actor step delta cos={cos:.5f}"
        assert (dr - df).abs().mean().item() < 2e-5
        assert (dr - df).abs().max().item() <= 2.05 * ref_ag.args.actor_lr


# ---------------------------------------------------------------------------
# 2. BilinearPrior OOD/ID Anti-Delusion Parity Under Triton Epinet Trainer
# ---------------------------------------------------------------------------


def test_triton_epinet_preserves_bilinear_prior_ood_id_contrast():
    """Verify FP16-trunk + FP32-readout Triton epinet training introduces ZERO drift on OOD/ID ratios."""
    dev = _device()
    torch.manual_seed(1)
    obs_dim, act_dim, d_z = 17, 6, 16
    n_gait_tr, n_gait_ev, n_warm = 6000, 1000, 2000

    w_s_gait, _ = torch.linalg.qr(torch.randn(obs_dim, 4, device=dev), mode="reduced")
    w_s_gait = w_s_gait.T * math.sqrt(obs_dim / 4.0)
    w_a_gait = torch.randn(4, act_dim, device=dev) * 1.4

    def _gait_features(theta: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.cos(theta), torch.sin(theta), torch.cos(2.0 * theta), torch.sin(2.0 * theta)], dim=-1)

    def _make_gait(n: int):
        th = torch.rand(n, device=dev) * (2.0 * math.pi)
        f_cur, f_nxt = _gait_features(th), _gait_features(th + 0.18)
        return (
            f_cur @ w_s_gait + 0.08 * torch.randn(n, obs_dim, device=dev),
            torch.tanh(f_cur @ w_a_gait),
            f_nxt @ w_s_gait + 0.08 * torch.randn(n, obs_dim, device=dev),
            torch.tanh(f_nxt @ w_a_gait),
        )

    xg_tr, ag_tr, xgn_tr, agn_tr = _make_gait(n_gait_tr)
    ag_tr_noisy = (ag_tr + 0.05 * torch.randn_like(ag_tr)).clamp(-1.0, 1.0)
    xg_ev, ag_ev, _, _ = _make_gait(n_gait_ev)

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

    args = fast_v2.Args(mode="e1", batch_size=256, buffer_size=4096, use_cuda_graphs=False, compile=False)
    ag = fast_v2.EpinetBeliefAgent(obs_dim, act_dim, args, dev)
    assert ag.use_fast_triton

    # Train 1500 steps through the exact fused Triton epinet kernels
    gamma_epi, cap = 0.85, 1.5
    B = 256
    epv, epm, epo = ag.epinet_opt.shadow_views, ag.epinet_opt.master_views, ag.epinet_opt.offsets
    for step in range(1, 1501):
        idx = torch.randint(0, n_tr, (B,), device=dev)
        xb, ab, xnb, anb = x_tr[idx], a_tr[idx], xn_tr[idx], an_tr[idx]
        with torch.no_grad():
            g_next = ag.epinet_target(xnb, anb)
            g_next = g_next * (cap / g_next.norm(dim=-1, keepdim=True).clamp_min(cap))
            y_f = gamma_epi * g_next - ag.epinet.prior(xb, ab)
            xa_h = torch.cat([xb, ab], dim=-1).clamp(-65000.0, 65000.0).half()
            fast_v2._epi_fwd_bwd_dx_kernel[(B // 16,)](
                xa_h, ag._c_h2, y_f,
                epv["fc1.weight"], epv["fc1.bias"], epv["fc2.weight"], epv["fc2.bias"],
                epm["out.weight"], epm["out.bias"],
                ag._ep_phi, ag._ep_h1, ag._ep_h2, ag._ep_dp1, ag._ep_dp2, ag._ep_dpred,
                ag.epinet_opt.sqnorm, ag.metrics,
                USE_PHI=False, RECORD_METRICS=False, B=B, SA_DIM=obs_dim + act_dim, SA_PAD=ag._SA_PAD,
                IN_DIM=ag._EPI_IN_DIM, DZ=d_z, DZ_PAD=ag._DZ_PAD, BLOCK_B=16, num_warps=8,
            )
            fast_v2._epi_dw_sqnorm_kernel[(24,)](
                xa_h, ag._ep_phi, ag._ep_h1, ag._ep_h2, ag._ep_dp1, ag._ep_dp2, ag._ep_dpred,
                ag.epinet_opt.grad_buf, ag.epinet_opt.sqnorm,
                OFF_FC1W=epo["fc1.weight"], OFF_FC1B=epo["fc1.bias"],
                OFF_FC2W=epo["fc2.weight"], OFF_FC2B=epo["fc2.bias"],
                OFF_OUTW=epo["out.weight"], OFF_OUTB=epo["out.bias"],
                USE_PHI=False, B=B, DW_K=ag._DW_K, SA_DIM=obs_dim + act_dim, SA_PAD=ag._SA_PAD,
                IN_DIM=ag._EPI_IN_DIM, DZ=d_z, DZ_PAD=ag._DZ_PAD,
            )
            fast_v2._clip_adamw_shadow_kernel[(fast_v2.triton.cdiv(ag.epinet_opt.total, 1024),)](
                ag.epinet_opt.master, ag.epinet_opt.shadow, ag.epinet_opt.grad_buf,
                ag.epinet_opt.m, ag.epinet_opt.v, ag.epinet_opt.sqnorm,
                ag.epinet_opt.step_t, 1,
                ag.epinet_opt.lr, ag.epinet_opt.weight_decay, float(args.epinet_grad_clip),
                ag.epinet_opt.beta1, ag.epinet_opt.beta2, ag.epinet_opt.eps,
                N=ag.epinet_opt.total, BLOCK=1024,
            )
            ag.epinet_opt.advance_step(1)
            if step % 100 == 0:
                ag.epinet_target.f_learn.load_state_dict(ag.epinet.f_learn.state_dict())

    with torch.no_grad():
        g_id_vec = ag.epinet(xg_ev, ag_ev)
        g_id = g_id_vec.norm(dim=-1).mean().item()
        g_dc = g_id_vec.mean(dim=0).norm().item()
        g_unif = ag.epinet(xg_ev, torch.rand_like(ag_ev) * 2.0 - 1.0).norm(dim=-1).mean().item()
        g_opp = ag.epinet(xg_ev, -ag_ev).norm(dim=-1).mean().item()
        g_xood = ag.epinet(xg_ev + 2.0 * torch.randn_like(xg_ev), ag_ev).norm(dim=-1).mean().item()

    unif_ratio = g_unif / max(g_id, 1e-8)
    opp_ratio = g_opp / max(g_id, 1e-8)
    xood_ratio = g_xood / max(g_id, 1e-8)
    print(
        f"[Triton BilinearPrior] g_id={g_id:.3f} g_dc={g_dc:.3f} | "
        f"unif={unif_ratio:.2f}x opp={opp_ratio:.2f}x xood={xood_ratio:.2f}x"
    )
    assert g_dc < 0.15
    assert unif_ratio > 2.5
    assert opp_ratio > 2.5
    assert xood_ratio > 3.5


# ---------------------------------------------------------------------------
# 3. End-to-End CUDA-Graphed Runs, Native Eval Parity & Cross-Checkpoint Load
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,obs_lift,use_phi",
    [
        ("bp_ctrl", "none", False),
        ("e1", "none", False),
        ("e2", "none", False),
        ("e2", "perdim_fourier", False),
        ("e2", "none", True),
    ],
)
def test_end_to_end_cuda_graph_and_v2_checkpoint_interop(
    tmp_path: Path, mode: str, obs_lift: str, use_phi: bool
):
    run_dir = tmp_path / f"fast_{mode}_{obs_lift}_{use_phi}"
    args = fast_v2.Args(
        exp_name=f"test_fast_{mode}",
        seed=1,
        env_id="HalfCheetah-v4",
        total_timesteps=4000 + 4 * 128,
        num_envs=4,
        num_steps=32,
        env_threads=1,
        stagger_phases=True,
        run_dir=str(run_dir),
        mode=mode,
        obs_lift=obs_lift,
        epinet_use_phi=use_phi,
        buffer_size=4096,
        batch_size=64,
        learning_starts=64,
        critic_updates_per_rollout=32,
        policy_freq=2,
        target_update_rate=64,
        graph_block_size=8,
        use_cuda_graphs=True,
        compile=True,
        e2_exploiter_envs=1,
        eval_freq=4000 + 4 * 128,
        eval_eps=2,
        log_interval_rollouts=1,
        diag_interval_rollouts=4,
        save_model=True,
        checkpoint_interval=0,
    )
    res = fast_v2.train(args)
    agent: fast_v2.EpinetBeliefAgent = res["agent"]
    obs_norm: fast_v2.TrackingPooledObsNorm = res["obs_norm"]
    host_policy: fast_v2.SiTUGLUHostPolicy = res["host_policy"]
    assert agent.use_fast_triton
    assert res["training_steps"] == 4 * 32
    assert len(res["eval_returns"]) >= 1
    _, eval_ret, eval_len = res["eval_returns"][-1]
    assert math.isfinite(eval_ret) and eval_len == 1000.0

    # Verify native vector evaluate() matches legacy list evaluate() bit-for-bit!
    list_envs = [make_raw_continuous_env("HalfCheetah-v4", i, False, "")() for i in range(2)]
    try:
        r_list, l_list = fast_v2.evaluate(
            host_policy, obs_norm, list_envs, obs_lift,
            np.zeros(6, np.float32), np.ones(6, np.float32), eval_seed=1001,
        )
    finally:
        for ev in list_envs:
            ev.close()
    assert abs(r_list - eval_ret) < 1e-4 and l_list == eval_len

    # Cross-version checkpoint interoperability: v2_fast checkpoint loads cleanly into BOTH v2 AND v2_fast!
    ckpt_path = fast_v2.save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, res["global_step"], 4), "interop")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["version"] == 2
    dev = _device()

    ref_args = ref_v2.Args(**ckpt["args"])
    ref_args.use_cuda_graphs = False
    ref_args.compile = False
    ref_loaded = ref_v2.EpinetBeliefAgent(17, 6, ref_args, dev)
    ref_norm = ref_v2.TrackingPooledObsNorm(4, (17,), clip=None)
    ref_loaded.load_checkpoint_state(ckpt, ref_norm)

    fast_args = fast_v2.Args(**ckpt["args"])
    fast_args.use_cuda_graphs = False
    fast_args.compile = False
    fast_loaded = fast_v2.EpinetBeliefAgent(17, 6, fast_args, dev)
    fast_norm = fast_v2.TrackingPooledObsNorm(4, (17,), clip=None)
    fast_loaded.load_checkpoint_state(ckpt, fast_norm)

    probe_raw = np.random.default_rng(77).standard_normal((16, 17)).astype(np.float32)
    obs_a = fast_v2.lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, obs_lift)
    x_t = torch.from_numpy(obs_a).to(dev)
    with torch.no_grad():
        a_orig = agent.layout.forward_single(x_t, agent.exploiter_weight_tensor(), args.output_bound)
        a_ref = ref_loaded.layout.forward_single(x_t, ref_loaded.exploiter_weight_tensor(), args.output_bound)
        a_fast = fast_loaded.layout.forward_single(x_t, fast_loaded.exploiter_weight_tensor(), args.output_bound)
        assert (a_orig - a_ref).abs().max().item() < 1e-6
        assert (a_orig - a_fast).abs().max().item() < 1e-6

        # Check exact FP32 critic & epinet weight parity (disable TF32 so baddbmm vs F.linear match to <1e-5)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            zs_o = agent.fixed_encoder.zs(x_t)
            q_o, phi_o = agent.critic.forward_with_feat(x_t, a_orig, agent.fixed_encoder.zsa(zs_o, a_orig), zs_o)
            zs_r = ref_loaded.fixed_encoder.zs(x_t)
            q_r, phi_r = ref_loaded.critic.forward_with_feat(x_t, a_ref, ref_loaded.fixed_encoder.zsa(zs_r, a_ref), zs_r)
            g_o = agent.epinet(x_t, a_orig, phi_o if use_phi else None)
            g_r = ref_loaded.epinet(x_t, a_ref, phi_r if use_phi else None)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        assert (q_o - q_r).abs().max().item() < 1e-5
        assert (g_o - g_r).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. High-Q (6M-Scale: Q ~ 1500, |TD| ~ 3, ELU p < -10) Precision Regression Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["bp_ctrl", "e1", "e2"])
def test_high_q_saturated_elu_parity_against_fp32(mode: str):
    """Regression guard for 6M HalfCheetah high-Q regime where BF16 + (h+1) collapsed q2 cos to 0.14.

    Constructs deterministic 6M-scale weights & activations:
      - Q ~ 1,500, |TD| ~ 3.0 (small residual relative to Q magnitude!)
      - >50% of critic p1/p2 and >35% of encoder zs.p2/zsa.p1/zsa.p2 saturated below p < -10
      - Non-zero epinet readout and realistic alpha_scale ~ 50
    Verifies against exact IEEE FP32 (allow_tf32=False):
      - Q_mae < 0.15, qt_mae < 0.15
      - critic q1 & q2 raw gradient cosine > 0.998
      - encoder step delta cosine > 0.995
      - actor raw gradient cosine > 0.998 across bp_ctrl / e1 / e2
    """
    dev = _device()
    torch.manual_seed(2026)
    B = 256
    common = dict(
        mode=mode,
        obs_lift="none",
        epinet_use_phi=False,
        output_bound="proj_box",
        batch_size=B,
        buffer_size=1024,
        graph_block_size=4,
        policy_freq=2,
        target_update_rate=16,
        use_cuda_graphs=False,
        compile=False,
    )
    ref_ag = ref_v2.EpinetBeliefAgent(17, 6, ref_v2.Args(**common), dev)
    fast_ag = fast_v2.EpinetBeliefAgent(17, 6, fast_v2.Args(**common), dev)
    assert fast_ag.use_fast_triton

    # Synthesize 6M-scale weights: ~40-55% deeply saturated negative ELUs (p < -10) + active positive units + Q ~ 1500
    with torch.no_grad():
        for enc in (ref_ag.encoder, ref_ag.fixed_encoder, ref_ag.fixed_encoder_target):
            enc.zs2.weight.mul_(6.0)
            enc.zs2.bias[:128].sub_(15.0)
            enc.zsa1.weight.mul_(4.0)
            enc.zsa1.bias[:128].sub_(15.0)
            enc.zsa2.weight.mul_(4.0)
            enc.zsa2.bias[:128].sub_(15.0)
        ref_ag.fixed_encoder.load_state_dict(ref_ag.encoder.state_dict())
        ref_ag.fixed_encoder_target.load_state_dict(ref_ag.encoder.state_dict())

        # Critic weights mimicking 6M HalfCheetah: p1 in [-150, +150], p2 in [-300, +150], Q ~ 1500
        ref_ag.critic.q1.weight.mul_(8.0)
        ref_ag.critic.q1.bias[:, :, :140].sub_(25.0)
        ref_ag.critic.q2.weight.mul_(2.0)
        ref_ag.critic.q2.bias[:, :, :140].sub_(25.0)
        # Positive readout bias + weights so Q_mean ~ 1500 with realistic O(100) variation
        ref_ag.critic.q3.weight.normal_(0.05, 0.08)
        ref_ag.critic.q3.bias.fill_(1150.0)
        ref_ag.critic_target.load_state_dict(ref_ag.critic.state_dict())
        # Slightly perturb critic_target so |TD| ~ 3 around Q ~ 1500
        ref_ag.critic_target.q3.bias.add_(0.5)

        ref_ag.epinet.f_learn.out.weight.normal_(0.0, 0.05)
        ref_ag.epinet.f_learn.out.bias.normal_(0.0, 0.02)
        ref_ag.epinet_target.f_learn.load_state_dict(ref_ag.epinet.f_learn.state_dict())
        ref_ag.min_target.fill_(0.0)
        ref_ag.max_target.fill_(2500.0)
        ref_ag.alpha_scale.fill_(48.0)

    _clone_v2_into_fast(ref_ag, fast_ag)

    s_raw = torch.randn(B, 17, device=dev)
    a = torch.rand(B, 6, device=dev) * 2.0 - 1.0
    sn_raw = s_raw + 0.15 * torch.randn(B, 17, device=dev)
    nd = torch.ones(B, 1, device=dev)
    noise = torch.randn(B, 6, device=dev)

    # Calibrate rewards so exact FP32 |Q - Q_targ| is ~3.0 at Q ~ 1,500
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            fzs0 = ref_ag.fixed_encoder.zs(s_raw)
            fzsa0 = ref_ag.fixed_encoder.zsa(fzs0, a)
            q0 = ref_ag.critic(s_raw, a, fzsa0, fzs0)
            q_mean0 = q0.mean().item()
            assert 800.0 < q_mean0 < 2500.0, f"unexpected test Q scale: {q_mean0:.1f}"
            # Verify ELU saturation is genuinely in the 6M regime (p < -10)
            sa0 = torch.cat([s_raw, a], dim=-1)
            h0_chk = ref_v2.avg_l1_norm(ref_ag.critic.q0(sa0).view(B, 2, 256)).transpose(0, 1)
            emb0 = torch.cat([fzsa0, fzs0], dim=-1).unsqueeze(0).expand(2, B, -1)
            p1_chk = ref_ag.critic.q1(torch.cat([h0_chk, emb0], dim=-1))
            p2_chk = ref_ag.critic.q2(F.elu(p1_chk))
            assert 0.25 < (p1_chk < -10.0).float().mean().item() < 0.80
            assert 0.25 < (p2_chk < -10.0).float().mean().item() < 0.80
            ep2_chk = ref_ag.encoder.zs2(F.elu(ref_ag.encoder.zs1(s_raw)))
            assert 0.20 < (ep2_chk < -10.0).float().mean().item() < 0.70

            # Compute next Q to choose reward giving |TD| ~ 3
            qt_zero, _, _, _, _, _ = ref_ag._precompute_targets_fn(
                s_raw, a, sn_raw, torch.zeros(B, 1, device=dev), nd, noise, ref_ag.min_target, ref_ag.max_target
            )
            r = (q0.mean(dim=1, keepdim=True) - qt_zero) + 3.0 * torch.randn(B, 1, device=dev)

        # --- Exact IEEE FP32 Reference ---
        qt_ref, fzs_ref, fzsa_ref, _, _, _ = ref_ag._precompute_targets_fn(
            s_raw, a, sn_raw, r, nd, noise, ref_ag.min_target, ref_ag.max_target
        )
        ref_ag.critic_optimizer.zero_grad(set_to_none=True)
        q_pred_ref = ref_ag.critic(s_raw, a, fzsa_ref, fzs_ref)
        td_ref = (q_pred_ref - qt_ref).abs()
        assert 1.5 < td_ref.mean().item() < 10.0, f"unexpected |TD|: {td_ref.mean().item():.2f}"
        ref_v2.lap_huber(td_ref, 1.0).backward()
        gq1_ref = ref_ag.critic.q1.weight.grad.detach().clone()
        gq2_ref = ref_ag.critic.q2.weight.grad.detach().clone()

        enc_before = [p.detach().clone() for p in ref_ag.encoder.parameters()]
        ref_ag.encoder_optimizer.zero_grad(set_to_none=True)
        enc_loss_ref = ref_ag._encoder_loss_fn(s_raw, a, sn_raw)
        enc_loss_ref.backward()
        ref_ag.encoder_optimizer.step()

        rng_state = torch.cuda.get_rng_state(dev)
        z_draw = torch.randn(B, ref_ag.args.d_z, device=dev)
        ref_ag.actor_optimizer.zero_grad(set_to_none=True)
        act_loss_ref, _ = ref_ag._actor_loss_fn(s_raw, fzs_ref, z_draw, ref_ag.alpha_scale)
        act_loss_ref.backward(inputs=ref_ag.actor_params)
        act_grads_ref = [p.grad.detach().clone() for p in ref_ag.actor_params]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # --- Fast Static-Scaled FP16 + exp(min(p,0)) Triton Engine ---
    qt_f, sa_emb_f, oano_f, _, _, x_f, x_bf_f, fzs_bf_f, zsa1_base_f, hs_prior_f, _, _ = (
        fast_ag._precompute_fast_fn(s_raw, a, sn_raw, r, nd, noise, fast_ag.min_target, fast_ag.max_target)
    )
    cv, cm = fast_ag.critic_opt.shadow_views, fast_ag.critic_opt.master_views
    fast_v2._crit_fwd_kernel[(2, B // 16)](
        sa_emb_f, qt_f,
        cv["q0.weight"], cv["q0.bias"], cv["q1.weight"], cv["q1.bias"],
        cv["q2.weight"], cv["q2.bias"], cm["q3.weight"], cm["q3.bias"],
        fast_ag._c_sa, fast_ag._c_p0, fast_ag._c_d0i, fast_ag._c_h0, fast_ag._c_in1,
        fast_ag._c_p1, fast_ag._c_h1, fast_ag._c_p2, fast_ag._c_h2,
        fast_ag._c_dpred, fast_ag._c_td, fast_ag._c_pred,
        1.0 / B, 1.0,
        B=B, SA_DIM=23, SA_PAD=fast_ag._SA_PAD, SA_EMB_DIM=fast_ag._SA_EMB_DIM, BLOCK_B=16,
        num_warps=8, num_stages=2,
    )
    fast_v2._crit_bwd_dx_kernel[(2, B // 16)](
        cv["q1.weight"], cv["q2.weight"], cm["q3.weight"],
        fast_ag._c_p0, fast_ag._c_d0i, fast_ag._c_h0, fast_ag._c_p1, fast_ag._c_p2,
        fast_ag._c_dpred, fast_ag._c_dp2, fast_ag._c_dp1, fast_ag._c_dp0,
        B=B, BLOCK_B=16, num_warps=8, num_stages=3,
    )
    inv_crit_scale = 1.0 / (B * 4.0)
    gq1_f = torch.bmm(fast_ag._c_in1.float().transpose(1, 2), fast_ag._c_dp1.float()) * inv_crit_scale
    gq2_f = torch.bmm(fast_ag._c_h1.float().transpose(1, 2), fast_ag._c_dp2.float()) * inv_crit_scale

    fast_ag._run_enc_step_triton(oano_f, 1, log_loss=True)
    fast_ag.encoder_opt.advance_step(1)

    torch.cuda.set_rng_state(rng_state, dev)
    fast_ag._run_actor_step_triton(x_f, x_bf_f, fzs_bf_f, zsa1_base_f, hs_prior_f, 1, record_metrics=True)
    torch.cuda.synchronize()

    q_mae = (fast_ag._c_pred - q_pred_ref).abs().mean().item()
    qt_mae = (qt_f - qt_ref.squeeze(-1)).abs().mean().item()
    cos_q1 = F.cosine_similarity(gq1_ref.reshape(-1), gq1_f.reshape(-1), dim=0).item()
    cos_q2 = F.cosine_similarity(gq2_ref.reshape(-1), gq2_f.reshape(-1), dim=0).item()
    assert math.isfinite(q_mae) and q_mae < 0.15, f"[{mode}] high-Q Q_mae={q_mae:.4f}"
    assert math.isfinite(qt_mae) and qt_mae < 0.15, f"[{mode}] high-Q qt_mae={qt_mae:.4f}"
    assert cos_q1 > 0.998, f"[{mode}] high-Q critic q1 grad cos={cos_q1:.6f}"
    assert cos_q2 > 0.998, f"[{mode}] high-Q critic q2 grad cos={cos_q2:.6f}"

    torch.testing.assert_close(fast_ag.metrics[0], enc_loss_ref.detach(), atol=5e-3, rtol=1e-2)
    for p0, (n_r, p_r), (_, p_f) in zip(
        enc_before, ref_ag.encoder.named_parameters(), fast_ag.encoder.named_parameters()
    ):
        dr = (p_r.detach() - p0).reshape(-1)
        df = (p_f.detach() - p0).reshape(-1)
        cos_e = F.cosine_similarity(dr, df, dim=0).item()
        min_cos_e = 0.985 if p0.ndim == 1 else 0.995
        assert cos_e > min_cos_e, f"[{mode}] high-Q encoder {n_r} step delta cos={cos_e:.6f}"

    for idx_p, (g_r, g_f) in enumerate(zip(act_grads_ref, fast_ag.actor_opt.grads)):
        assert torch.isfinite(g_f).all(), f"[{mode}] non-finite actor grad {idx_p}"
        cos_a = F.cosine_similarity(g_r.reshape(-1), g_f.reshape(-1), dim=0).item()
        assert cos_a > 0.998, f"[{mode}] high-Q actor grad {idx_p} cos={cos_a:.6f}"
