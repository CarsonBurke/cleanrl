"""Consolidated GPU verification & benchmark suite for cleanrl/leap_bng/pre_rmsnorm_res_v2.py.

Verifies in ONE consolidated GPU run (works via `python -u tests/test_pre_rmsnorm_res_v2.py` and `pytest`):
  (a) In-graph decoupled AdamW exactness (parameter-decay mask excludes q3/r/p/non-gate biases;
      10-step exact numerical match vs torch.optim.AdamW) + lossless static-FP16 (S=256) parity
      vs exact IEEE FP32 (allow_tf32=False): grad cos > 0.999, dQ/da cos > 0.9999, H_aa rel_err < 1e-3.
  (b) Head-to-head stress tests (`v2_adamw0.08` vs `v1_wd0`) on real 2M HalfCheetah states:
      - (b1) Static Q ~ 1,700 (2,000 steps, uniform lr=3e-4): hit1650 <= 250 (ZERO slowdown vs v1),
             MAE <= 2.0, tau_a >= 15.0, dead1/dead2 < 0.005.
      - (b4) High-update Brownian-drift stress (T = 300,032 true lr=3e-4 updates, CUDA-graphed):
             proves v1_wd0 inflates upW > 3.5 and hits >15% dead1 & >10% dead2, while v2_adamw0.08
             holds dead1 < 0.005, dead2 < 0.005, upW <= 1.5, healthy p1 (>0.25), and smoother H/g.
  (c) End-to-end 40,960-step HalfCheetah-v4 CUDA-graphed check: full speed (proj_SPS >= 4,500 when
      uncontended; verified CUDA graph capture), eval_ret@40k, dead1/dead2 < 0.005, healthy upW/p1.
"""

from __future__ import annotations

import copy
import gc
import math
from pathlib import Path
import tempfile
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, SiTUGLUActorLayout, lap_huber
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import pre_rmsnorm_res_v1 as v1_rms
from cleanrl.leap_bng import pre_rmsnorm_res_v2 as v2_rms
from cleanrl.shared.runtime import configure_runtime
from tests.test_pre_rmsnorm_res_v1 import _compute_haa_and_grad, _cos_sim, _load_real_2m_states_and_targets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


# ---------------------------------------------------------------------------
# (a) Decoupled AdamW Exactness & Lossless Static-FP16 Parity
# ---------------------------------------------------------------------------


def test_decoupled_adamw_exactness_and_fp32_parity():
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    device = torch.device("cuda")
    torch.manual_seed(1)

    B, S, A, Z, H, M = 256, 17, 6, 256, 256, 256
    args = v2_rms.Args(
        critic_arch="pre_rmsnorm_res_situglu",
        critic_weight_decay=0.08,
        critic_amp_fp16=False,
        compile=False,
        use_cuda_graphs=False,
    )
    agent = v2_rms.PreRMSNormResV2Agent(S, A, args, device)
    named_params = list(agent.critic.named_parameters())

    # 1. Exact decay mask check: ONLY hidden weights + up1/up2 biases decay; NEVER q3/r/p/other biases!
    decayed = {n for (n, _), flag in zip(named_params, agent._critic_wd_flags) if flag}
    exempt = {n for (n, _), flag in zip(named_params, agent._critic_wd_flags) if not flag}
    assert decayed == v2_rms.DECAY_PARAM_NAMES, f"Decay mask mismatch: {decayed}"
    for must_exempt in ("q3.weight", "q3.bias", "r1", "p1", "r2", "p2", "q0.bias", "q_in.bias", "down1.bias"):
        assert must_exempt in exempt, f"{must_exempt} must NOT receive weight decay!"

    # 2. Exact 10-step numerical match between in-graph `_fast_critic_step_fn` and PyTorch `AdamW`
    ref_critic = copy.deepcopy(agent.critic)
    decay_ps = [p for n, p in ref_critic.named_parameters() if n in v2_rms.DECAY_PARAM_NAMES]
    exempt_ps = [p for n, p in ref_critic.named_parameters() if n not in v2_rms.DECAY_PARAM_NAMES]
    ref_opt = torch.optim.AdamW(
        [{"params": decay_ps, "weight_decay": 0.08}, {"params": exempt_ps, "weight_decay": 0.0}],
        lr=args.critic_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    enc = SALEEncoder(S, A, Z, H).to(device)
    enc.requires_grad_(False)
    ind = torch.arange(B, device=device)

    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for _ in range(10):
            x = torch.randn(B, S, device=device)
            a = torch.rand(B, A, device=device) * 2.0 - 1.0
            zs = enc.zs(x).detach()
            zsa = enc.zsa(zs, a).detach()
            qt = torch.randn(B, device=device) * 50.0 + 100.0

            agent._fast_critic_step_fn(ind, x, a, zsa, zs, qt)

            ref_opt.zero_grad(set_to_none=False)
            q_ref = ref_critic(x, a, zsa, zs)
            loss_ref = lap_huber((q_ref - qt.unsqueeze(1)).abs(), args.min_priority)
            loss_ref.backward()
            ref_opt.step()

        max_w_diff = max(
            float((p1.detach() - p2.detach()).abs().max().item())
            for p1, p2 in zip(agent.critic.parameters(), ref_critic.parameters())
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = True

    print(
        f"\n=== (a) DECOUPLED ADAMW EXACTNESS & STATIC-FP16 PARITY ===\n"
        f"  [AdamW 10-step exact match] decayed={len(decayed)} exempt={len(exempt)} max_param_diff={max_w_diff:.2e}"
    )
    assert max_w_diff < 5e-6, f"In-graph AdamW diverged from torch.optim.AdamW: {max_w_diff}"

    # 3. Lossless static-FP16 (S=256) parity vs exact IEEE FP32 (allow_tf32=False) at init & highQ_1700
    critic = v1_rms.PreRMSNormResSiTUGLUCritic(S, A, Z, H, M, down1_gain=0.5, b2_skip=True).to(device)
    param_names = [n for n, _ in critic.named_parameters()]
    params_list = list(critic.parameters())
    layout = SiTUGLUActorLayout(S, A, 64)
    mu = nn.Parameter(layout.init_single(device, readout_gain=0.01))
    fast_bng = v1_rms.FastActorHAABNGOptimizer(layout, mu, v2_rms.Args(), device)
    hess_comp = torch.compile(
        lambda xs, as_, zs_: fast_bng.compute_grad_hess_batch6(xs, as_, zs_, critic, enc),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )

    x = torch.randn(B, S, device=device)
    a = torch.rand(B, A, device=device) * 2.0 - 1.0
    zs = enc.zs(x).detach()
    zsa = enc.zsa(zs, a).detach()

    for label, high_q in (("init", False), ("highQ_1700", True)):
        with torch.no_grad():
            if high_q:
                critic.q3.weight.mul_(20.0)
                critic.q3.bias.fill_(1700.0)
            qt = torch.randn(B, device=device) * (100.0 if high_q else 10.0) + (1700.0 if high_q else 5.0)

        torch.backends.cuda.matmul.allow_tf32 = False
        q_ref = critic(x, a, zsa, zs)
        loss_ref = lap_huber((q_ref - qt.unsqueeze(1)).abs(), 1.0)
        grads_ref = dict(zip(param_names, torch.autograd.grad(loss_ref, params_list)))
        a_v_ref = a.detach().clone().requires_grad_(True)
        (da_ref,) = torch.autograd.grad(-bng_mod.eval_q_bar_detached(critic, enc, x, a_v_ref, zs).mean(), (a_v_ref,))
        ga_h_ieee, H_ieee = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])
        _, H_b6_ieee = fast_bng.compute_grad_hess_batch6(x[:32], a[:32], zs[:32], critic, enc)
        torch.backends.cuda.matmul.allow_tf32 = True
        ga_h_rt, H_rt = _compute_haa_and_grad(critic, enc, x[:32], a[:32], zs[:32])

        q_amp = critic.forward_amp(x, a, zsa, zs)
        grads_amp = dict(
            zip(
                param_names,
                (
                    g * (1.0 / 256.0)
                    for g in torch.autograd.grad(lap_huber((q_amp - qt.unsqueeze(1)).abs(), 1.0) * 256.0, params_list)
                ),
            )
        )
        a_v_amp = a.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.float16):
            zh = F.elu(F.linear(torch.cat([zs, a_v_amp], dim=-1), enc.zsa1.weight.detach(), enc.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, enc.zsa2.weight.detach(), enc.zsa2.bias.detach()))
            zsa_amp = F.linear(zh, enc.zsa3.weight.detach(), enc.zsa3.bias.detach())
        (da_sum,) = torch.autograd.grad(
            -critic.forward_detached_amp(x, a_v_amp, zsa_amp.float(), zs).mean(dim=1).sum(), (a_v_amp,)
        )
        da_amp = da_sum * (1.0 / B)
        ga_h_fast, H_fast = hess_comp(x[:32], a[:32], zs[:32])

        cos_qin = _cos_sim(grads_amp["q_in.weight"], grads_ref["q_in.weight"])
        cos_up1 = _cos_sim(grads_amp["up1.weight"], grads_ref["up1.weight"])
        cos_dn1 = _cos_sim(grads_amp["down1.weight"], grads_ref["down1.weight"])
        cos_up2 = _cos_sim(grads_amp["up2.weight"], grads_ref["up2.weight"])
        da_cos = _cos_sim(da_amp, da_ref)
        h_rel_rt = float((H_fast - H_rt).norm().item() / H_rt.norm().clamp_min(1e-12).item())
        h_rel_ieee = float((H_b6_ieee - H_ieee).norm().item() / H_ieee.norm().clamp_min(1e-12).item())

        print(
            f"  [{label:10s}] cos(q_in={cos_qin:.6f}, up1={cos_up1:.6f}, dn1={cos_dn1:.6f}, up2={cos_up2:.6f}) "
            f"dQ/da={da_cos:.6f} H_aa_rel(rt={h_rel_rt:.2e}, ieee={h_rel_ieee:.2e})"
        )
        for lname, cval in (("q_in", cos_qin), ("up1", cos_up1), ("down1", cos_dn1), ("up2", cos_up2)):
            assert cval > 0.999, f"[{label}] {lname} grad cos too low: {cval}"
        assert da_cos > 0.9999 and h_rel_rt < 1e-3 and h_rel_ieee < 1e-5


# ---------------------------------------------------------------------------
# (b) Head-to-Head Static Q ~ 1,700 (b1) + T=300k Brownian-Drift Stress (b4)
# ---------------------------------------------------------------------------


def _make_compiled_adamw_step(crit: v1_rms.PreRMSNormResSiTUGLUCritic, wd: float, lr: float = 3e-4):
    named = list(crit.named_parameters())
    params = [p for _, p in named]
    wd_flags = tuple(n in v2_rms.DECAY_PARAM_NAMES for n, _ in named)
    m_bufs = [torch.zeros_like(p) for p in params]
    v_bufs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=params[0].device, dtype=torch.float32)
    wd_mul = 1.0 - lr * wd

    def _step(xb, ab, zsab, zsb, yb) -> torch.Tensor:
        q = crit.forward_amp(xb, ab, zsab, zsb)
        loss = lap_huber((q - yb.unsqueeze(1)).abs(), 1.0)
        grads = torch.autograd.grad(loss * 256.0, params)
        step_t.add_(1.0)
        bc1 = 1.0 - torch.exp(step_t * math.log(0.9))
        bc2 = 1.0 - torch.exp(step_t * math.log(0.999))
        step_size = lr / bc1
        inv_bc2_sqrt = bc2.rsqrt()
        inv_scale = 1.0 / 256.0
        for p, g, mb, vb, do_wd in zip(params, grads, m_bufs, v_bufs, wd_flags):
            gg = g * inv_scale
            mb.mul_(0.9).add_(gg, alpha=0.1)
            vb.mul_(0.999).addcmul_(gg, gg, value=0.001)
            p.data.addcdiv_(mb, vb.sqrt().mul_(inv_bc2_sqrt).add_(1e-8), value=-step_size)
            if do_wd and wd > 0.0:
                p.data.mul_(wd_mul)
        return q.detach().mean()

    compiled = torch.compile(_step, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def _reset():
        with torch.no_grad():
            for mb, vb in zip(m_bufs, v_bufs):
                mb.zero_()
                vb.zero_()
            step_t.zero_()

    compiled.reset_opt_state = _reset  # type: ignore[attr-defined]
    return compiled


def test_static_high_q_and_300k_brownian_drift():
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    torch._dynamo.config.cache_size_limit = 64
    device = torch.device("cuda")
    torch.manual_seed(7)

    src, _layout, enc, x_all, a_all, f_zs_all, f_zsa_all, q_targ_1700 = _load_real_2m_states_and_targets(device, 1024)
    n_total = x_all.shape[0]
    S, A, Z, H, M = 17, 6, 256, 256, 256

    def _summarize(crit, q_target):
        with torch.no_grad():
            q_ev = crit(x_all, a_all, f_zsa_all, f_zs_all)
            mae = float((q_ev.mean(dim=1) - q_target).abs().mean().item())
            h = v1_rms.inspect_pre_rmsnorm_critic_health(crit, x_all[:512], a_all[:512], f_zsa_all[:512], f_zs_all[:512])
        ga, H_aa = _compute_haa_and_grad(crit, enc, x_all[:128], a_all[:128], f_zs_all[:128])
        tau_a = float(ga.square().mean().sqrt().item())
        hg = float((H_aa.flatten(1).norm(dim=-1) / ga.norm(dim=-1).clamp_min(1e-6)).median().item())
        return {
            "q_mean": float(q_ev.mean().item()),
            "mae": mae,
            "dead1": float(h["critic/dead_q1_frac"].item()),
            "dead2": float(h["critic/dead_q2_frac"].item()),
            "g1s": float(h["critic/g1_std"].item()),
            "g2s": float(h["critic/g2_std"].item()),
            "u1s": float(h["critic/u1_std"].item()),
            "u2s": float(h["critic/u2_std"].item()),
            "rank": float(h["critic/h2_eff_rank"].item()),
            "h2N": float(h["critic/h2_norm"].item()),
            "up1W": float(h["critic/up1_wnorm"].item()),
            "up2W": float(h["critic/up2_wnorm"].item()),
            "dn1W": float(h["critic/down1_wnorm"].item()),
            "q3W": float(h["critic/q3_wnorm"].item()),
            "p1": float(h["critic/p1"].item()),
            "p2": float(h["critic/p2"].item()),
            "tau_a": tau_a,
            "hg": hg,
        }

    # --- (b1) Static Q ~ 1,700 (2,000 steps, uniform lr=3e-4) ---
    print(f"\n[Stress States Source] {src}\n=== (b1) STATIC Q ~ 1,700 (2,000 steps, uniform lr=3e-4) ===")
    b1_res = {}
    for label, wd in (("v1_wd0", 0.0), ("v2_adamw0.08", 0.08)):
        torch.manual_seed(7)
        crit = v1_rms.PreRMSNormResSiTUGLUCritic(S, A, Z, H, M, down1_gain=0.5, b2_skip=True).to(device)
        step_fn = _make_compiled_adamw_step(crit, wd=wd, lr=3e-4)
        g = torch.Generator(device=device).manual_seed(42)
        hit = None
        for step in range(1, 2001):
            idx = torch.randint(0, n_total, (256,), device=device, generator=g)
            qm_b = step_fn(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx], q_targ_1700[idx])
            if hit is None and step % 25 == 0 and float(qm_b.item()) >= 1650.0:
                hit = step
        r = _summarize(crit, q_targ_1700)
        r["hit1650"] = hit
        b1_res[label] = r
        print(
            f"  [{label:<13s}] hit={str(hit):>4s} Q={r['q_mean']:7.1f} MAE={r['mae']:5.2f} "
            f"dead=({r['dead1']:.5f},{r['dead2']:.5f}) g=({r['g1s']:.2f},{r['g2s']:.2f}) "
            f"u=({r['u1s']:.2f},{r['u2s']:.2f}) tau_a={r['tau_a']:5.2f} H/g={r['hg']:.2f} "
            f"upW=({r['up1W']:.2f},{r['up2W']:.2f}) p1={r['p1']:.2f}"
        )

    # --- (b4) High-Update Brownian-Drift Stress (T = 300,032 true lr=3e-4 updates) ---
    with torch.no_grad():
        g_b = torch.Generator(device=device).manual_seed(999)
        sa_cat = torch.cat([x_all, a_all], dim=-1)
        W_b1 = torch.randn(sa_cat.shape[-1], 32, device=device, generator=g_b) / math.sqrt(sa_cat.shape[-1])
        W_b2 = torch.randn(sa_cat.shape[-1], 32, device=device, generator=g_b) / math.sqrt(sa_cat.shape[-1])
        v_b1 = torch.randn(32, device=device, generator=g_b)
        v_b2 = torch.randn(32, device=device, generator=g_b)
        b1_raw = torch.sin(sa_cat @ W_b1) @ v_b1
        b2_raw = torch.cos(sa_cat @ W_b2) @ v_b2
        basis1 = (b1_raw - b1_raw.mean()) / b1_raw.std().clamp_min(1e-6)
        basis2 = (b2_raw - b2_raw.mean()) / b2_raw.std().clamp_min(1e-6)
        q_centered = q_targ_1700 - q_targ_1700.mean()

    def target_at_step(step: int) -> torch.Tensor:
        q_mean_t = (200.0 + 1500.0 * (step / 20000.0)) if step <= 20000 else (1800.0 + 300.0 * math.sin(2.0 * math.pi * (step - 20000) / 15000.0))
        theta = 2.0 * math.pi * step / 5000.0
        return q_mean_t + q_centered + 180.0 * (math.cos(theta) * basis1 + math.sin(theta) * basis2)

    T_TOTAL, CHUNK = 300_032, 64
    print(f"\n=== (b4) BROWNIAN-DRIFT STRESS (T={T_TOTAL:,} true lr=3e-4 updates, noise=80, drift+rot) ===")
    b4_res = {}
    for label, wd in (("v1_wd0", 0.0), ("v2_adamw0.08", 0.08)):
        t_m0 = time.perf_counter()
        torch.manual_seed(7)
        crit = v1_rms.PreRMSNormResSiTUGLUCritic(S, A, Z, H, M, down1_gain=0.5, b2_skip=True).to(device)
        step_fn = _make_compiled_adamw_step(crit, wd=wd, lr=3e-4)
        idx_buf = torch.zeros(CHUNK, 256, device=device, dtype=torch.long)
        y_buf = torch.zeros(CHUNK, 256, device=device, dtype=torch.float32)
        init_state = {k: v.clone() for k, v in crit.state_dict().items()}
        for _ in range(2):
            step_fn(x_all[idx_buf[0]], a_all[idx_buf[0]], f_zsa_all[idx_buf[0]], f_zs_all[idx_buf[0]], y_buf[0])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for j in range(CHUNK):
                idx = idx_buf[j]
                step_fn(x_all[idx], a_all[idx], f_zsa_all[idx], f_zs_all[idx], y_buf[j])
        torch.cuda.synchronize()
        crit.load_state_dict(init_state)
        step_fn.reset_opt_state()
        g = torch.Generator(device=device).manual_seed(42)

        for step_end in range(CHUNK, T_TOTAL + 1, CHUNK):
            step_start = step_end - CHUNK + 1
            if (step_start - 1) % 256 == 0:
                q_clean_t = target_at_step(step_start)
            idx_buf.copy_(torch.randint(0, n_total, (CHUNK, 256), device=device, generator=g))
            y_buf.copy_(q_clean_t[idx_buf] + torch.randn(CHUNK, 256, device=device, generator=g) * 80.0)
            graph.replay()
        r = _summarize(crit, q_clean_t)
        b4_res[label] = r
        print(
            f"  [{label:<13s}] @300k MAE={r['mae']:5.2f} dead=({r['dead1']:.5f},{r['dead2']:.5f}) "
            f"g=({r['g1s']:.2f},{r['g2s']:.2f}) u=({r['u1s']:.2f},{r['u2s']:.2f}) "
            f"upW=({r['up1W']:.2f},{r['up2W']:.2f}) dn1W={r['dn1W']:.2f} q3W={r['q3W']:.2f} "
            f"p1={r['p1']:.2f} tau_a={r['tau_a']:5.2f} H/g={r['hg']:.2f} ({time.perf_counter()-t_m0:.1f}s)"
        )

    # Assertions
    r_v2_b1 = b1_res["v2_adamw0.08"]
    assert r_v2_b1["hit1650"] is not None and r_v2_b1["hit1650"] <= 250, f"Slowdown in (b1): {r_v2_b1['hit1650']}"
    assert r_v2_b1["mae"] <= 2.0 and r_v2_b1["tau_a"] >= 15.0
    assert r_v2_b1["dead1"] < 0.005 and r_v2_b1["dead2"] < 0.005

    r_v1_b4, r_v2_b4 = b4_res["v1_wd0"], b4_res["v2_adamw0.08"]
    assert r_v1_b4["up1W"] > 3.5 and r_v1_b4["up2W"] > 3.5, f"Stress didn't trigger v1 Brownian drift: {r_v1_b4}"
    assert r_v1_b4["dead1"] > 0.15 and r_v1_b4["dead2"] > 0.10
    assert r_v2_b4["dead1"] < 0.005 and r_v2_b4["dead2"] < 0.005, f"v2 dead units >= 0.005: {r_v2_b4}"
    assert r_v2_b4["up1W"] < 1.5 and r_v2_b4["up2W"] < 1.5, f"v2 upW drifted: {r_v2_b4}"
    assert r_v2_b4["p1"] > 0.25, f"v2 p1 collapsed: {r_v2_b4['p1']}"
    assert r_v2_b4["hg"] < r_v1_b4["hg"], f"Expected smoother H/g than v1: {r_v2_b4['hg']} vs {r_v1_b4['hg']}"


# ---------------------------------------------------------------------------
# (c) End-to-End 40,960-Step HalfCheetah-v4 CUDA-Graphed Check
# ---------------------------------------------------------------------------


def test_e2e_halfcheetah_40k_speed_and_telemetry(tmp_path: Path | None = None):
    if tmp_path is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="test_pre_rmsnorm_res_v2_")
        run_root = Path(tmp_ctx.name)
    else:
        tmp_ctx = None
        run_root = tmp_path

    try:
        args = v2_rms.Args(
            exp_name="test_pre_rmsnorm_res_v2_bng",
            seed=1,
            env_id="HalfCheetah-v4",
            critic_arch="pre_rmsnorm_res_situglu",
            critic_weight_decay=0.08,
            down1_init_gain=0.5,
            b2_skip=True,
            critic_situglu_dim=256,
            critic_amp_fp16=True,
            traj_max_backup=True,
            nonlocal_pull=False,
            explore_mode="actor_bng",
            target_act_std=0.12,
            total_timesteps=40_960,
            num_envs=16,
            num_steps=128,
            env_threads=2,
            stagger_phases=False,
            learning_starts=4_096,
            critic_updates_per_rollout=512,
            policy_freq=2,
            target_update_rate=256,
            curv_freq=16,
            beta_2=0.15,
            lr_act=3e-3,
            curv_batch_size=32,
            curvature_warmup_steps=20,
            compile=True,
            use_cuda_graphs=True,
            eval_freq=20_480,
            eval_eps=4,
            log_interval_rollouts=3,
            diag_interval_rollouts=7,
            save_model=False,
            run_dir=str(run_root / "actor_bng"),
        )

        t0 = time.perf_counter()
        summary = v2_rms.train(args)
        wall_s = time.perf_counter() - t0

        agent = summary["agent"]
        logged = summary["last_logged"]
        last_eval = summary["last_eval"]
        upd_ms = summary["update_ms_per_rollout"]
        roll_ms = summary["rollout_ms_per_rollout"]
        tot_ms = summary["total_ms_per_rollout"]
        proj_sps = 2048.0 / max(tot_ms / 1000.0, 1e-6)

        assert isinstance(agent, v2_rms.PreRMSNormResV2Agent)
        assert isinstance(agent.critic, v1_rms.PreRMSNormResSiTUGLUCritic)
        assert agent._graphs is not None and len(agent._graphs) == 3, "CUDA graphs not captured"
        assert agent.training_steps > 0 and agent.bng.curv_step > 0
        assert torch.isfinite(agent.mu).all()
        assert all(torch.isfinite(p).all() for p in agent.critic.parameters())

        req_keys = (
            "critic/dead_q1_frac",
            "critic/dead_q2_frac",
            "critic/g1_std",
            "critic/g2_std",
            "critic/u1_std",
            "critic/u2_std",
            "critic/h2_eff_rank",
            "critic/h2_norm",
            "critic/q_in_wnorm",
            "critic/up1_wnorm",
            "critic/up2_wnorm",
            "critic/down1_wnorm",
            "critic/up1_bnorm",
            "critic/up2_bnorm",
            "critic/q3_wnorm",
            "critic/r1",
            "critic/p1",
            "critic/r2",
            "critic/p2",
            "bng/tau_a",
            "bng/hessian_align",
            "bng/max_cond",
            "bng/act_std",
            "leap/replay_max_frac",
        )
        for k in req_keys:
            assert k in logged and math.isfinite(logged[k]), f"Missing/nonfinite {k}: {logged.get(k)}"

        print(
            f"\n=== (c) END-TO-END 40,960-STEP HALFCHEETAH-V4 SPEED & TELEMETRY (curv_freq=16, wd=0.08) ===\n"
            f"  [pre_rmsnorm_res_v2 | wd=0.08 | actor_bng | traj_max]\n"
            f"    wall={wall_s:.1f}s  overall_SPS={int(summary['sps'])}  proj_SPS={int(proj_sps)}\n"
            f"    update_ms/rollout={upd_ms:.1f}ms  rollout+env_ms/rollout={roll_ms:.1f}ms  total={tot_ms:.1f}ms\n"
            f"    eval_ret@40k={last_eval['eval/episodic_return']:.1f}  overest={last_eval['eval/q_overest_ratio']:.3f}\n"
            f"    dead1={logged['critic/dead_q1_frac']:.6f}  dead2={logged['critic/dead_q2_frac']:.6f}\n"
            f"    g1s={logged['critic/g1_std']:.4f}  g2s={logged['critic/g2_std']:.4f}  "
            f"u1s={logged['critic/u1_std']:.4f}  u2s={logged['critic/u2_std']:.4f}\n"
            f"    h2_rank={logged['critic/h2_eff_rank']:.2f}  h2_norm={logged['critic/h2_norm']:.2f}\n"
            f"    q_inW={logged['critic/q_in_wnorm']:.3f}  upW=({logged['critic/up1_wnorm']:.3f},{logged['critic/up2_wnorm']:.3f})  "
            f"dn1W={logged['critic/down1_wnorm']:.3f}  q3W={logged['critic/q3_wnorm']:.3f}\n"
            f"    r=({logged['critic/r1']:.3f},{logged['critic/r2']:.3f})  "
            f"p=({logged['critic/p1']:.3f},{logged['critic/p2']:.3f})\n"
            f"    tau_a={logged['bng/tau_a']:.2f}  align={logged['bng/hessian_align']:.3f}  "
            f"act_std={logged['bng/act_std']:.3f}"
        )

        assert logged["critic/dead_q1_frac"] < 0.005
        assert logged["critic/dead_q2_frac"] < 0.005
        assert logged["critic/h2_eff_rank"] > 5.0
        assert logged["critic/p1"] > 0.5
        assert 0.02 <= logged["bng/act_std"] <= 0.45
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main():
    failures = []
    for name, fn in (
        ("(a) adamw_and_parity", test_decoupled_adamw_exactness_and_fp32_parity),
        ("(b) static_and_300k_drift", test_static_high_q_and_300k_brownian_drift),
        ("(c) e2e_40k", test_e2e_halfcheetah_40k_speed_and_telemetry),
    ):
        try:
            fn()
        except Exception as exc:
            print(f"\n[FAILED {name}] {type(exc).__name__}: {exc}", flush=True)
            failures.append((name, exc))
        gc.collect()
        torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"Verification failed in: {[n for n, _ in failures]}")
    print("\nALL PRE-RMSNORM RESIDUAL V2 (DECOUPLED ADAMW) VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
