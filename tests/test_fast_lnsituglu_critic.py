"""GPU parity (init + high-Q ~ 1,500, |TD| ~ 3) & CUDA-graphed speed benchmark
for ``cleanrl.leap_bng.fast_lnsituglu_critic``.
"""

from __future__ import annotations

import copy
import time

import pytest
import torch
import torch.nn.functional as F

from cleanrl.epinet_belief.epinet_belief_v2_fast import SALEEncoder, lap_huber
from cleanrl.leap_bng.critic_kfac_bng_v1 import critic_forward_jacobian as pt_critic_forward_jacobian
from cleanrl.leap_bng.fast_lnsituglu_critic import FastLNSiTUGLUCriticEngine
from cleanrl.leap_bng.td7_clean_v1 import LNSiTUGLUTwinQCritic

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() < 1e-12:
        return 1.0 if (af - bf).abs().max().item() < 1e-6 else 0.0
    return float((af @ bf) / denom)


def _make_high_q_critic(
    obs_dim: int,
    act_dim: int,
    *,
    m_dim: int = 160,
    seed: int = 0,
    high_q: bool = True,
    q3_scale: float = 15.0,
    device: torch.device,
) -> LNSiTUGLUTwinQCritic:
    torch.manual_seed(seed)
    c = LNSiTUGLUTwinQCritic(obs_dim, act_dim, zs_dim=256, hdim=256, m_dim=m_dim).to(device)
    if high_q:
        with torch.no_grad():
            # Non-trivial trained LayerNorm affines & biases + large Q ~ 1,500 readout
            for ln in (c.ln0, c.ln1, c.ln2):
                ln.weight.copy_(1.0 + 0.35 * torch.randn_like(ln.weight))
                ln.bias.copy_(0.25 * torch.randn_like(ln.bias))
            for q in (c.q0, c.q1, c.q2):
                q.bias.copy_(0.2 * torch.randn_like(q.bias))
            c.q3.weight.mul_(q3_scale)
            c.q3.bias.fill_(1500.0)
            c.q3.bias[1].fill_(1498.5)
    return c


def _make_batch(
    B: int, obs_dim: int, act_dim: int, *, seed: int = 123, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(B, obs_dim, generator=g, device=device)
    a = torch.randn(B, act_dim, generator=g, device=device).clamp(-1.0, 1.0)
    f_zs = torch.randn(B, 256, generator=g, device=device) * 0.8
    f_zsa = torch.randn(B, 256, generator=g, device=device) * 0.8
    sa_emb = torch.cat([x, a, f_zsa, f_zs], dim=-1).clamp(-65000.0, 65000.0).half().contiguous()
    return x, a, f_zsa, f_zs, sa_emb


@pytest.mark.parametrize(
    "high_q,q3_scale",
    [(False, 1.0), (True, 15.0), (True, 120.0)],
    ids=["init_q", "high_q_1500_td3", "high_q_1500_extreme_q3w"],
)
def test_critic_grad_step_and_lap_parity(high_q: bool, q3_scale: float) -> None:
    device = torch.device("cuda")
    B, S, A, M = 256, 17, 6, 160
    min_prio, lap_alpha, lr = 1.0, 0.4, 3e-4

    critic_ref = _make_high_q_critic(
        S, A, m_dim=M, seed=7 if high_q else 3, high_q=high_q, q3_scale=q3_scale, device=device
    )
    critic_fast = copy.deepcopy(critic_ref)
    w_before = {name: p.detach().clone() for name, p in critic_ref.named_parameters()}
    engine = FastLNSiTUGLUCriticEngine(critic_fast, batch_size=B, lr=lr, with_grad_buf=True)

    x, a, f_zsa, f_zs, sa_emb = _make_batch(B, S, A, seed=42, device=device)
    with torch.no_grad():
        q_init = critic_ref(x, a, f_zsa, f_zs)
        if high_q:
            assert q_init.mean().item() > 1200.0
            # Realistic |TD| ~ 3 (mix of linear and quadratic Huber regions)
            td_noise = torch.randn(B, device=device) * 2.5
            q_targ = q_init.mean(dim=1) + td_noise
        else:
            q_targ = q_init.mean(dim=1) + torch.randn(B, device=device) * 1.2

    # 1. Exact IEEE FP32 reference forward & backward
    critic_ref.zero_grad(set_to_none=True)
    q_ref = critic_ref(x, a, f_zsa, f_zs)
    td_ref = (q_ref - q_targ.unsqueeze(1)).abs()
    loss_ref = lap_huber(td_ref, min_prio)
    loss_ref.backward()

    # 2. Fused Triton grad-only parity
    pred_fast, td_fast, grad_views = engine.critic_grads_only(sa_emb, q_targ, min_priority=min_prio)
    q_mae = (pred_fast - q_ref.detach()).abs().mean().item()
    q_max = (pred_fast - q_ref.detach()).abs().max().item()
    print(f"\n[high_q={high_q}] Q_mean={q_ref.mean().item():.1f}, |TD|_mean={td_ref.mean().item():.3f}, "
          f"Q_mae={q_mae:.5f}, Q_max={q_max:.5f}")
    assert q_mae < 0.15, f"Q_mae={q_mae}"

    for name, p_ref in critic_ref.named_parameters():
        g_ref = p_ref.grad
        g_fast = grad_views[name]
        c_sim = _cos(g_ref, g_fast)
        print(f"  grad cos {name:12s}: {c_sim:.6f}")
        assert c_sim > 0.998, f"grad cos for {name} = {c_sim:.6f} <= 0.998"

    # 3. Exact Adam formula check (feed Triton grads into PyTorch Adam -> must match < 1e-6!)
    critic_adam_check = copy.deepcopy(critic_ref)
    for name, p_chk in critic_adam_check.named_parameters():
        p_chk.grad = grad_views[name].detach().clone()
    opt_chk = torch.optim.Adam(critic_adam_check.parameters(), lr=lr, fused=True)
    opt_chk.step()

    # Also compare full end-to-end 1-step FP32 PyTorch Adam vs Triton fused Adam
    opt_ref = torch.optim.Adam(critic_ref.parameters(), lr=lr, fused=True)
    opt_ref.step()

    ind = torch.randperm(4096, device=device)[:B]
    prio_ref = torch.ones(4096, device=device)
    prio_fast = torch.ones(4096, device=device)
    max_prio_ref = torch.tensor(1.0, device=device)
    max_prio_fast = torch.tensor(1.0, device=device)
    metrics_fast = torch.zeros(12, device=device)

    with torch.no_grad():
        td_max_ref = td_ref.detach().max(dim=1).values
        p_upd_ref = td_max_ref.clamp_min(min_prio).pow(lap_alpha)
        prio_ref[ind] = p_upd_ref
        torch.maximum(max_prio_ref, p_upd_ref.max(), out=max_prio_ref)

    engine.critic_step(
        sa_emb,
        q_targ,
        step_off=1,
        ind=ind,
        priority=prio_fast,
        max_priority=max_prio_fast,
        metrics=metrics_fast,
        min_priority=min_prio,
        lap_alpha=lap_alpha,
        record_metrics=True,
    )
    engine.advance_step(1)

    chk_params = dict(critic_adam_check.named_parameters())
    for name, p_ref in critic_ref.named_parameters():
        p_fast = engine.critic_opt.master_views[name]
        # Exact Adam formula parity (same grads -> bit-close FP32 update)
        adam_exact_err = (chk_params[name].detach() - p_fast).abs().max().item()
        assert adam_exact_err < 1e-6, f"Exact Adam formula err for {name} = {adam_exact_err:.2e}"
        # End-to-end FP32 vs FP16/FP32 step parity (step-1 Adam is -lr*sign(g); rare ~0-grad sign flips <= 2*lr)
        dw_ref = p_ref.detach() - w_before[name]
        dw_fast = p_fast - w_before[name]
        dw_cos = _cos(dw_ref, dw_fast)
        mae = (p_ref.detach() - p_fast).abs().mean().item()
        max_diff = (p_ref.detach() - p_fast).abs().max().item()
        assert dw_cos > 0.99, f"1-step Adam delta_w cos for {name} = {dw_cos:.6f}"
        assert mae < 1e-5, f"1-step Adam param MAE for {name} = {mae:.2e}"
        assert max_diff <= 2.02 * lr, f"1-step Adam param max_diff for {name} = {max_diff:.2e}"

    assert (prio_fast[ind] - prio_ref[ind]).abs().max().item() < 0.02
    assert abs(max_prio_fast.item() - max_prio_ref.item()) < 0.02
    assert abs(metrics_fast[1].item() - loss_ref.item()) < 0.15
    assert abs(metrics_fast[2].item() - q_ref.mean().item()) < 0.15
    assert abs(metrics_fast[3].item() - td_ref.mean().item()) < 0.15
    assert abs(metrics_fast[4].item() - (td_max_ref <= min_prio).float().mean().item()) < 0.02


def test_actor_half_b_and_reuse_state_high_q_parity() -> None:
    device = torch.device("cuda")
    B, S, A, M = 256, 17, 6, 160
    critic_ref = _make_high_q_critic(S, A, m_dim=M, seed=11, high_q=True, device=device)
    critic_fast = copy.deepcopy(critic_ref)
    torch.manual_seed(19)
    fenc = SALEEncoder(S, A, zs_dim=256, hdim=256).to(device)
    fenc.requires_grad_(False)

    engine = FastLNSiTUGLUCriticEngine(critic_fast, batch_size=B, fixed_encoder=fenc)
    x, a, f_zsa_rep, f_zs, _ = _make_batch(B, S, A, seed=77, device=device)
    a_rep = torch.randn(B, A, device=device).clamp(-1.0, 1.0)

    # Exact IEEE FP32 reference for actor Half-B
    a_leaf = a.detach().clone().requires_grad_(True)
    zsa_ref = fenc.zsa(f_zs, a_leaf)
    q_ref = critic_ref.forward_detached_weights(x, a_leaf, zsa_ref, f_zs)
    loss_ref = -q_ref.mean()
    (da_ref,) = torch.autograd.grad(loss_ref, (a_leaf,))

    # Test BOTH with precomputed zsa1_base and without (HAS_ZSA1_BASE=True & False)
    zsa1_base = F.linear(
        f_zs.clamp(-65000.0, 65000.0).half(),
        fenc.zsa1.weight[:, :256].clamp(-65000.0, 65000.0).half(),
        fenc.zsa1.bias.clamp(-65000.0, 65000.0).half(),
    ).float()

    for tag, zb in (("with_zsa1_base", zsa1_base), ("no_zsa1_base", None)):
        metrics = torch.zeros(12, device=device)
        q_fast, da_fast = engine.actor_half_b(
            x, a, f_zs, zsa1_base=zb, metrics=metrics, record_metrics=True
        )
        q_mae = (q_fast - q_ref.detach()).abs().mean().item()
        da_cos = _cos(da_ref, da_fast)
        da_rel = (da_fast - da_ref).norm().item() / da_ref.norm().item()
        print(f"\n[actor_half_b {tag}] Q_mae={q_mae:.5f}, da_cos={da_cos:.6f}, da_rel_l2={da_rel:.5f}")
        assert q_mae < 0.15, f"actor Q_mae={q_mae}"
        assert da_cos > 0.999, f"actor da_cos={da_cos}"
        assert abs(metrics[6].item() - loss_ref.item()) < 0.15

    # Test nonlocal_pull reuse-state eval
    with torch.no_grad():
        q_rep_ref = critic_ref.forward_detached_weights(x, a_rep, f_zsa_rep, f_zs)
    q_rep_fast = engine.actor_eval_q_reuse_state(a_rep, f_zsa_rep)
    q_rep_mae = (q_rep_fast - q_rep_ref).abs().mean().item()
    print(f"[actor_eval_q_reuse_state] Q_rep_mae={q_rep_mae:.5f}")
    assert q_rep_mae < 0.15


def test_precompute_target_qmin_single_and_trajmax_high_q_parity() -> None:
    device = torch.device("cuda")
    S, A, M = 17, 6, 160
    critic_tgt = _make_high_q_critic(S, A, m_dim=M, seed=23, high_q=True, device=device)
    engine = FastLNSiTUGLUCriticEngine(
        copy.deepcopy(critic_tgt), batch_size=256, critic_target=critic_tgt, max_precompute_rows=4096
    )

    for N in (256, 4096):
        g = torch.Generator(device=device).manual_seed(100 + N)
        x_next = torch.randn(N, S, generator=g, device=device)
        ft_zs = torch.randn(N, 256, generator=g, device=device) * 0.8
        a0 = torch.randn(N, A, generator=g, device=device).clamp(-1.0, 1.0)
        a1 = torch.randn(N, A, generator=g, device=device).clamp(-1.0, 1.0)
        zsa0 = torch.randn(N, 256, generator=g, device=device) * 0.8
        zsa1 = torch.randn(N, 256, generator=g, device=device) * 0.8

        with torch.no_grad():
            qmin_ref_0 = critic_tgt(x_next, a0, zsa0, ft_zs).min(dim=1, keepdim=True).values
            qmin_ref_1 = critic_tgt(x_next, a1, zsa1, ft_zs).min(dim=1, keepdim=True).values
            qmin_ref_2 = torch.stack([qmin_ref_0, qmin_ref_1], dim=0)

        # Single candidate [N, A]
        qmin_fast_1 = engine.precompute_target_qmin(x_next, a0, zsa0, ft_zs)
        mae_1 = (qmin_fast_1 - qmin_ref_0).abs().mean().item()
        print(f"\n[precompute C=1 N={N}] Q_min_mae={mae_1:.5f}")
        assert qmin_fast_1.shape == (N, 1)
        assert mae_1 < 0.15

        # Batched [2, N, A] for traj_max_backup
        a_pair = torch.stack([a0, a1], dim=0)
        zsa_pair = torch.stack([zsa0, zsa1], dim=0)
        qmin_fast_2 = engine.precompute_target_qmin(x_next, a_pair, zsa_pair, ft_zs)
        mae_2 = (qmin_fast_2 - qmin_ref_2).abs().mean().item()
        print(f"[precompute C=2 N={N}] Q_min_mae={mae_2:.5f}")
        assert qmin_fast_2.shape == (2, N, 1)
        assert mae_2 < 0.15


def test_forward_jacobian_high_q_parity_and_nonstandard_dims() -> None:
    device = torch.device("cuda")
    # Also test non-standard obs_dim=34 (perdim_fourier), act_dim=3 (Hopper), B=128
    B, S, A, M = 128, 34, 3, 160
    critic_ref = _make_high_q_critic(S, A, m_dim=M, seed=31, high_q=True, device=device)
    engine = FastLNSiTUGLUCriticEngine(copy.deepcopy(critic_ref), batch_size=B)
    x, a, f_zsa, f_zs, sa_emb = _make_batch(B, S, A, seed=91, device=device)

    with torch.no_grad():
        q_r, a_r, j_r, ln_r = pt_critic_forward_jacobian(critic_ref, x, a, f_zsa, f_zs)
    q_f, a_f, j_f, ln_f = engine.forward_jacobian(sa_emb)

    q_mae = (q_f - q_r).abs().mean().item()
    print(f"\n[forward_jacobian B={B} S={S} A={A}] Q_mae={q_mae:.5f}")
    assert q_mae < 0.15
    for idx, (ar, af) in enumerate(zip(a_r, a_f)):
        assert _cos(ar, af) > 0.999, f"a{idx} cos failed"
    for idx, (jr, jf) in enumerate(zip(j_r, j_f)):
        c_sim = _cos(jr, jf)
        print(f"  j{idx} cos: {c_sim:.6f}")
        assert c_sim > 0.999, f"j{idx} cos={c_sim}"
    for idx, ((ur, dr), (uf, df)) in enumerate(zip(ln_r, ln_f)):
        assert _cos(ur, uf) > 0.999, f"u{idx} cos failed"
        assert _cos(dr, df) > 0.999, f"d_ln{idx} cos failed"


def test_multistep_high_q_tracking() -> None:
    device = torch.device("cuda")
    B, S, A, M = 256, 17, 6, 160
    critic_ref = _make_high_q_critic(S, A, m_dim=M, seed=55, high_q=True, device=device)
    critic_fast = copy.deepcopy(critic_ref)
    opt_ref = torch.optim.Adam(critic_ref.parameters(), lr=3e-4, fused=True)
    engine = FastLNSiTUGLUCriticEngine(critic_fast, batch_size=B, lr=3e-4)

    for step in range(1, 17):
        x, a, f_zsa, f_zs, sa_emb = _make_batch(B, S, A, seed=1000 + step, device=device)
        with torch.no_grad():
            q_targ = critic_ref(x, a, f_zsa, f_zs).mean(dim=1) + torch.randn(B, device=device) * 3.0
        opt_ref.zero_grad(set_to_none=False)
        q_r = critic_ref(x, a, f_zsa, f_zs)
        lap_huber((q_r - q_targ.unsqueeze(1)).abs(), 1.0).backward()
        opt_ref.step()

        q_f, _ = engine.critic_step(sa_emb, q_targ, step_off=1)
        engine.advance_step(1)

    q_mae_final = (q_f - q_r.detach()).abs().mean().item()
    print(f"\n[16-step high-Q tracking] final Q_mae={q_mae_final:.5f}")
    assert torch.isfinite(q_f).all()
    assert q_mae_final < 0.25


def _time_cudagraph(fn, *, warmup: int = 5, iters: int = 20) -> float:
    """Capture ``fn`` on a dedicated non-default stream (matching td7_clean_v1) and return median ms."""
    torch.cuda.synchronize()
    caller = torch.cuda.current_stream()
    s = torch.cuda.Stream()
    s.wait_stream(caller)
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    s.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        fn()
    s.synchronize()
    caller.wait_stream(s)

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return times[len(times) // 2]


def test_cudagraph_head_to_head_speed_benchmark() -> None:
    """Head-to-head CUDA-graphed rollout workload: 512 critic + 256 actor Half-B + 32 precompute."""
    device = torch.device("cuda")
    B, S, A, M = 256, 17, 6, 160
    block_size = 16
    N_pre = block_size * B  # 4096 rows per block precompute; 32 blocks = 512 critic steps

    critic_pt = _make_high_q_critic(S, A, m_dim=M, seed=7, high_q=True, device=device)
    critic_tgt_pt = copy.deepcopy(critic_pt)
    critic_tgt_pt.requires_grad_(False)
    fenc_pt = SALEEncoder(S, A, zs_dim=256, hdim=256).to(device)
    fenc_pt.requires_grad_(False)
    opt_pt = torch.optim.Adam(critic_pt.parameters(), lr=3e-4, fused=True, capturable=True)

    critic_tr = copy.deepcopy(critic_pt)
    critic_tgt_tr = copy.deepcopy(critic_tgt_pt)
    engine = FastLNSiTUGLUCriticEngine(
        critic_tr,
        batch_size=B,
        lr=3e-4,
        critic_target=critic_tgt_tr,
        fixed_encoder=fenc_pt,
        max_precompute_rows=N_pre,
    )

    x, a, f_zsa, f_zs, sa_emb = _make_batch(B, S, A, seed=1, device=device)
    x_f16 = x.half().contiguous()
    fzs_f16 = f_zs.half().contiguous()
    q_targ = torch.full((B,), 1500.0, device=device)
    ind = torch.arange(B, device=device)
    prio = torch.ones(4096, device=device)
    max_prio = torch.tensor(1.0, device=device)
    metrics = torch.zeros(12, device=device)
    zsa1_base = F.linear(
        fzs_f16, fenc_pt.zsa1.weight[:, :256].half(), fenc_pt.zsa1.bias.half()
    ).float().contiguous()

    # Precompute inputs (N=4096, both C=1 and C=2 traj_max_backup)
    xn = torch.randn(N_pre, S, device=device)
    xn_f16 = xn.half().contiguous()
    ft_zs = torch.randn(N_pre, 256, device=device)
    ft_zs_f16 = ft_zs.half().contiguous()
    an_1 = torch.randn(N_pre, A, device=device).clamp(-1.0, 1.0)
    an_1_f16 = an_1.half().contiguous()
    zsa_1 = torch.randn(N_pre, 256, device=device)
    zsa_1_f16 = zsa_1.half().contiguous()
    an_2 = torch.stack([an_1, an_1], dim=0).contiguous()
    an_2_f16 = an_2.half().contiguous()
    zsa_2 = torch.stack([zsa_1, zsa_1], dim=0).contiguous()
    zsa_2_f16 = zsa_2.half().contiguous()

    # ---- Compiled PyTorch reference (matching td7_clean_v1.py compile config) ----
    def pt_critic_loss(x_, a_, fzsa_, fzs_, qt_):
        q = critic_pt(x_, a_, fzsa_, fzs_)
        td = (q - qt_.unsqueeze(1)).abs()
        return lap_huber(td, 1.0), td.detach(), q.detach().mean()

    def pt_actor_q(a_, x_, fzs_):
        zsa_ = fenc_pt.zsa(fzs_, a_)
        q_ = critic_pt.forward_detached_weights(x_, a_, zsa_, fzs_)
        return -q_.mean()

    def pt_precomp_c1(xn_, an_, zsa_, ftzs_):
        return critic_tgt_pt(xn_, an_, zsa_, ftzs_).min(dim=1, keepdim=True).values

    def pt_precomp_c2(xn_, an0_, zsa0_, an1_, zsa1_, ftzs_):
        q0 = critic_tgt_pt(xn_, an0_, zsa0_, ftzs_).min(dim=1, keepdim=True).values
        q1 = critic_tgt_pt(xn_, an1_, zsa1_, ftzs_).min(dim=1, keepdim=True).values
        return torch.maximum(q0, q1)

    pt_critic_loss_c = torch.compile(pt_critic_loss, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    pt_actor_q_c = torch.compile(pt_actor_q, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    pt_precomp_c1_c = torch.compile(pt_precomp_c1, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    pt_precomp_c2_c = torch.compile(pt_precomp_c2, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    a_leaf = a.detach().clone().requires_grad_(True)
    da_sink = torch.zeros_like(a)

    # Capture 16-step blocks (scale x32 for 512 critic / 256 actor / 32 precompute per rollout)
    def pt_crit_16():
        for _ in range(16):
            opt_pt.zero_grad(set_to_none=False)
            loss, td, qm = pt_critic_loss_c(x, a, f_zsa, f_zs, q_targ)
            loss.backward()
            opt_pt.step()
            with torch.no_grad():
                td_max = td.max(dim=1).values
                p = td_max.clamp_min(1.0).pow(0.4)
                prio[ind] = p
                torch.maximum(max_prio, p.max(), out=max_prio)

    def pt_actor_8():
        for _ in range(8):
            loss_q = pt_actor_q_c(a_leaf, x, f_zs)
            (da,) = torch.autograd.grad(loss_q, (a_leaf,))
            da_sink.copy_(da)

    def pt_pre_1_c1():
        with torch.no_grad():
            pt_precomp_c1_c(xn, an_1, zsa_1, ft_zs)

    def pt_pre_1_c2():
        with torch.no_grad():
            pt_precomp_c2_c(xn, an_1, zsa_1, an_1, zsa_1, ft_zs)

    def tr_crit_16():
        for i in range(16):
            engine.critic_step(
                sa_emb, q_targ, step_off=i + 1,
                ind=ind, priority=prio, max_priority=max_prio, metrics=metrics,
                record_metrics=(i == 15),
            )
        engine.advance_step(16)

    def tr_actor_8():
        for i in range(8):
            engine.actor_half_b(
                x_f16, a, fzs_f16, zsa1_base=zsa1_base, metrics=metrics, record_metrics=(i == 7)
            )

    def tr_pre_1_c1():
        engine.precompute_target_qmin(xn_f16, an_1_f16, zsa_1_f16, ft_zs_f16)

    def tr_pre_1_c2():
        engine.precompute_target_qmin(xn_f16, an_2_f16, zsa_2_f16, ft_zs_f16)

    pt_jac_c = torch.compile(pt_critic_forward_jacobian, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def pt_jac_16():
        with torch.no_grad():
            for _ in range(16):
                pt_jac_c(critic_pt, x, a, f_zsa, f_zs)

    def tr_jac_16():
        for _ in range(16):
            engine.forward_jacobian(sa_emb)

    pt_crit_ms = _time_cudagraph(pt_crit_16) * 32.0
    pt_act_ms = _time_cudagraph(pt_actor_8) * 32.0
    pt_pre1_ms = _time_cudagraph(pt_pre_1_c1) * 32.0
    pt_pre2_ms = _time_cudagraph(pt_pre_1_c2) * 32.0
    pt_tot1_ms = pt_crit_ms + pt_act_ms + pt_pre1_ms
    pt_tot2_ms = pt_crit_ms + pt_act_ms + pt_pre2_ms
    pt_jac_us = _time_cudagraph(pt_jac_16) * 1000.0 / 16.0

    tr_crit_ms = _time_cudagraph(tr_crit_16) * 32.0
    tr_act_ms = _time_cudagraph(tr_actor_8) * 32.0
    tr_pre1_ms = _time_cudagraph(tr_pre_1_c1) * 32.0
    tr_pre2_ms = _time_cudagraph(tr_pre_1_c2) * 32.0
    tr_tot1_ms = tr_crit_ms + tr_act_ms + tr_pre1_ms
    tr_tot2_ms = tr_crit_ms + tr_act_ms + tr_pre2_ms
    tr_jac_us = _time_cudagraph(tr_jac_16) * 1000.0 / 16.0

    crit_us_pt = pt_crit_ms * 1000.0 / 512.0
    crit_us_tr = tr_crit_ms * 1000.0 / 512.0
    act_us_pt = pt_act_ms * 1000.0 / 256.0
    act_us_tr = tr_act_ms * 1000.0 / 256.0

    # Projected SPS (2048 env steps/rollout)
    print("\n" + "=" * 78)
    print("HEAD-TO-HEAD CUDA-GRAPHED ROLLOUT BENCHMARK (512 crit + 256 actB + 32 precomp)")
    print("=" * 78)
    print(f"{'Component':28s} | {'PyTorch FP32':>14s} | {'Triton FP16/32':>14s} | {'Speedup':>8s}")
    print("-" * 78)
    print(f"{'512x Critic step':28s} | {pt_crit_ms:9.2f} ms   | {tr_crit_ms:9.2f} ms   | {pt_crit_ms / tr_crit_ms:6.2f}x")
    print(f"{'  (per critic step)':28s} | {crit_us_pt:9.1f} us   | {crit_us_tr:9.1f} us   | {crit_us_pt / crit_us_tr:6.2f}x")
    print(f"{'256x Actor Half-B':28s} | {pt_act_ms:9.2f} ms   | {tr_act_ms:9.2f} ms   | {pt_act_ms / tr_act_ms:6.2f}x")
    print(f"{'  (per actor Half-B)':28s} | {act_us_pt:9.1f} us   | {act_us_tr:9.1f} us   | {act_us_pt / act_us_tr:6.2f}x")
    print(f"{'32x Precompute (C=1, 4096)':28s} | {pt_pre1_ms:9.2f} ms   | {tr_pre1_ms:9.2f} ms   | {pt_pre1_ms / tr_pre1_ms:6.2f}x")
    print(f"{'32x Precompute (C=2, 2x4096)':28s} | {pt_pre2_ms:9.2f} ms   | {tr_pre2_ms:9.2f} ms   | {pt_pre2_ms / tr_pre2_ms:6.2f}x")
    print("-" * 78)
    print(f"{'TOTAL rollout (C=1)':28s} | {pt_tot1_ms:9.2f} ms   | {tr_tot1_ms:9.2f} ms   | {pt_tot1_ms / tr_tot1_ms:6.2f}x")
    print(f"{'TOTAL rollout (C=2 trajmax)':28s} | {pt_tot2_ms:9.2f} ms   | {tr_tot2_ms:9.2f} ms   | {pt_tot2_ms / tr_tot2_ms:6.2f}x")
    print(f"{'Bonus: forward_jacobian':28s} | {pt_jac_us:9.1f} us   | {tr_jac_us:9.1f} us   | {pt_jac_us / tr_jac_us:6.2f}x")
    print("-" * 78)
    for base_ms in (0.0, 50.0, 80.0):
        sps_pt = 2048.0 / ((pt_tot1_ms + base_ms) / 1000.0)
        sps_tr = 2048.0 / ((tr_tot1_ms + base_ms) / 1000.0)
        label = "Critic-subsystem ceiling" if base_ms == 0 else f"Projected full SPS (+{int(base_ms)}ms)"
        print(f"{label:28s} | {sps_pt:10.0f} SPS | {sps_tr:10.0f} SPS | {sps_tr / sps_pt:6.2f}x")
    print("=" * 78)

    # Print compiled Triton kernel hardware counters (registers, spills, SMEM)
    from cleanrl.leap_bng import fast_lnsituglu_critic as flc
    print("\nTRITON COMPILED KERNEL DIAGNOSTICS (n_regs / n_spills / shared_bytes):")
    for kname in (
        "_lnsituglu_crit_fwd_bwd_dx_kernel",
        "_lnsituglu_crit_dw_adam_kernel",
        "_lnsituglu_target_qmin_kernel",
        "_lnsituglu_actor_precomp_zsa_fwd_kernel",
        "_lnsituglu_actor_critic_fwd_bwd_kernel",
        "_lnsituglu_actor_zsa_bwd_kernel",
        "_lnsituglu_forward_jacobian_kernel",
    ):
        kern = getattr(flc, kname)
        cache = getattr(kern, "cache", {})
        for dev_map in cache.values():
            items = list(dev_map.values()) if isinstance(dev_map, dict) else [dev_map]
            for ck in items[:2]:
                n_regs = getattr(ck, "n_regs", "?")
                n_spills = getattr(ck, "n_spills", "?")
                smem = getattr(getattr(ck, "metadata", None), "shared", "?")
                print(f"  {kname:42s}: n_regs={n_regs}, n_spills={n_spills}, smem={smem}")
            break

    assert tr_crit_ms < pt_crit_ms * 0.5, f"Expected >2x critic speedup, got {pt_crit_ms:.2f} vs {tr_crit_ms:.2f} ms"
    assert tr_tot1_ms < pt_tot1_ms * 0.5, f"Expected >2x total speedup, got {pt_tot1_ms:.2f} vs {tr_tot1_ms:.2f} ms"
