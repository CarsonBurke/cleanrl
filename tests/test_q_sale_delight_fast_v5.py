"""Contract tests for Q-SALE delight fast v5:
1. Scale-normalized FP16-trunk / FP32-head _tanh_fv across ||p|| in [1e-12, 1e6] at conc~500 + pure precision head
2. Zero-sync GPU line search graph (backtrack + expand + 8-step bisect) vs exact Python reference
"""
import math
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import FastAgent
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v3 import _tanh_fv_fp32_exact
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v5 import (
    Args,
    FastActorV5,
    _base_validate_args,
    _tanh_fv_fp16_fp32head_scaled,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.shared.runtime import configure_runtime


def test_fast_v5_contracts():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    torch.manual_seed(1)

    args = _base_validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, exp_name="test_v5",
        total_timesteps=8000000, seed=1, env_threads=2, compile=False, rank_credit=False,
    ))
    envs = make_training_env(args, "test_v5")
    agent = FastAgent(envs, args).to(device)
    envs.close()

    actor = FastActorV5(agent, args, device)
    obs = torch.randn(args.batch_size, agent.state_dim, device=device)
    act = torch.rand(args.batch_size, agent.action_dim, device=device).clamp(0.05, 0.95)
    logp = torch.zeros(args.batch_size, device=device)
    actor.load_rollout(obs, act, logp, obs)
    with torch.no_grad():
        old_a, old_b = (x.clone() for x in actor._policy())
        actor._set_kl_reference(old_a, old_b)
        for s, p in zip(actor.rollback_weights, actor.parameters):
            s.copy_(p)

    # 1. Scale-normalized FP16-trunk / FP32-head _tanh_fv at conc~500 across scales [1e-12, 1.0, 1e6]
    actor.xx_f32.mul_(500.0)
    actor.yy_f32.mul_(0.002)
    base_vec = torch.randn(actor.size, device=device, dtype=torch.float64)
    for mag in (1e-12, 1.0, 1e6):
        vec = base_vec * mag
        ref = _tanh_fv_fp32_exact(
            actor.w3_f32, actor.stem_w_f32, actor.obs_f32_c, actor.joint_f32_c, actor.hidden_f32_c,
            actor.stem_jac_f32_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
            vec, actor.base_weights,
        )
        got = _tanh_fv_fp16_fp32head_scaled(
            actor.w3_f32, actor.stem_w_f16, actor.obs_c, actor.joint_c, actor.hidden_f32_c,
            actor.stem_jac_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
            vec, actor.base_weights,
        )
        rel = ((got - ref).norm() / ref.norm()).item()
        assert math.isfinite(rel) and rel < 2e-3, f"Scale {mag} rel_err too high: {rel}"
        print(f"[PASS] 1a. FP16-trunk/FP32-head Fv at ||p||={mag:.0e}, conc~500: rel_err={rel:.2e}")

    # Pure precision-head direction
    head_s = actor.size - (2 * actor.d * actor.w + 2 * actor.d)
    vec_p = torch.zeros_like(base_vec)
    vec_p[head_s + actor.d * actor.w : head_s + 2 * actor.d * actor.w] = torch.randn(actor.d * actor.w, device=device, dtype=torch.float64)
    ref_p = _tanh_fv_fp32_exact(
        actor.w3_f32, actor.stem_w_f32, actor.obs_f32_c, actor.joint_f32_c, actor.hidden_f32_c,
        actor.stem_jac_f32_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        vec_p, actor.base_weights,
    )
    got_p = _tanh_fv_fp16_fp32head_scaled(
        actor.w3_f32, actor.stem_w_f16, actor.obs_c, actor.joint_c, actor.hidden_f32_c,
        actor.stem_jac_c, actor.trunk_jac_f32, actor.xx_f32, actor.yy_f32, actor.xy_f32,
        vec_p, actor.base_weights,
    )
    rel_p = ((got_p - ref_p).norm() / ref_p.norm()).item()
    assert rel_p < 5e-4, f"Precision-head rel_err too high: {rel_p}"
    print(f"[PASS] 1b. Pure precision-head Fv at conc~500: rel_err={rel_p:.2e}")

    # 2. Zero-sync GPU 8-step bisection graph vs exact Python bisection
    actor.capture()
    dir_f32 = torch.randn(actor.size, device=device, dtype=torch.float32) * 0.01
    limit = 0.029
    lo_init, hi_init = 0.1, 5.0
    lo_ref, hi_ref = lo_init, hi_init
    for _ in range(args.actor_kl_refinements):
        mid = 0.5 * (lo_ref + hi_ref)
        m = actor._candidate_kl(dir_f32, mid)
        if math.isfinite(m) and m <= limit:
            lo_ref = mid
        else:
            hi_ref = mid
    actor._ls_dir.copy_(dir_f32)
    actor._ls_lo.fill_(lo_init)
    actor._ls_hi.fill_(hi_init)
    actor._ls_limit.fill_(limit)
    actor.graphs[2].replay()
    gpu_lo = float(actor._ls_lo.item())
    diff = abs(gpu_lo - lo_ref)
    assert diff < 1e-6, f"Bisect mismatch: gpu={gpu_lo} ref={lo_ref} diff={diff}"
    print(f"[PASS] 2. Zero-sync GPU 8-step bisect: gpu={gpu_lo:.6f} ref={lo_ref:.6f} diff={diff:.2e}")

    print("ALL FAST_V5 CONTRACT TESTS PASSED!")


if __name__ == "__main__":
    test_fast_v5_contracts()
