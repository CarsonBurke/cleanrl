"""Brutal high-concentration (conc~500) numerical contract tests for fast_v2."""
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v2 import (
    Args,
    FastAgent,
    FastPolyakActorTrainerV2,
    _base_validate_args,
    _tanh_product_splitk_safe,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent as BaseAgent,
    actor_concentrations,
    beta_fisher_product,
    make_training_env,
    split_actor,
)


def main():
    device = torch.device("cuda")
    args = _base_validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, total_timesteps=8000000, compile=False,
    ))
    envs = make_training_env(args, "test_v2_highconc")
    torch.manual_seed(1)
    base_agent = BaseAgent(envs, args).to(device)
    torch.manual_seed(1)
    fast_agent = FastAgent(envs, args).to(device)
    envs.close()

    # Extreme concentration: ~500 (precision logit = 250 -> 2*softplus(250) = 500!)
    with torch.no_grad():
        for a in (base_agent, fast_agent):
            torch.manual_seed(42)
            a.actor.head.weight.normal_(0, 0.1)
            a.actor.head.bias[:6].normal_(0, 0.5)
            a.actor.head.bias[6:].fill_(250.0)

    N = args.batch_size
    obs = torch.randn(N, base_agent.state_dim, device=device)
    nat = torch.full((N, base_agent.action_dim), 0.5, device=device)
    lp = torch.zeros(N, device=device)
    with torch.no_grad():
        oa, ob = fast_agent.policy(obs)
        print(f"Test mean concentration = {(oa + ob).mean().item():.1f}")

    actor = FastPolyakActorTrainerV2(fast_agent, args, device)
    actor.load_rollout(obs, nat, lp, obs)
    actor.capture()

    # 1. Compare _tanh_product_splitk_safe against EXACT FP64 AD beta_fisher_product at conc=500!
    weights = tuple(p.detach().clone() for p in base_agent.actor.parameters())
    zs = base_agent.actor_encoder.zs(obs)
    a64, b64 = (x.double() for x in base_agent.policy(obs, zs))
    common = -torch.polygamma(1, a64 + b64)
    aa, bb = torch.polygamma(1, a64) + common, torch.polygamma(1, b64) + common

    # Test A: Pure precision-head tangent vector (where v1=v2=v3_mode=0, ONLY v3_prec nonzero!)
    v_prec = torch.zeros(actor.size, device=device, dtype=torch.float64)
    parts = split_actor(v_prec, weights)
    parts[4][6:].normal_()
    parts[5][6:].normal_()
    ref_prec = beta_fisher_product(lambda w: actor_concentrations(base_agent.actor, w, obs, zs), weights, aa, bb, common, v_prec)
    fast_prec = _tanh_product_splitk_safe(
        actor.base_weights, actor.base_weights_fv,
        actor.obs_c, actor.joint_c, actor.hidden_f32_c, actor.stem_jac_c, actor.trunk_jac_f32,
        actor.xx_f32, actor.yy_f32, actor.xy_f32, v_prec,
    )
    err_prec = (fast_prec - ref_prec).norm().item() / ref_prec.norm().item()
    # Check specifically the precision-head output slice!
    ref_p_head = split_actor(ref_prec, weights)[4][6:]
    fast_p_head = split_actor(fast_prec, weights)[4][6:]
    err_prec_head = (fast_p_head - ref_p_head).norm().item() / ref_p_head.norm().item()
    print(f"[conc=500] pure-precision-tangent: full_err={err_prec:.2e}, prec_head_err={err_prec_head:.2e}")
    assert err_prec < 1e-3, f"pure-precision full err {err_prec}"
    assert err_prec_head < 1e-5, f"pure-precision head err {err_prec_head}"

    # Test B: Full random vector (mixed mode + precision!)
    v_all = torch.randn(actor.size, device=device, dtype=torch.float64)
    ref_all = beta_fisher_product(lambda w: actor_concentrations(base_agent.actor, w, obs, zs), weights, aa, bb, common, v_all)
    fast_all = _tanh_product_splitk_safe(
        actor.base_weights, actor.base_weights_fv,
        actor.obs_c, actor.joint_c, actor.hidden_f32_c, actor.stem_jac_c, actor.trunk_jac_f32,
        actor.xx_f32, actor.yy_f32, actor.xy_f32, v_all,
    )
    err_all = (fast_all - ref_all).norm().item() / ref_all.norm().item()
    ref_a_phead = split_actor(ref_all, weights)[4][6:]
    fast_a_phead = split_actor(fast_all, weights)[4][6:]
    err_all_phead = (fast_a_phead - ref_a_phead).norm().item() / ref_a_phead.norm().item()
    print(f"[conc=500] full-random-tangent:    full_err={err_all:.2e}, prec_head_err={err_all_phead:.2e}")
    assert err_all < 1e-3, f"full err {err_all}"
    assert err_all_phead < 2e-3, f"full prec_head err {err_all_phead}"

    # Test C: End-to-end train_rollout with zero-sync GPU bisection!
    acc = actor.train_rollout(obs, nat, lp, critic_observations=obs, old_alpha=oa, old_beta=ob, encoder_version=1, skip_distill=False)
    print(f"[conc=500] train_rollout: acc={acc}, report={actor.last_report}")
    assert actor.last_report["cg_true_relative_residual"] < 0.05
    print("ALL HIGH-CONCENTRATION (conc=500) CONTRACTS PASSED!")


if __name__ == "__main__":
    main()
