"""Numerical contract tests for cleanrl/ppo_continuous_action_q_sale_delight_fast_v1.py."""
import numpy as np
import torch

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import (
    Args,
    FastAgent,
    FastPolyakActorTrainer,
    FastRankOptionCriticTrainer,
    PackedTwinCritic,
    eval_twins_from_terms,
    precompute_critic_state_terms,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    ActorQView,
    Agent as BaseAgent,
    actor_concentrations,
    beta_fisher_product,
    beta_kl_descent,
    exact_beta_kl,
    flat_actor,
    make_training_env,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import validate_args
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor


def _make_pair(device):
    args = validate_args(Args(
        env_id="HalfCheetah-v4", num_envs=16, num_steps=1024,
        total_timesteps=8000000, seed=1, compile=False,
    ))
    envs = make_training_env(args, "test_fast_v1")
    torch.manual_seed(1)
    base_agent = BaseAgent(envs, args).to(device)
    torch.manual_seed(1)
    fast_agent = FastAgent(envs, args).to(device)
    envs.close()
    # Non-zero head weights so Fisher / KL / gradients are non-trivial
    with torch.no_grad():
        for a in (base_agent, fast_agent):
            torch.manual_seed(42)
            a.actor.head.weight.normal_(0, 0.1)
            a.actor.head.bias[:6].normal_(0, 0.4)
            a.actor.head.bias[6:].fill_(5.0)
    return args, base_agent, fast_agent


def test_packed_critic_and_precomputed_terms():
    device = torch.device("cuda")
    args, base_agent, fast_agent = _make_pair(device)
    B = 256
    obs = torch.randn(B, base_agent.state_dim, device=device)
    act = torch.randn(B, base_agent.action_dim, device=device).clamp(-1, 1)
    zs = base_agent.fixed_encoder.zs(obs)
    zsa = base_agent.fixed_encoder.zsa(zs, act)

    # 1. PackedTwinCritic FP32 matches BaseAgent.critic to machine precision
    q_ref = base_agent.critic(obs, act, zsa, zs)
    q_packed_f32 = fast_agent.critic.forward_packed(torch.cat((obs, act), -1), torch.cat((zsa, zs), -1), use_bf16=False)
    err_f32 = (q_packed_f32 - q_ref).abs().max().item()
    assert err_f32 < 1e-5, f"PackedTwinCritic FP32 max err {err_f32}"

    # 2. Precomputed state terms + eval_twins_from_terms matches ActorQView for BOTH values AND action gradients!
    q_view = ActorQView(base_agent)
    act_ref = act.detach().clone().requires_grad_(True)
    act_fast = act.detach().clone().requires_grad_(True)
    val_ref = q_view(obs, act_ref)
    grad_ref = torch.autograd.grad(val_ref.mean(), act_ref)[0]

    _, zsa1_b, q0_s, q1_zs = precompute_critic_state_terms(
        fast_agent.fixed_encoder, fast_agent.critic, obs, dtype=torch.float32
    )
    val_fast = eval_twins_from_terms(
        fast_agent.fixed_encoder, fast_agent.critic, act_fast, zsa1_b, q0_s, q1_zs,
        state_dim=fast_agent.state_dim, zs_dim=args.zs_dim, dtype=torch.float32,
    )
    grad_fast = torch.autograd.grad(val_fast.mean(), act_fast)[0]
    val_err = (val_fast - val_ref).abs().max().item()
    grad_rel = (grad_fast - grad_ref).norm().item() / grad_ref.norm().item()
    assert val_err < 1e-5, f"Precomputed Q value max err {val_err}"
    assert grad_rel < 1e-5, f"Precomputed dQ/da rel err {grad_rel}"

    # Also check BF16 relative gradient accuracy
    _, zsa1_bf, q0_bf, q1_bf = precompute_critic_state_terms(
        fast_agent.fixed_encoder, fast_agent.critic, obs, dtype=torch.bfloat16
    )
    act_bf = act.detach().clone().requires_grad_(True)
    val_bf = eval_twins_from_terms(
        fast_agent.fixed_encoder, fast_agent.critic, act_bf, zsa1_bf, q0_bf, q1_bf,
        state_dim=fast_agent.state_dim, zs_dim=args.zs_dim, dtype=torch.bfloat16,
    )
    grad_bf = torch.autograd.grad(val_bf.mean(), act_bf)[0]
    cos_bf = torch.nn.functional.cosine_similarity(grad_bf.flatten(), grad_ref.flatten(), dim=0).item()
    assert cos_bf > 0.999, f"BF16 dQ/da cosine sim too low: {cos_bf}"
    print(f"[PASS] packed_critic & precomputed_terms: val_err={val_err:.2e}, grad_rel={grad_rel:.2e}, bf16_cos={cos_bf:.6f}")


def test_actor_fisher_pcg_kl():
    device = torch.device("cuda")
    args, base_agent, fast_agent = _make_pair(device)
    N = args.batch_size
    obs = torch.randn(N, base_agent.state_dim, device=device)
    native = torch.full((N, base_agent.action_dim), 0.5, device=device)
    old_lp = torch.zeros(N, device=device)

    actor_trainer = FastPolyakActorTrainer(fast_agent, args, device)
    actor_trainer.load_rollout(obs, native, old_lp, obs)
    actor_trainer.capture()

    # 1. Compare fast_fv_fn (FP16) & exact_fv_fn (FP32) vs AD beta_fisher_product
    weights = tuple(p.detach().clone() for p in base_agent.actor.parameters())
    zs = base_agent.actor_encoder.zs(obs)
    a64, b64 = (x.double() for x in base_agent.policy(obs, zs))
    common = -torch.polygamma(1, a64 + b64)
    aa, bb = torch.polygamma(1, a64) + common, torch.polygamma(1, b64) + common
    v = torch.randn(actor_trainer.size, device=device, dtype=torch.float64)
    ref_fv = beta_fisher_product(lambda w: actor_concentrations(base_agent.actor, w, obs, zs), weights, aa, bb, common, v)
    fast_fv = actor_trainer.fast_fv_fn(v)
    exact_fv = actor_trainer.exact_fv_fn(v)
    err_fp16 = (fast_fv - ref_fv).norm().item() / ref_fv.norm().item()
    err_fp32 = (exact_fv - ref_fv).norm().item() / ref_fv.norm().item()
    assert err_fp16 < 2e-3, f"FP16 Fv rel err {err_fp16}"
    assert err_fp32 < 1e-5, f"FP32 Fv rel err {err_fp32}"

    # 2. Compare _kl_descent vs beta_kl_descent
    old_a = a64.float() * 1.1
    old_b = b64.float() * 0.95
    ref_kld = beta_kl_descent(lambda w: actor_concentrations(base_agent.actor, w, obs, zs), weights, a64, b64, old_a, old_b)
    fast_kld = actor_trainer._kl_descent(old_a, old_b)
    err_kld = (fast_kld - ref_kld).norm().item() / ref_kld.norm().item()
    assert err_kld < 1e-5, f"kl_descent rel err {err_kld}"

    # 3. Compare fast_kl_fn vs exact_beta_kl
    actor_trainer._set_kl_reference(old_a, old_b)
    ref_kl = exact_beta_kl(old_a, old_b, a64.float(), b64.float()).item()
    fast_kl = actor_trainer.fast_kl_fn(a64.float(), b64.float()).item()
    assert abs(fast_kl - ref_kl) < 1e-10, f"fast_kl err {abs(fast_kl - ref_kl)}"

    # 4. Verify exact Kronecker K-FAC PCG solves (F + damp I) x = g tightly on a realistic policy gradient!
    x, fx, rel = actor_trainer.solve(fast_kld, iterations=48)
    assert float(rel) < 0.02, f"PCG residual on realistic gradient too high: {float(rel)}"
    print(f"[PASS] actor_fisher_pcg_kl: fp16_fv={err_fp16:.2e}, fp32_fv={err_fp32:.2e}, kld={err_kld:.2e}, kl_diff={abs(fast_kl-ref_kl):.2e}, pcg_res={float(rel):.3e} in {int(actor_trainer.cg_count)} iters")


def test_host_actor_parity():
    device = torch.device("cuda")
    args, base_agent, fast_agent = _make_pair(device)
    obs = np.random.randn(16, base_agent.state_dim).astype(np.float32)
    low, high = fast_agent.action_low.cpu().numpy(), fast_agent.action_high.cpu().numpy()
    host = FastZsHostActor(fast_agent.actor, fast_agent.actor_encoder, 16, low, high, beta_head=args.beta_head, seed=1)
    with torch.no_grad():
        pt_a, pt_b = fast_agent.policy(torch.from_numpy(obs).to(device))
    nat, act, ha, hb = host.act(obs)
    err_a = np.max(np.abs(ha - pt_a.cpu().numpy()))
    err_b = np.max(np.abs(hb - pt_b.cpu().numpy()))
    assert err_a < 1e-4 and err_b < 1e-4, f"host actor err a={err_a}, b={err_b}"
    assert np.all(np.isfinite(act)) and np.all(act >= low) and np.all(act <= high)
    print(f"[PASS] host_actor_parity: max_err_a={err_a:.2e}, max_err_b={err_b:.2e}")


if __name__ == "__main__":
    test_packed_critic_and_precomputed_terms()
    test_actor_fisher_pcg_kl()
    test_host_actor_parity()
    print("ALL NUMERICAL CONTRACTS PASSED!")
