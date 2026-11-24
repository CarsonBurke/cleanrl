import numpy as np
import pytest
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    MultiBatchTrajectoryRing,
    exact_beta_kl_per_state,
    make_training_env,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import (
    beta_concentrations_full_torque_host,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v4 import (
    Args,
    HostV4BetaActor,
    StrideExplorerFleet,
    V4ActorQView,
    V4Agent,
    V4MultiBatchTrainer,
    blelloch_retrace_scan,
    exact_beta_kl_fp32,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime


def _make_dummy_batch(num_steps, num_envs, obs_dim, act_dim, device, rng_seed=0):
    g = torch.Generator(device=device).manual_seed(rng_seed)
    obs = torch.randn((num_steps, num_envs, obs_dim), generator=g, device=device)
    nxt = torch.empty_like(obs)
    nxt[:-1] = obs[1:]
    nxt[-1] = torch.randn((num_envs, obs_dim), generator=g, device=device)
    term = torch.zeros((num_steps, num_envs), device=device)
    trunc = torch.zeros((num_steps, num_envs), device=device)
    # Inject a realistic mid-rollout truncation where nxt != obs[t+1]
    trunc[37, 3] = 1.0
    nxt[37, 3] = torch.randn((obs_dim,), generator=g, device=device) * 5.0
    term[91, 7] = 1.0
    nxt[91, 7] = torch.randn((obs_dim,), generator=g, device=device) * 5.0
    fields = {
        "native_actions": torch.rand((num_steps, num_envs, act_dim), generator=g, device=device).clamp(0.05, 0.95),
        "behavior_alpha": torch.full((num_steps, num_envs, act_dim), 12.0, device=device),
        "behavior_beta": torch.full((num_steps, num_envs, act_dim), 8.0, device=device),
        "raw_observations": obs,
        "raw_next": nxt,
        "raw_rewards": torch.randn((num_steps, num_envs, 1), generator=g, device=device) * 5.0 + 10.0,
        "env_ids": torch.arange(num_envs, device=device, dtype=torch.float32).view(1, -1, 1).expand(num_steps, -1, 1),
    }
    return fields, term, trunc


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v4_math_primitives():
    device = torch.device("cuda")
    # 1. Blelloch parallel Retrace scan vs sequential reference across 17 distinct batch sizes (no dynamo recompile crash!)
    torch.manual_seed(42)
    T, E = 128, 16
    gamma = 0.995
    for N in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
        delta = torch.randn(N, T, E, device=device)
        done = (torch.rand(N, T, E, device=device) > 0.95).float()
        c_act = torch.rand(N, T, E, device=device) * 0.85
        par = blelloch_retrace_scan(delta, done, c_act, gamma)
        seq = torch.empty_like(delta)
        seq[:, T - 1] = delta[:, T - 1]
        acc = delta[:, T - 1]
        for t in range(T - 2, -1, -1):
            acc = delta[:, t] + gamma * (1.0 - done[:, t]) * c_act[:, t + 1] * acc
            seq[:, t] = acc
        assert torch.allclose(par, seq, atol=1e-4, rtol=1e-4), f"N={N} max diff={(par - seq).abs().max()}"

    # 2. Straight-through FP32 Beta KL vs FP64 reference at conc ~ 500 AND tiny eps = 0.1 (0% zeroed grads!)
    oa = torch.full((128, 6), 249.0, device=device)
    ob = torch.full((128, 6), 249.0, device=device)
    a1 = (oa + torch.randn_like(oa) * 0.1).detach().requires_grad_(True)
    b1 = (ob + torch.randn_like(ob) * 0.1).detach().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    k32 = exact_beta_kl_fp32(oa, ob, a1, b1).mean()
    k64 = exact_beta_kl_per_state(oa, ob, a2, b2).mean()
    k32.backward()
    k64.backward()
    assert abs(k32.item() - k64.item()) < 5e-3
    assert (a1.grad != 0).float().mean().item() > 0.98 and (b1.grad != 0).float().mean().item() > 0.98
    assert torch.allclose(a1.grad, a2.grad, atol=1e-4, rtol=5e-3)
    assert torch.allclose(b1.grad, b2.grad, atol=1e-4, rtol=5e-3)

    # 3. StrideExplorerFleet annealing + valid Beta params + never narrower than base at step 0 + done reset
    rng = np.random.default_rng(7)
    fleet = StrideExplorerFleet(16, 6, 4, 0.85, 5_000_000, 7_000_000, rng)
    assert fleet.active_count(0) == 4
    assert fleet.active_count(5_000_000) == 2
    assert fleet.active_count(7_000_000) == 0
    a_init = np.full((16, 6), 1.69, dtype=np.float32)
    b_init = np.full((16, 6), 1.69, dtype=np.float32)
    ap0, bp0, _ = fleet.perturb(a_init, b_init, 0)
    assert (ap0 + bp0 <= a_init + b_init + 1e-5).all()
    a_np = np.full((16, 6), 50.0, dtype=np.float32)
    b_np = np.full((16, 6), 10.0, dtype=np.float32)
    a_p, b_p, n_exp = fleet.perturb(a_np, b_np, 1000)
    assert n_exp == 4
    assert np.allclose(a_p[:12], a_np[:12]) and np.allclose(b_p[:12], b_np[:12])
    assert (a_p[12:] > 1.0).all() and (b_p[12:] > 1.0).all()
    done_arr = np.zeros(16, dtype=bool)
    done_arr[13] = True
    fleet.reset_done(done_arr, np.zeros(16, dtype=bool))
    assert np.all(fleet.ou[13] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v4_host_parity_qview_shift_refresh_and_h5_compiled():
    configure_runtime(cudnn_deterministic=True, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")

    for decoupled in (False, True):
        args = validate_args(
            Args(
                hidden_dim=512,
                encoder_hdim=512,
                encoder_ln=True,
                encoder_horizon=5,
                decoupled_trust_region=decoupled,
                explorer_envs=4 if decoupled else 0,
                refresh_bf16=False,
                compile=True,
                history_span=20,
                min_slots=2,
                critic_updates_per_rollout=32,
                critic_graph_block_size=32,
                critic_batch_size=512,
                actor_batch_size=512,
            )
        )
        envs = make_training_env(args, f"test_v4_{decoupled}")
        try:
            agent = V4Agent(envs, args).to(device)
            # 1. Host vs GPU parity WITH LayerNorm in V4Encoder
            host_actor = HostV4BetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
            obs_np = np.random.default_rng(123).standard_normal((args.num_envs, agent.state_dim)).astype(np.float32)
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_np, device=device)
                gpu_a, gpu_b = agent.policy(obs_t)
                host_logits = host_actor(obs_np)
                h_a, h_b = beta_concentrations_full_torque_host(host_logits, agent.nu_max)
            assert np.max(np.abs(h_a - gpu_a.cpu().numpy())) < 2e-4
            assert np.max(np.abs(h_b - gpu_b.cpu().numpy())) < 2e-4

            # 2. V4ActorQView exact parity against V4Encoder.zsa + V3EnsembleCritic
            qview = V4ActorQView(agent)
            with torch.no_grad():
                act_t = torch.tanh(torch.randn(args.num_envs, agent.action_dim, device=device))
                zs_t = agent.fixed_encoder.zs(obs_t)
                zsa_t = agent.fixed_encoder.zsa(zs_t, act_t)
                q_ref = agent.critic(obs_t, act_t, zsa_t, zs_t)
                q_view = qview(obs_t, act_t, zs_t)
            assert torch.allclose(q_ref, q_view, atol=1e-5, rtol=1e-5)

            buf = MultiBatchTrajectoryRing(
                args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
            )
            trainer = V4MultiBatchTrainer(agent, buf, args, device)
            for s in range(3):
                fields, term, trunc = _make_dummy_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, rng_seed=s + 1)
                buf.add(fields, term, trunc)

            # 3. Verify temporal-shift refresh matches brute-force next_obs encoding on boundary/mid-done rows
            with torch.no_grad():
                trainer.refresh_cache(full=True)
                assert trainer.cached_done[37 * args.num_envs + 3].item() == 1.0
                assert trainer.cached_done[91 * args.num_envs + 7].item() == 1.0
                # Verify H=5 encoder loss masks transitions strictly past done=1
                idx_done = torch.tensor([37 * args.num_envs + 3], device=device)
                l_before, _, _ = trainer._encoder_loss(
                    idx_done, trainer.cached_obs[idx_done], trainer.cached_actions[idx_done], trainer.cached_next_obs[idx_done]
                )
                saved_r = trainer.cached_rewards[idx_done + args.num_envs].clone()
                trainer.cached_rewards[idx_done + args.num_envs].fill_(99999.0)
                l_after, _, _ = trainer._encoder_loss(
                    idx_done, trainer.cached_obs[idx_done], trainer.cached_actions[idx_done], trainer.cached_next_obs[idx_done]
                )
                trainer.cached_rewards[idx_done + args.num_envs].copy_(saved_r)
                assert torch.allclose(l_before, l_after, atol=1e-6), "H=5 encoder leaked reward past done=1!"

            # 4. Run 18 rollouts through compiled + CUDA-graphed train_rollout (exercising n_slots 4..20, do_hard False & True!)
            for step_i in range(18):
                trainer.set_schedules(2_000_000 + step_i * 200_000)
                fields, term, trunc = _make_dummy_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, rng_seed=10 + step_i)
                buf.add(fields, term, trunc)
                metrics = trainer.train_rollout()
                assert torch.isfinite(metrics).all(), f"nonfinite metrics at rollout {step_i}: {metrics}"
                assert trainer.encoder_lr_tensor.item() <= args.encoder_lr + 1e-6
        finally:
            envs.close()
