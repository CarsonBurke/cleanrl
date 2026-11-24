import numpy as np
import pytest
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    make_training_env,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import beta_concentrations_full_torque_host
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v6 import Args, V6Agent, V6MultiBatchTrainer, validate_args
from cleanrl.shared.runtime import configure_runtime


def _make_batch(T, E, s_dim, a_dim, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    obs = torch.randn((T, E, s_dim), generator=g, device=device)
    nxt = torch.empty_like(obs)
    nxt[:-1] = obs[1:]
    nxt[-1] = torch.randn((E, s_dim), generator=g, device=device)
    term = torch.zeros((T, E), device=device)
    trunc = torch.zeros((T, E), device=device)
    trunc[37, 2] = 1.0
    nxt[37, 2] = torch.randn((s_dim,), generator=g, device=device) * 4.0
    term[88, 5] = 1.0
    nxt[88, 5] = torch.randn((s_dim,), generator=g, device=device) * 4.0
    fields = {
        "native_actions": torch.rand((T, E, a_dim), generator=g, device=device).clamp(0.05, 0.95),
        "behavior_alpha": torch.full((T, E, a_dim), 15.0, device=device),
        "behavior_beta": torch.full((T, E, a_dim), 10.0, device=device),
        "raw_observations": obs,
        "raw_next": nxt,
        "raw_rewards": torch.randn((T, E, 1), generator=g, device=device) * 3.0 + 12.0,
        "env_ids": torch.arange(E, device=device, dtype=torch.float32).view(1, -1, 1).expand(T, -1, 1),
    }
    return fields, term, trunc


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v6_rmsnorm_host_parity_vretrace_identity_and_svg_compiled():
    configure_runtime(cudnn_deterministic=True, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")

    configs = [
        dict(svg_horizon=1, svg_weight=0.25, encoder_hdim=256, actor_width=256, huber_delta=1.0),
        dict(svg_horizon=2, svg_weight=0.30, encoder_hdim=256, actor_width=256, huber_delta=1.0),
        dict(svg_horizon=2, svg_weight=0.30, encoder_hdim=512, actor_width=384, huber_delta=5.0, critic_grad_clip=100.0, nu_target_end=500.0, conc_max=1000.0),
    ]
    for i, kw in enumerate(configs):
        args = validate_args(
            Args(
                compile=True,
                history_span=4,
                min_slots=2,
                critic_updates_per_rollout=32,
                critic_graph_block_size=16,
                **kw,
            )
        )
        envs = make_training_env(args, f"test_v6_{i}")
        try:
            agent = V6Agent(envs, args).to(device)
            # 1. Non-vacuous HostWideBetaActor parity WITH randomized RMSNorm gains & output head!
            with torch.no_grad():
                agent.actor.policy[-1].weight.normal_(0.0, 0.2)
                agent.actor.policy[-1].bias.normal_(0.0, 0.2)
                for m in agent.actor.policy:
                    if isinstance(m, torch.nn.RMSNorm):
                        m.weight.uniform_(0.5, 1.5)
            host_actor = HostWideBetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
            assert host_actor.policy.fused is True
            obs_np = np.random.default_rng(77 + i).standard_normal((args.num_envs, agent.state_dim)).astype(np.float32)
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_np, device=device)
                ga, gb = agent.policy(obs_t)
                ha, hb = beta_concentrations_full_torque_host(host_actor(obs_np), agent.nu_max)
            assert np.allclose(ha, ga.cpu().numpy(), rtol=2e-3, atol=5e-3)
            assert np.allclose(hb, gb.cpu().numpy(), rtol=2e-3, atol=5e-3)
            # Restore clean zero-init head for training test
            with torch.no_grad():
                agent.actor.policy[-1].weight.zero_()
                agent.actor.policy[-1].bias.zero_()

            buf = MultiBatchTrajectoryRing(
                args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
            )
            trainer = V6MultiBatchTrainer(agent, buf, args, device)
            for s in range(2):
                f, tm, tr = _make_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, seed=10 * i + s)
                buf.add(f, tm, tr)

            # 2. Verify exact V_retrace algebraic identity: r_t + gamma * V_ret(s_{t+1}) == Q_ret(s_t, a_t) for non-terminal!
            with torch.no_grad():
                trainer.refresh_cache(full=True)
                n_rows = 2 * buf.batch_size
                nt = trainer.cached_not_term[:n_rows]
                lhs = trainer.cached_rewards[:n_rows] + args.gamma * nt * trainer.cached_v_targets[:n_rows]
                rhs = trainer.cached_targets[:n_rows]
                diff = (lhs - rhs).abs() * nt
                assert diff.max().item() < 2e-3, f"V_retrace identity violated: max diff={diff.max().item()}"

            # 3. Verify 3 full compiled + CUDA-graphed rollouts (including w_svg > 0 after warmup) + svg diagnostics!
            for r in range(3):
                trainer.set_schedules(500_000 + r * 500_000)
                f, tm, tr = _make_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, seed=100 * i + r)
                buf.add(f, tm, tr)
                m = trainer.train_rollout()
                assert torch.isfinite(m).all(), f"arm {i} rollout {r} nonfinite: {m}"
                cos, ratio = trainer.svg_gradient_diagnostics(
                    trainer.cached_obs[:256], trainer.cached_zs[:256]
                )
                assert torch.isfinite(cos) and torch.isfinite(ratio)
        finally:
            envs.close()
