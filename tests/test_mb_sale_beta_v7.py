import pytest
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import MultiBatchTrajectoryRing, make_training_env
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v6 import V6Agent
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v7 import (
    Args,
    V7MultiBatchTrainer,
    schedule_cosine_window,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v7_kl_anneal_and_svg_lambda_h3_compiled():
    configure_runtime(cudnn_deterministic=True, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")
    assert abs(schedule_cosine_window(1_000_000, 1_500_000, 6_000_000, 0.10, 0.02) - 0.10) < 1e-6
    assert abs(schedule_cosine_window(3_750_000, 1_500_000, 6_000_000, 0.10, 0.02) - 0.06) < 1e-6
    assert abs(schedule_cosine_window(7_000_000, 1_500_000, 6_000_000, 0.10, 0.02) - 0.02) < 1e-6

    args = validate_args(
        Args(
            compile=True,
            history_span=4,
            min_slots=2,
            critic_updates_per_rollout=32,
            critic_graph_block_size=16,
            svg_horizon=3,
            svg_lambda=0.7,
            svg_weight=0.30,
        )
    )
    envs = make_training_env(args, "test_v7")
    try:
        agent = V6Agent(envs, args).to(device)
        buf = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = V7MultiBatchTrainer(agent, buf, args, device)
        assert abs(sum(trainer.svg_horizon_weights) - 1.0) < 1e-6
        g = torch.Generator(device=device).manual_seed(5)
        for r in range(4):
            obs = torch.randn((args.num_steps, args.num_envs, agent.state_dim), generator=g, device=device)
            nxt = torch.empty_like(obs)
            nxt[:-1] = obs[1:]
            nxt[-1] = torch.randn((args.num_envs, agent.state_dim), generator=g, device=device)
            term = torch.zeros((args.num_steps, args.num_envs), device=device)
            fields = {
                "native_actions": torch.rand((args.num_steps, args.num_envs, agent.action_dim), generator=g, device=device).clamp(0.05, 0.95),
                "behavior_alpha": torch.full((args.num_steps, args.num_envs, agent.action_dim), 15.0, device=device),
                "behavior_beta": torch.full((args.num_steps, args.num_envs, agent.action_dim), 10.0, device=device),
                "raw_observations": obs,
                "raw_next": nxt,
                "raw_rewards": torch.randn((args.num_steps, args.num_envs, 1), generator=g, device=device) * 3.0 + 12.0,
                "env_ids": torch.arange(args.num_envs, device=device, dtype=torch.float32).view(1, -1, 1).expand(args.num_steps, -1, 1),
            }
            buf.add(fields, term, term)
            if buf.num_slots >= args.min_slots:
                _, _, _, _, tkl = trainer.set_schedules(1_500_000 + r * 1_500_000)
                assert abs(trainer.target_kl_buf.item() - tkl) < 1e-5
                m = trainer.train_rollout()
                assert torch.isfinite(m).all(), f"nonfinite metrics at rollout {r}: {m}"
                cos, ratio = trainer.svg_gradient_diagnostics(trainer.cached_obs[:256], trainer.cached_zs[:256])
                assert torch.isfinite(cos) and torch.isfinite(ratio)
    finally:
        envs.close()
