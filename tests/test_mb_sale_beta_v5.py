import pytest
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import MultiBatchTrajectoryRing, make_training_env
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v5 import Args, V5Agent, V5MultiBatchTrainer, validate_args
from cleanrl.shared.runtime import configure_runtime


def _make_batch(T, E, s_dim, a_dim, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    obs = torch.randn((T, E, s_dim), generator=g, device=device)
    nxt = torch.empty_like(obs)
    nxt[:-1] = obs[1:]
    nxt[-1] = torch.randn((E, s_dim), generator=g, device=device)
    term = torch.zeros((T, E), device=device)
    trunc = torch.zeros((T, E), device=device)
    trunc[min(21, T - 2), 2] = 1.0
    nxt[min(21, T - 2), 2] = torch.randn((s_dim,), generator=g, device=device) * 4.0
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
def test_v5_all_four_arms_compiled_and_nonlocal_mode_only():
    configure_runtime(cudnn_deterministic=True, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda")

    configs = [
        dict(num_steps=64, history_span=4, target_kl=0.08, nu_target_end=400.0, conc_max=800.0),
        dict(num_steps=128, history_span=4, encoder_horizon=5, target_kl=0.08),
        dict(num_steps=128, history_span=4, nonlocal_candidates=8, explorer_envs=4, target_kl=0.08),
        dict(num_steps=128, history_span=4, gamma=0.997, huber_delta=3.0, target_kl=0.08, nu_target_end=400.0, conc_max=800.0),
    ]
    for i, kw in enumerate(configs):
        args = validate_args(Args(compile=True, critic_updates_per_rollout=32, critic_graph_block_size=16, **kw))
        envs = make_training_env(args, f"test_v5_{i}")
        try:
            agent = V5Agent(envs, args).to(device)
            buf = MultiBatchTrajectoryRing(
                args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
            )
            trainer = V5MultiBatchTrainer(agent, buf, args, device)
            for s in range(2):
                f, tm, tr = _make_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, seed=10 * i + s)
                buf.add(f, tm, tr)
            for r in range(3):
                trainer.set_schedules(2_000_000 + r * 500_000)
                f, tm, tr = _make_batch(args.num_steps, args.num_envs, agent.state_dim, agent.action_dim, device, seed=100 * i + r)
                buf.add(f, tm, tr)
                m = trainer.train_rollout()
                assert torch.isfinite(m).all(), f"arm {i} rollout {r} nonfinite: {m}"
                if args.nonlocal_candidates > 0:
                    assert 0.0 <= m[16].item() <= 1.0 and m[17].item() >= 0.0
        finally:
            envs.close()
