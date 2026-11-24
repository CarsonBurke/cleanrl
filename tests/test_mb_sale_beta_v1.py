"""Unit tests for MB-SALE-Beta v1 (Retrace indexing/boundaries, host/GPU parity, REDQ M=4, MPO, CUDA-graph capture)."""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    Agent,
    Args,
    HostWideBetaActor,
    MultiBatchTrainer,
    MultiBatchTrajectoryRing,
    beta_concentrations_bounded_host,
    beta_shapes_bounded,
    exact_beta_kl_per_state,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _dummy_fields(T, E, state_dim, act_dim, device, rew_val=1.0):
    nat = torch.rand(T, E, act_dim, device=device).clamp(0.05, 0.95)
    return {
        "raw_observations": torch.randn(T, E, state_dim, device=device),
        "raw_next": torch.randn(T, E, state_dim, device=device),
        "native_actions": nat,
        "raw_rewards": torch.full((T, E, 1), rew_val, device=device),
        "env_ids": torch.arange(E, device=device, dtype=torch.float32).view(1, E, 1).expand(T, E, 1).contiguous(),
        "behavior_alpha": torch.full((T, E, act_dim), 2.0, device=device),
        "behavior_beta": torch.full((T, E, act_dim), 2.0, device=device),
    }


def test_host_gpu_actor_and_bounded_beta_parity():
    """Verify HostWideBetaActor + beta_concentrations_bounded_host match GPU Agent.policy to <1e-5 KL."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = validate_args(Args(num_envs=16, num_steps=16, conc_max=200.0, compile=False))
    agent = Agent(_DummyEnv(), args).to(device)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.2 * torch.randn_like(p))
        agent.actor.policy[-1].bias[6:].fill_(150.0)  # saturate conc_max
    host = HostWideBetaActor(agent.actor, agent.fixed_encoder, 16)
    obs_np = np.random.default_rng(0).standard_normal((16, 17)).astype(np.float32)
    h_logits = host(obs_np)
    ha, hb = beta_concentrations_bounded_host(h_logits, agent.nu_max)
    with torch.no_grad():
        ga, gb = agent.policy(torch.as_tensor(obs_np, device=device))
    assert float((ga + gb).max()) <= args.conc_max + 1e-4
    assert float(ga.min()) > 1.0 and float(gb.min()) > 1.0
    kl = float(exact_beta_kl_per_state(torch.as_tensor(ha, device=device), torch.as_tensor(hb, device=device), ga, gb).mean())
    assert kl < 1e-5, f"host/GPU mismatch KL={kl}"


def test_retrace_exact_boundary_and_offpolicy_cutoff():
    """Verify Retrace(lambda) cuts cleanly at done=term|trunc while preserving truncation bootstrap and exact c_{t+1} indexing."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    T, E = 8, 4
    args = validate_args(
        Args(
            num_envs=E,
            num_steps=T,
            history_span=2,
            critic_updates_per_rollout=16,
            critic_graph_block_size=16,
            retrace_lambda=0.5,
            gamma=0.9,
            target_range=False,
            compile=False,
        )
    )
    agent = Agent(_DummyEnv(), args).to(device)
    # Zero critic -> Q_beh = 0, V_next = 0 -> R_t is exact discounted sum of rewards with c_{t+1} weights!
    with torch.no_grad():
        for p in agent.critic_target.parameters():
            p.zero_()
    buf = MultiBatchTrajectoryRing(2, T, E, 0.96, 17, 6, device)
    trainer = MultiBatchTrainer(agent, buf, args, device)
    fields = _dummy_fields(T, E, 17, 6, device, rew_val=1.0)
    # Make behavior == target policy so rho == 1 -> c_t == 0.5 everywhere!
    with torch.no_grad():
        obs_flat = fields["raw_observations"].reshape(T * E, 17)
        a_t, b_t = agent.policy_target(obs_flat)
        fields["behavior_alpha"].copy_(a_t.view(T, E, 6))
        fields["behavior_beta"].copy_(b_t.view(T, E, 6))
    term = torch.zeros(T, E, device=device)
    trunc = torch.zeros(T, E, device=device)
    trunc[3, 0] = 1.0  # cut trajectory for env 0 at t=3!
    buf.add(fields, term, trunc)
    trainer.refresh_retrace_targets()
    R = trainer.cached_targets[: T * E].view(T, E)
    # At t=3 for env 0: done[3]=1 -> R[3,0] MUST equal r[3,0] = 1.0 (no future reward leaks across truncation!)
    assert abs(float(R[3, 0]) - 1.0) < 1e-5
    # At t=2 for env 0: R[2,0] = 1 + 0.9 * 0.5 * 1.0 = 1.45
    assert abs(float(R[2, 0]) - 1.45) < 1e-5
    # At t=T-1=7 for env 1: R[7,1] = 1.0; t=6: 1 + 0.45 = 1.45; t=5: 1 + 0.45 * 1.45 = 1.6525
    assert abs(float(R[5, 1]) - 1.6525) < 1e-5

    # Non-zero constant critic (Q1=5, Q2=15 -> min=5, mean=10) MUST telescope with ZERO phantom bias at lambda=1!
    with torch.no_grad():
        agent.critic_target.q3.bias.data[0].fill_(5.0)
        agent.critic_target.q3.bias.data[1].fill_(15.0)
    args2 = validate_args(
        Args(num_envs=E, num_steps=T, history_span=2, critic_updates_per_rollout=16, critic_graph_block_size=16,
             retrace_lambda=1.0, gamma=0.9, target_range=False, compile=False)
    )
    trainer2 = MultiBatchTrainer(agent, buf, args2, device)
    term2 = torch.zeros(T, E, device=device)
    trunc2 = torch.zeros(T, E, device=device)
    term2[2, 1] = 1.0   # terminal at t=2: NO bootstrap! R[2,1] = 1.0
    trunc2[2, 2] = 1.0  # truncation at t=2: KEEP bootstrap! R[2,2] = 1.0 + 0.9 * 5.0 = 5.5
    buf2 = MultiBatchTrajectoryRing(2, T, E, 0.96, 17, 6, device)
    buf2.add(fields, term2, trunc2)
    trainer2.buffer = buf2
    trainer2.refresh_retrace_targets()
    R2 = trainer2.cached_targets[: T * E].view(T, E)
    assert abs(float(R2[2, 1]) - 1.0) < 1e-4, f"terminal leaked bootstrap: {R2[2,1]}"
    assert abs(float(R2[2, 2]) - 5.5) < 1e-4, f"truncation dropped bootstrap: {R2[2,2]}"
    # On-policy lambda=1 telescoping at t=1 env 1 (followed by term at t=2): R[1,1] = r1 + gamma * R[2,1] = 1 + 0.9*1 = 1.9!
    assert abs(float(R2[1, 1]) - 1.9) < 1e-4, f"Retrace did not telescope cleanly: {R2[1,1]}"
    # Off-policy rho << 1 cutoff: make beh_logprob huge so rho -> exp(-10) -> c ~ 0 -> R_t == td0 = 1 + 0.9*5 = 5.5!
    buf2.beh_logprob.fill_(100.0)
    trainer2.refresh_retrace_targets()
    R_off = trainer2.cached_targets[: T * E].view(T, E)
    assert abs(float(R_off[1, 1]) - 5.5) < 1e-3, f"off-policy cutoff failed: {R_off[1,1]}"


def test_compiled_cuda_graph_train_rollout_m2_mpo_and_redq4():
    """End-to-end compiled CUDA graph check at real T=128 for M=2+MPO and M=4 REDQ+Retrace + ring growth & GAE."""
    device = torch.device("cuda")
    gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)
    _, ret = gae_fn(
        torch.ones(128, 16, device=device),
        torch.zeros(128, 16, device=device),
        torch.zeros(128, 16, device=device),
        torch.zeros(128, 16, device=device),
        torch.zeros(128, 16, device=device),
        0.99,
        0.95,
    )
    assert ret.shape == (128, 16)

    for cfg in (
        dict(num_critics=2, retrace_lambda=0.55, mpo_coef=0.25, gamma=0.99),
        dict(num_critics=4, retrace_lambda=0.55, mpo_coef=0.0, gamma=0.995),
    ):
        torch.manual_seed(2)
        args = validate_args(
            Args(
                num_envs=16,
                num_steps=128,
                history_span=3,
                critic_updates_per_rollout=32,
                critic_batch_size=64,
                actor_batch_size=64,
                critic_graph_block_size=16,
                policy_freq=2,
                compile=True,
                **cfg,
            )
        )
        agent = Agent(_DummyEnv(), args).to(device)
        buf = MultiBatchTrajectoryRing(3, 128, 16, 0.96, 17, 6, device)
        trainer = MultiBatchTrainer(agent, buf, args, device)
        for _ in range(2):
            f = _dummy_fields(128, 16, 17, 6, device)
            buf.add(f, torch.zeros(128, 16, device=device), torch.zeros(128, 16, device=device))
        w_before = [p.detach().clone() for p in agent.actor.parameters()]
        m1 = trainer.train_rollout()
        # Add 2 more slots after capture to verify buffer.last growth AND ring wraparound inside captured graph!
        for _ in range(2):
            f = _dummy_fields(128, 16, 17, 6, device)
            buf.add(f, torch.zeros(128, 16, device=device), torch.zeros(128, 16, device=device))
        m2 = trainer.train_rollout()
        assert torch.isfinite(m1).all() and torch.isfinite(m2).all()
        assert trainer.updates == 64 and trainer.actor_updates == 32
        delta = max((p - b).abs().max().item() for p, b in zip(agent.actor.parameters(), w_before))
        assert delta > 1e-5, f"actor did not update for cfg={cfg}"
