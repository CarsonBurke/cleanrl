"""v8 speedups reproduce v7's reference math (CUDA, float32 trainers).

Each optimized piece is checked against the v7 code path it replaces:
- the analytic cached-basis Fisher product against v7's torch.func jvp/vjp product,
  including SOCP-modified metric blocks and high Beta concentration;
- the shared-SALE forward-mode action Jacobian against v7's K per-head encoder copies;
- the hoisted gradient (passes collapsed into draws, indexed rows grouped by head and
  evaluated on their own head only) against v7's captured minibatch loop, under a
  deterministic reparameterized draw so the two consume identical noise;
- a whole train_rollout (distill, SOCP solve, line search, gain check) end to end.
"""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import tyro
from torch.distributions import Beta

v7 = pytest.importorskip("cleanrl.ppo_continuous_action_qsd_bayes_trust_v7")
v8 = pytest.importorskip("cleanrl.ppo_continuous_action_qsd_bayes_trust_v8")

DEVICE = torch.device("cuda")
FLAGS = ["--num-envs", "4", "--num-steps", "256", "--no-compile",
         "--target", "ens_pess"]


def build(module, seed=0, concentration=0.0, minibatch=256):
    flags = FLAGS + ["--actor-gradient-batch-size", str(minibatch)]
    flags += ["--actor-cotangent-rows", "4096"] if module is v8 else []
    args = module.validate_args(tyro.cli(module.Args, args=flags))
    module.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
    )
    agent = module.EnsembleAgent(envs, args).to(DEVICE)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in agent.actor.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator).to(DEVICE))
        agent.actor.head.bias[6:].add_(concentration)
        agent.critic.td_ms.fill_(0.7)
        for parameter in agent.critic.parameters():
            parameter.mul_(1 + 0.1 * torch.randn(parameter.shape, generator=generator).to(DEVICE))
    trainer = module.EnsembleActorTrainer(agent, args, DEVICE)
    n = args.batch_size
    data = torch.Generator().manual_seed(seed + 1)
    obs = torch.randn(n, 17, generator=data).to(DEVICE)
    critic_obs = torch.randn(n, 17, generator=data).to(DEVICE)
    native = (0.05 + 0.9 * torch.rand(n, 6, generator=data)).to(DEVICE)
    return args, agent, trainer, obs, critic_obs, native


def prepare_rows(trainer, obs, critic_obs, native, grouped):
    """train_rollout's row preparation (v7 or v8 layout) followed by load_rollout."""
    n, heads, agent = trainer.mean_rows, trainer.heads, trainer.agent
    with torch.no_grad():
        assigned = torch.randperm(n, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(5)) % heads
        order = assigned.argsort(stable=True) if grouped else torch.arange(n, device=DEVICE)
        slot = assigned[order]
        trainer.state_z[:n].zero_()
        trainer.state_z[n:].copy_(agent.head_z[slot])
        trainer.row_weights[:n].fill_(1 / heads)
        trainer.row_weights[n:].copy_(torch.nn.functional.one_hot(slot, heads).float())
        rows_obs = torch.cat((obs, obs[order]))
        rows_native = torch.cat((native, native[order]))
        rows_critic = torch.cat((critic_obs, critic_obs[order]))
        alpha, beta = trainer.policy_statistics(rows_obs, agent.actor_encoder.zs(rows_obs))
        logprobs = (Beta(alpha, beta).log_prob(rows_native) - agent.log_action_scale).sum(-1)
        trainer.load_rollout(rows_obs, rows_native, logprobs, rows_critic)
    return order


def relative(a, b):
    return float((a - b).detach().norm() / b.detach().norm().clamp_min(1e-30))


@pytest.fixture(autouse=True)
def cuda_only():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("concentration", [0.0, 8.0, 200.0])
def test_fisher_product_matches_v7(concentration):
    _, _, reference, obs, critic_obs, native = build(v7, concentration=concentration)
    _, _, fast, *_ = build(v8, concentration=concentration)
    prepare_rows(reference, obs, critic_obs, native, grouped=True)
    prepare_rows(fast, obs, critic_obs, native, grouped=True)
    assert all(torch.equal(a, b) for a, b in zip(reference.base_weights, fast.base_weights))
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    for metric_swap in (False, True):
        if metric_swap:  # SOCP's solve writes M = F + ratio Sigma into the live blocks
            for trainer in (reference, fast):
                trainer.aa.mul_(1.7).add_(0.3)
                trainer.bb.mul_(1.2).add_(0.1)
                trainer.cross.mul_(0.5)
        for _ in range(3):
            vector = torch.randn(reference.cg_x.shape, device=DEVICE, dtype=torch.float64, generator=generator)
            expected = reference.fisher_product(vector)
            actual = fast.fisher_product(vector)
            assert relative(actual, expected) < 2e-5, (concentration, metric_swap)


def test_mean_and_indexed_action_gradients_match_v7_head_copies():
    _, agent, trainer, obs, critic_obs, native = build(v8)
    k, r = trainer.heads, 512
    actions = 2 * torch.rand(r, 6, device=DEVICE) - 1
    states = critic_obs[:r]
    with torch.enable_grad():
        per_head = actions.expand(k, -1, -1).clone().requires_grad_(True)
        q_ref = trainer._head_values(states, per_head)
        (dq_ref,) = torch.autograd.grad(q_ref.sum(), per_head)
    dq, q = trainer._mean_gradients(states, actions[None])
    assert relative(q[:, 0].T, q_ref) < 1e-6
    assert relative(dq[:, 0], dq_ref) < 1e-5
    # Indexed: head k on its own rows equals head k's column of the all-heads evaluation.
    m = r // k
    grouped_states, grouped_actions = states.view(k, m, -1), actions.view(k, 1, m, -1)
    dq_i, q_i = trainer._indexed_gradients(grouped_states, grouped_actions)
    heads = torch.arange(k, device=DEVICE)
    q_all = q_ref.view(k, m, k)[heads, :, heads]
    dq_all = dq_ref.view(k, k, m, 6)[heads, heads]
    assert relative(q_i[:, 0], q_all) < 1e-6
    assert relative(dq_i[:, 0], dq_all) < 1e-5


def test_validation_matches_v7():
    """paired_stats and expected_q_gain: same draws (same generator stream), hoisted state terms."""
    _, _, reference, obs, critic_obs, native = build(v7)
    _, _, fast, *_ = build(v8)
    prepare_rows(reference, obs, critic_obs, native, grouped=True)
    prepare_rows(fast, obs, critic_obs, native, grouped=True)
    n = fast.mean_rows
    reference.validation_twins = reference.q_twins  # v7 builds it in capture()
    with torch.no_grad():
        alpha, beta = reference.policy_statistics(reference.observations)
    old, new = (alpha[:n], beta[:n]), (alpha[:n] * 1.05, beta[:n] * 0.97)
    expected = reference.paired_stats(critic_obs, old, new, 11)
    actual = fast.paired_stats(critic_obs, old, new, 11)
    # Gains are differences of O(|Q|) values: measure float error against the Q scale.
    scale = float(fast.head_means(critic_obs, *new, 11).abs().mean())
    for key in ("gain", "twin", "ens"):
        error = float((actual[key] - expected[key]).abs().max()) / scale
        print(f"paired {key}: max error / |Q| = {error:.1e}")
        assert error < 1e-6, key
    gain_ref, sem_ref = reference.expected_q_gain(alpha, beta, alpha * 1.05, beta * 0.97, 13)
    gain, sem = fast.expected_q_gain(alpha, beta, alpha * 1.05, beta * 0.97, 13)
    print(f"expected_q_gain {float(gain):.6e} vs {float(gain_ref):.6e}, sem {float(sem):.6e} vs {float(sem_ref):.6e}")
    assert abs(float(gain) - float(gain_ref)) < 1e-6 * scale
    assert float(sem) == pytest.approx(float(sem_ref), rel=1e-3)


@pytest.fixture
def deterministic_draws(monkeypatch):
    """A smooth deterministic stand-in for Beta.rsample, so v7's per-pass draws and v8's
    collapsed draws see identical noise and the comparison isolates the restructuring."""

    def rsample(self, sample_shape=torch.Size()):
        a, b = self.concentration1, self.concentration0
        x = 0.05 + 0.9 * a / (a + b) + 0.04 * torch.sin(3 * a - b)
        return x.expand(torch.Size(sample_shape) + x.shape)

    monkeypatch.setattr(Beta, "rsample", rsample)


def run_v7_gradient(trainer):
    args = trainer.args
    for _ in range(args.actor_gradient_passes):
        for start in range(0, args.batch_size, args.minibatch_size):
            trainer.indices.copy_(torch.arange(start, start + args.minibatch_size, device=DEVICE))
            trainer._gradient_step()


def test_hoisted_gradient_matches_v7_minibatch_loop(deterministic_draws):
    _, _, reference, obs, critic_obs, native = build(v7)
    _, _, fast, *_ = build(v8)
    order = prepare_rows(reference, obs, critic_obs, native, grouped=False)
    prepare_rows(fast, obs, critic_obs, native, grouped=True)
    run_v7_gradient(reference)
    fast._accumulate_gradient()
    # float32 noise floor: the same v7 loop with half-size minibatches (only the reduction changes).
    _, _, regrouped, *_ = build(v7, minibatch=128)
    prepare_rows(regrouped, obs, critic_obs, native, grouped=False)
    run_v7_gradient(regrouped)
    floor = relative(regrouped.gradient_sum, reference.gradient_sum)
    error = relative(fast.gradient_sum, reference.gradient_sum)
    print(f"gradient relative error {error:.2e}, v7 reduction-order floor {floor:.2e}")
    assert error < max(4 * floor, 1e-6) and error < 1e-4
    assert relative(fast.metrics_history, reference.metrics_history) < 1e-5
    n = fast.mean_rows
    assert relative(fast.cotangents[:n], reference.cotangents[:n]) < 1e-5
    # v8 slot n + j holds v7 row n + order_v8[j]; compare the cotangent each row actually uses.
    assigned = torch.randperm(n, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(5)) % fast.heads
    regroup = assigned.argsort(stable=True)
    use = lambda t, w: (w.double()[..., None, None] * t).sum(1)
    expected = use(reference.cotangents[n:], reference.row_weights[n:])[regroup]
    actual = use(fast.cotangents[n:], fast.row_weights[n:])
    floor = relative(use(regrouped.cotangents[n:], regrouped.row_weights[n:])[regroup], expected)
    error = relative(actual, expected)
    print(f"indexed cotangent relative error {error:.2e}, v7 floor {floor:.2e}")
    assert error < max(4 * floor, 1e-5) and error < 1e-4
    assert torch.equal(order, torch.arange(n, device=DEVICE))


class Gate:
    def socp_parameters(self):
        return 0.3, 0.4


def test_train_rollout_end_to_end(deterministic_draws):
    results = []
    for module in (v7, v8):
        args, agent, trainer, obs, critic_obs, native = build(module)
        trainer.socp_source = Gate()
        with torch.no_grad():
            alpha, beta = agent.policy(obs)
            logp = (Beta(alpha, beta).log_prob(native) - agent.log_action_scale).sum(-1)
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        accepted = trainer.train_rollout(obs, native, logp, generator, critic_observations=critic_obs,
                                         old_alpha=alpha, old_beta=beta, encoder_version=0, skip_distill=False)
        results.append((accepted, dict(trainer.last_report), dict(trainer.socp_report),
                        torch.cat([p.detach().flatten() for p in agent.actor.parameters()])))
    (acc7, rep7, socp7, theta7), (acc8, rep8, socp8, theta8) = results
    assert acc7 == acc8
    assert socp8["socp/engaged"] == socp7["socp/engaged"] == 1.0
    assert rep7["cg_iterations"] == rep8["cg_iterations"]
    for key in ("joint_kl", "accepted_scale", "estimated_q_gain", "raw_gradient_norm"):
        assert rep8[key] == pytest.approx(rep7[key], rel=1e-3, abs=1e-7), key
    # Indexed rows differ only in order, so the update agrees to solver tolerance.
    assert relative(theta8, theta7) < 1e-4


def test_shared_input_critic_forward_matches_v7():
    """The critic's shared-input path (training, targets, diagnostics): values and parameter
    gradients against v7's expanded per-head batched GEMMs, for K heads and the 2-head target."""
    _, agent7, *_ = build(v7)
    _, agent8, *_ = build(v8)
    agent8.critic.load_state_dict(agent7.critic.state_dict())
    rows = 256
    state, action = torch.randn(rows, 17, device=DEVICE), 2 * torch.rand(rows, 6, device=DEVICE) - 1
    zsa, zs = torch.randn(rows, 256, device=DEVICE), torch.randn(rows, 256, device=DEVICE)
    for heads in (None, 2):
        grads = []
        for critic in (agent7.critic, agent8.critic):
            critic.zero_grad(set_to_none=True)
            q = critic(state, action, zsa, zs, heads=heads)
            (q.square().sum() + q.sum()).backward()
            grads.append((q.detach(), [p.grad.clone() for p in critic.parameters() if p.grad is not None]))
        (q7, g7), (q8, g8) = grads
        assert relative(q8, q7) < 1e-6
        assert len(g7) == len(g8)
        for a, b in zip(g8, g7):
            assert relative(a, b) < 1e-5
