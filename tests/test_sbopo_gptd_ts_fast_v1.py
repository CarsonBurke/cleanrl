"""Update equivalence and precision boundaries for the fast GPTD trainer. Run through mlq."""
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_fast_v1 as fast
from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v4 as v4
from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v5 as v5
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("original", [v4, v5])
def test_update_gradients(bf16, original):
    configure_runtime()
    torch.manual_seed(1)
    args = fast.Args()
    agent = fast.Agent(17, 6, args).cuda()
    reference = original.Agent(17, 6, original.Args()).cuda()
    reference.load_state_dict(agent.state_dict())

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    n, m, k, z = args.critic_batch_size, args.actor_batch_size, args.belief_features, args.zeta_dim
    critic = (rand(n, 17), rand(n, 6), rand(n, 17), rand(n, 6), rand(n), rand(n).sigmoid())
    actor = (rand(m, 17), rand(m, 17), rand(m, z), rand(23, k), rand(k), rand(z, k), rand(k), 0.04)
    for name, inputs in (("critic", critic), ("actor", actor)):
        expected = getattr(original, name + "_loss")(reference, *inputs)
        if name == "actor" and original is v5:
            inputs = (*inputs[:-2], None, inputs[-1])
        actual = getattr(fast, name + "_loss")(agent, *inputs, bf16=bf16)
        assert all(x.dtype == torch.float32 and x.isfinite() for x in actual)
        if not bf16:
            torch.testing.assert_close(actual, expected)

        def gradients(model, outputs):
            if name == "actor":
                return torch.autograd.grad(outputs[0], tuple(model.actor.parameters()))
            params = (*model.encoder.parameters(), *model.critic.parameters())
            return torch.autograd.grad(outputs[0] + outputs[1], params)

        grads = gradients(agent, actual)
        assert all(g.isfinite().all() and g.count_nonzero() for g in grads)
        if not bf16:
            torch.testing.assert_close(grads, gradients(reference, expected))


def test_frozen_targets_preserve_sampling_and_adam_across_refresh():
    configure_runtime()
    torch.manual_seed(1)
    rows = 4096
    data = {name: torch.randn(rows, width, device="cuda") for name, width in (
        ("obs", 17), ("raw_obs", 17), ("next_obs", 17), ("action", 6), ("next_action", 6))}
    data.update(reward=torch.randn(rows, device="cuda"), discount=torch.full((rows,), 0.99, device="cuda"))

    def run(block_size):
        torch.manual_seed(1)
        args = fast.Args(target_refresh=16, target_block=block_size, critic_updates=32)
        agent = fast.Agent(17, 6, args).cuda()
        belief = fast.Belief(23, args, torch.device("cuda"))
        metrics = torch.zeros(7, device="cuda")
        filled = torch.tensor(float(rows // 2), device="cuda")
        graphs = fast.capture_updates(args, agent, belief, data, filled, metrics, fast.critic_loss, fast.actor_loss)
        window = fast.ReplayWindow()
        for step in range(args.critic_updates):
            graphs.replay_critic(window, step)
            if (step + 1) % args.target_refresh == 0:
                agent.refresh_targets()
                filled.fill_(rows)
        belief.proj.normal_(std=0.2)
        belief.G.normal_(std=0.02)
        belief.mu.normal_(std=0.02)
        window.replay(graphs.actor)
        torch.cuda.synchronize()
        assert metrics[4] > 0  # captured actor saw the in-place posterior update
        assert all(state["step"].item() == (1 if i == 2 else args.critic_updates)
                   for i, optimizer in enumerate(graphs.optimizers) for state in optimizer.state.values())
        return agent.state_dict(), metrics, torch.cuda.get_rng_state()

    baseline, baseline_metrics, baseline_rng = run(1)
    actual, metrics, rng = run(16)
    torch.testing.assert_close(rng, baseline_rng, rtol=0, atol=0)
    torch.testing.assert_close(metrics, baseline_metrics, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(actual, baseline, rtol=2e-4, atol=2e-5)


def test_block_indices_match_independent_draws():
    torch.manual_seed(1)
    args = fast.Args(target_block=16)
    agent = fast.Agent(17, 6, args).cuda()
    rows = 1024
    data = {name: torch.randn(rows, width, device="cuda") for name, width in (
        ("obs", 17), ("next_obs", 17), ("action", 6), ("next_action", 6))}
    data.update(reward=torch.randn(rows, device="cuda"), discount=torch.rand(rows, device="cuda"))
    block = fast.FrozenTargets(args, data)
    filled = torch.tensor(750.0, device="cuda")
    rng = torch.cuda.get_rng_state()
    block.prepare(agent, data, filled)
    torch.cuda.set_rng_state(rng)
    expected = torch.stack([(torch.rand(args.critic_batch_size, device="cuda") * filled).long()
                            for _ in range(args.target_block)])
    torch.testing.assert_close(block.index, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [512, 1301])
def test_refit_mean_matches_full_posterior(rows):
    configure_runtime()
    torch.manual_seed(1)
    args = fast.Args(belief_features=128, belief_chunk=256)
    belief = fast.Belief(23, args, torch.device("cuda"))
    x = torch.randn(rows, 23, device="cuda")
    next_x = torch.randn_like(x)
    discount = torch.rand(rows, device="cuda")
    belief.start(x)
    belief.update(x, next_x, discount, torch.randn_like(discount), 512, 100.0)
    residual = torch.randn_like(discount)
    evidence, sketch = belief.evidence.clone(), belief.G.clone()
    norm = belief.refit_mean(x, next_x, discount, residual, 512)
    mu = belief.mu.clone()
    torch.testing.assert_close(belief.G, sketch, rtol=0, atol=0)
    torch.testing.assert_close(belief.evidence, evidence, rtol=0, atol=0)
    stats = belief.update(x, next_x, discount, residual, 512, 100.0, score=False)
    torch.testing.assert_close(belief.mu, mu)
    torch.testing.assert_close(belief.G, sketch)
    assert float(norm) == pytest.approx(stats["belief/mean_norm"])


def test_action_only_backward_matches_full_critic():
    configure_runtime()
    torch.manual_seed(1)
    agent = fast.Agent(17, 6, fast.Args()).cuda()
    obs = torch.randn(2048, 17, device="cuda")
    action = torch.randn(2048, 6, device="cuda", requires_grad=True)
    zs = agent.fixed_encoder.zs(obs)
    full = agent.q_values(obs, action)
    partial = fast.action_values(agent, obs, action, zs)
    torch.testing.assert_close(partial, full)
    upstream = torch.randn_like(full)
    torch.testing.assert_close(torch.autograd.grad(partial, action, upstream),
                               torch.autograd.grad(full, action, upstream))
