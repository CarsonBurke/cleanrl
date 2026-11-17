"""Contracts for q_sale v38: decoupled critic weight decay and v24's full-batch critic step on v37's live bootstrap."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_live_bootstrap_normcritic_v37 as base
from cleanrl import ppo_continuous_action_q_sale_live_l2_fullbatch_v38 as candidate
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v38 trains CUDA critics")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"
V37 = "ppo_continuous_action_q_sale_live_bootstrap_normcritic_v37.py"
V38 = "ppo_continuous_action_q_sale_live_l2_fullbatch_v38.py"
ARCHS = ["rmsnorm_residual", "td7"]
STATE, ACTION = 5, 3


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale*torch.randn_like(p))


SMALL = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
             hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=6,
             target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
             actor_validation_batch_size=32, actor_kl_refinements=3, actor_cg_iterations=30,
             next_policy_samples=3, compile=False)
FULL = dict(critic_update="fullbatch", critic_fullbatch_steps=5)


def _system(module=candidate, **overrides):
    args = module.validate_args(module.Args(**{**SMALL, **overrides}))
    device = torch.device("cuda")
    agent = module.Agent(_spaces(STATE, ACTION), args).cuda()
    buffer = module.LAPBuffer(args.batch_size, STATE, ACTION, device)
    trainer = (module.CRITIC_TRAINERS[args.critic_update] if module is candidate else module.CriticTrainer)(
        agent, buffer, args, device)
    return args, agent, buffer, trainer


def _rollout(args, state_dim=STATE, action_dim=ACTION, seed=11, reward_scale=1., termination_rate=.25):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (args.num_steps, args.num_envs)

    def normal(*size):
        return torch.randn(*shape, *size, device="cuda", generator=generator)

    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": normal(state_dim), "raw_next": normal(state_dim),
              "native_actions": torch.rand(*shape, action_dim, device="cuda", generator=generator).clamp(1e-6, 1-1e-6),
              "raw_rewards": reward_scale*normal(1), "env_ids": envs, "clusters": envs}
    terminations = (torch.rand(*shape, device="cuda", generator=generator) < termination_rate).float()
    return fields, terminations, torch.zeros(*shape, device="cuda")


def _batch(count=12, seed=3):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    observations = torch.randn(count, STATE, device="cuda", generator=generator)
    actions = 2*torch.rand(count, ACTION, device="cuda", generator=generator)-1
    next_observations = torch.randn(count, STATE, device="cuda", generator=generator)
    rewards = torch.randn(count, 1, device="cuda", generator=generator)
    terminations = (torch.rand(count, 1, device="cuda", generator=generator) < .3).float()
    return observations, actions, next_observations, rewards, terminations


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def _methods(node):
    return {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}


def _matched_pair(**overrides):
    """v37 and its v38 reproduction (minibatch, no decay) from one seed."""
    systems = []
    for module, extra in ((base, {}), (candidate, dict(critic_weight_decay=0., critic_update="minibatch"))):
        torch.manual_seed(7)
        systems.append(_system(module, **overrides, **extra))
    return systems


def _decayed_names(critic):
    return {name for name, p in critic.named_parameters() if p.ndim > 1}


def test_only_the_critic_trainer_and_its_wiring_differ_from_v37():
    mine, v37 = _definitions(V38), _definitions(V37)
    changed = {"Args", "CriticTrainer", "validate_args", "checkpoint_payload", "main"}
    assert set(mine) == set(v37) | {"priority_weighted_huber", "critic_decay_groups", "FullBatchCriticTrainer"}
    for name in set(v37)-changed:  # both critics, make_critic, Agent, LAPBuffer, the actor trainer, prefit_snapshot
        assert ast.dump(mine[name]) == ast.dump(v37[name]), name
    new, old = _methods(mine["CriticTrainer"]), _methods(v37["CriticTrainer"])
    assert set(new) == set(old) | {"schedule", "make_history", "_td"}
    for name in set(old)-{"__init__", "_critic_loss", "_step", "train_rollout"}:
        assert ast.dump(new[name]) == ast.dump(old[name]), name
    fresh = {"critic_weight_decay": 1e-2, "critic_update": "minibatch", "critic_fullbatch_steps": 64,
             "critic_fullbatch_lr": 2.4e-3}
    assert set(vars(candidate.Args())) == set(vars(base.Args())) | set(fresh)
    for field, value in vars(candidate.Args()).items():
        if field != "exp_name":
            assert value == fresh[field] if field in fresh else value == getattr(base.Args(), field), field
    assert candidate.MATCHED_V37_SHA256 == base.IMPLEMENTATION_SHA256
    assert candidate.MATCHED_ZS_V26_SHA256 == base.MATCHED_ZS_V26_SHA256


def test_validate_args_rejects_unsupported_fullbatch_combinations():
    args = candidate.validate_args(candidate.Args(critic_update="fullbatch"))
    assert (args.critic_bootstrap, args.critic_data, args.target_range) == ("live", "fresh", False)
    for bad in (dict(critic_update="fullbatch", critic_bootstrap="target"),
                dict(critic_update="fullbatch", critic_data="replay"),
                dict(critic_update="epochs"), dict(critic_weight_decay=-1e-3),
                dict(critic_weight_decay=float("nan")), dict(critic_fullbatch_steps=0),
                dict(critic_fullbatch_lr=0.), dict(critic_arch="norm_residual")):
        with pytest.raises(ValueError):
            candidate.validate_args(candidate.Args(**bad))
    # The trainer itself refuses a storage that is not exactly one fresh rollout.
    args = candidate.validate_args(candidate.Args(**SMALL, **FULL))
    agent = candidate.Agent(_spaces(STATE, ACTION), args).cuda()
    with pytest.raises(ValueError):
        candidate.FullBatchCriticTrainer(agent, candidate.LAPBuffer(2*args.batch_size, STATE, ACTION, "cuda"),
                                         args, "cuda")


@pytest.mark.parametrize("arch", ARCHS)
def test_zero_decay_minibatch_loss_and_eager_step_match_v37_bit_for_bit(arch):
    (_, old_agent, old_buffer, old), (args, agent, buffer, new) = _matched_pair(critic_arch=arch)
    assert type(new) is candidate.CriticTrainer and type(new.critic_optimizer) is torch.optim.AdamW
    assert list(agent.state_dict()) == list(old_agent.state_dict())
    for (name, value), reference in zip(agent.state_dict().items(), old_agent.state_dict().values()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)
    for system in (old_agent, agent):
        torch.manual_seed(8)
        for module in (system.critic, system.fixed_encoder, system.actor):
            _perturb(module, .2)
    results = []
    for trainer in (old, new):
        torch.manual_seed(9)
        results.append(trainer._critic_loss(*_batch()))
    assert len(results[0]) == len(results[1]) == 7
    for mine, reference in zip(results[1], results[0]):
        torch.testing.assert_close(mine, reference, rtol=0, atol=0)
    for storage in (old_buffer, buffer):
        storage.add(*_rollout(args), fresh=True)
    for step in range(3):  # Adam moments are nonzero from the second step on
        for trainer in (old, new):
            torch.manual_seed(10+step)
            trainer._step()
        for (name, value), reference in zip(agent.state_dict().items(), old_agent.state_dict().values()):
            torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=f"{name} step {step}")
        torch.testing.assert_close(new.metrics, old.metrics, rtol=0, atol=0)
        torch.testing.assert_close(buffer.priority, old_buffer.priority, rtol=0, atol=0)
    for name, value in new.history.items():
        torch.testing.assert_close(value, old.history[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("bootstrap,arch", [("live", "rmsnorm_residual"), ("live", "td7"), ("target", "td7")])
def test_zero_decay_minibatch_captured_rollouts_match_v37_bit_for_bit(bootstrap, arch):
    systems = _matched_pair(critic_bootstrap=bootstrap, critic_arch=arch)
    for rollout in range(2):
        outputs = []
        for args, agent, buffer, trainer in systems:
            buffer.add(*_rollout(args, seed=20+rollout), fresh=True)
            torch.manual_seed(30+rollout)
            outputs.append(trainer.train_rollout().clone())
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    (_, old_agent, old_buffer, old), (args, agent, buffer, new) = systems
    for (name, value), reference in zip(agent.state_dict().items(), old_agent.state_dict().values()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(buffer.priority, old_buffer.priority, rtol=0, atol=0)
    assert (new.updates, new.sampled_examples, new.target_version) == (old.updates, old.sampled_examples,
                                                                       old.target_version)
    assert new.updates == 2*args.critic_updates_per_rollout
    assert (new.steps_per_rollout, new.rows_per_step) == (args.critic_updates_per_rollout, args.critic_batch_size)


@pytest.mark.parametrize("arch", ARCHS)
def test_decay_groups_hold_exactly_the_weight_matrices_and_shrink_them_by_one_minus_lr_wd(arch):
    args, agent, _, trainer = _system(critic_arch=arch, critic_weight_decay=.25, critic_lr=.1)
    named = dict(agent.critic.named_parameters())
    if arch == "td7":
        expected = {f"q{index}.weight" for index in ("01", "1", "2", "3", "02", "4", "5", "6")}
    else:
        expected = {f"{owner}.{twin}.weight" for owner in ("q0", "heads") for twin in range(2)}
        expected |= {f"trunks.{twin}.in_proj.weight" for twin in range(2)}
        expected |= {f"trunks.{twin}.blocks.{block}.{layer}.weight" for twin in range(2)
                     for block in range(args.critic_blocks) for layer in ("gate", "up", "down")}
        assert {f"trunks.{twin}.block_gates.{block}" for twin in range(2)
                for block in range(args.critic_blocks)} <= set(named)-expected
    assert _decayed_names(agent.critic) == expected
    assert all(name.endswith(".bias") or "block_gates" in name for name in set(named)-expected)
    decayed, exempt = trainer.critic_optimizer.param_groups
    identity = {id(p): name for name, p in named.items()}
    assert {identity[id(p)] for p in decayed["params"]} == expected and decayed["weight_decay"] == .25
    assert {identity[id(p)] for p in exempt["params"]} == set(named)-expected and exempt["weight_decay"] == 0
    # The SALE encoder keeps plain, undecayed Adam.
    assert type(trainer.encoder_optimizer) is torch.optim.Adam
    assert all(group["weight_decay"] == 0 for group in trainer.encoder_optimizer.param_groups)
    assert trainer.encoder_optimizer.defaults["betas"] == trainer.critic_optimizer.defaults["betas"] == (.9, .999)
    assert trainer.encoder_optimizer.defaults["eps"] == trainer.critic_optimizer.defaults["eps"] == 1e-8

    _perturb(agent.critic, .3)  # nonzero biases and gates
    before = {name: value.detach().clone() for name, value in named.items()}
    for p in named.values():
        p.grad = torch.zeros_like(p)
    trainer.critic_optimizer.step()
    for name, value in named.items():
        if name in expected:  # decoupled: w <- w - lr*wd*w, with a zero Adam update
            torch.testing.assert_close(value, before[name]*(1-.1*.25), rtol=1e-6, atol=0, msg=name)
        else:
            torch.testing.assert_close(value, before[name], rtol=0, atol=0, msg=name)


def test_decayed_step_is_the_v37_step_plus_the_decoupled_shrink():
    lr, decay = 3e-4, .5
    systems = []
    for module, extra in ((base, {}), (candidate, dict(critic_weight_decay=decay))):
        torch.manual_seed(7)
        systems.append(_system(module, **extra))
    (_, old_agent, old_buffer, old), (args, agent, buffer, new) = systems
    for system in (old_agent, agent):
        torch.manual_seed(8)
        _perturb(system.critic, .2)
    start = {name: value.detach().clone() for name, value in agent.critic.named_parameters()}
    for storage, trainer in ((old_buffer, old), (buffer, new)):
        storage.add(*_rollout(args), fresh=True)
        torch.manual_seed(10)
        trainer._step()
    reference = dict(old_agent.critic.named_parameters())
    for name, value in agent.critic.named_parameters():
        if name in _decayed_names(agent.critic):
            # Decay is not folded into the gradient: Adam's update is v37's, unchanged.
            torch.testing.assert_close(value, reference[name]-lr*decay*start[name], rtol=1e-6, atol=1e-8, msg=name)
            assert not torch.equal(value, reference[name])
        else:
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0, msg=name)
    for value, expected in zip(agent.encoder.parameters(), old_agent.encoder.parameters()):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)


def _reference_gradients(reference, rows, targets, probabilities, min_priority):
    """sum_i p_i grad(minibatch loss on row i alone), at the pre-step weights."""
    encoder_parameters, critic_parameters = list(reference.encoder.parameters()), list(reference.critic.parameters())
    encoder = [torch.zeros_like(p) for p in encoder_parameters]
    critic = [torch.zeros_like(p) for p in critic_parameters]
    errors = []
    for i in range(probabilities.numel()):
        o, a, n = (rows[k][i:i+1] for k in ("observations", "actions", "next_observations"))
        with torch.no_grad():
            target = reference.encoder.zs(n)
        loss = F.mse_loss(reference.encoder.zsa(reference.encoder.zs(o), a), target)
        for total, g in zip(encoder, torch.autograd.grad(loss, encoder_parameters)):
            total.add_(probabilities[i]*g)
        with torch.no_grad():
            zs = reference.fixed_encoder.zs(o)
            zsa = reference.fixed_encoder.zsa(zs, a)
        td = (reference.critic(o, a, zsa, zs)-targets[i:i+1]).abs()
        loss = candidate.lap_huber(td, min_priority)
        for total, g in zip(critic, torch.autograd.grad(loss, critic_parameters)):
            total.add_(probabilities[i]*g)
        errors.append(td.detach())
    return encoder, critic, torch.cat(errors)


@pytest.mark.parametrize("arch", ARCHS)
def test_fullbatch_step_gradient_is_the_exact_lap_expectation_of_the_minibatch_gradient(arch):
    args, agent, buffer, trainer = _system(critic_arch=arch, **FULL)
    assert type(trainer) is candidate.FullBatchCriticTrainer
    buffer.add(*_rollout(args, reward_scale=2.), fresh=True)
    # Non-uniform priorities, as after a step, so the weighting is exercised.
    buffer.priority.copy_(.5+3*torch.rand(args.batch_size, device="cuda"))
    for module in (agent.critic, agent.fixed_encoder, agent.actor):
        _perturb(module, .2)
    trainer.load_rows()
    probabilities = buffer.priority/buffer.priority.sum()
    reference = copy.deepcopy(agent)
    torch.manual_seed(12)
    trainer._step()
    targets = trainer.history["targets"][0]

    # The targets are the live bootstrap of the pre-step critic on redrawn next actions.
    torch.manual_seed(12)
    with torch.no_grad():
        next_observations = trainer.rows["next_observations"]
        alpha, beta = reference.policy(next_observations)
        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1-1e-6)
        next_q = torch.stack([reference.q_values(next_observations, 2*draw-1).min(1).values for draw in native])
        expected_targets = trainer.rows["rewards"]+args.gamma*(1-trainer.rows["terminations"])*next_q.mean(0)[:, None]
    torch.testing.assert_close(targets, expected_targets, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(trainer.history["bootstrap_before_clip"][0], next_q.mean(0)[:, None],
                               rtol=1e-5, atol=1e-6)

    encoder, critic, td = _reference_gradients(reference, trainer.rows, targets, probabilities, args.min_priority)
    for parameter, expected in zip((*trainer.encoder_parameters, *trainer.critic_parameters), encoder+critic):
        torch.testing.assert_close(parameter.grad, expected, rtol=1e-4, atol=1e-6)
    # Both Huber regimes must be exercised for the check to mean anything.
    assert (td < args.min_priority).any() and (td >= args.min_priority).any()
    # Every priority is replaced from this step's pre-update twin-max |td|.
    absolute_td = td.max(1).values
    torch.testing.assert_close(trainer.history["absolute_td"][0], absolute_td, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(buffer.priority, absolute_td.clamp_min(args.min_priority).pow(args.lap_alpha),
                               rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(trainer.history["probabilities"][0], probabilities, rtol=0, atol=0)
    assert int(trainer.history_position) == 1
    # LAP-expected metrics.
    metric = dict(zip(trainer.metric_names, trainer.metrics.tolist()))
    assert metric["target_mean"] == pytest.approx(float((probabilities*targets.flatten()).sum()), rel=1e-4, abs=1e-6)
    assert metric["absolute_td"] == pytest.approx(float((probabilities*td.mean(1)).sum()), rel=1e-4, abs=1e-6)
    row_huber = torch.where(td < args.min_priority, .5*td.square(), args.min_priority*td).sum(1)
    assert metric["critic_loss"] == pytest.approx(float((probabilities*row_huber).sum()), rel=1e-4, abs=1e-6)
    assert metric["target_clip_fraction"] == 0
    # Both networks moved, the critic under its decay groups.
    assert any(not torch.equal(a, b) for a, b in zip(agent.critic.parameters(), reference.critic.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(agent.encoder.parameters(), reference.encoder.parameters()))


def test_fullbatch_weights_are_detached_from_both_losses():
    args, agent, buffer, trainer = _system(**FULL)
    observations, actions, next_observations, rewards, terminations = _batch()
    weights = torch.rand(observations.shape[0], device="cuda", requires_grad=True)
    encoder_loss = trainer._encoder_loss(observations, actions, next_observations, weights)
    critic_loss = trainer._critic_loss(observations, actions, next_observations, rewards, terminations, weights)[0]
    (encoder_loss+critic_loss).backward()
    assert weights.grad is None
    td = torch.rand(7, 2, device="cuda")*3
    for row in range(7):  # one-hot weights recover the single-row minibatch loss
        one_hot = F.one_hot(torch.tensor(row, device="cuda"), 7).float()
        torch.testing.assert_close(candidate.priority_weighted_huber(td, one_hot, 1.),
                                   candidate.lap_huber(td[row:row+1], 1.))


def test_fullbatch_rollout_takes_exactly_its_steps_with_one_encoder_snapshot_and_correct_bookkeeping():
    args, agent, buffer, trainer = _system(**FULL)
    steps, rows = args.critic_fullbatch_steps, args.batch_size
    assert (trainer.steps_per_rollout, trainer.rows_per_step) == (steps, rows)
    for group in (*trainer.critic_optimizer.param_groups, *trainer.encoder_optimizer.param_groups):
        assert group["lr"] == args.critic_fullbatch_lr == 2.4e-3
    assert trainer.history["targets"].shape == (steps, rows, 1)
    assert trainer.history["probabilities"].shape == trainer.history["absolute_td"].shape == (steps, rows)
    assert trainer.history["observations"].shape == (rows, STATE) and "indices" not in trainer.history
    trainer.hard_update = lambda: pytest.fail("the live bootstrap has no target rotation")
    buffer.add(*_rollout(args), fresh=True)  # capture warms up on real rows
    trainer.load_rows()
    trainer.capture()
    replay, replays, frozen = trainer.graph.replay, [], {}

    def checked_replay():
        for name, value in agent.fixed_encoder.state_dict().items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
        replay()
        replays.append(trainer.target_version)

    trainer.graph.replay = checked_replay
    for rollout in range(3):
        buffer.add(*_rollout(args, seed=40+rollout), fresh=True)
        frozen = {name: value.clone() for name, value in agent.encoder.state_dict().items()}
        replays.clear()
        metrics = trainer.train_rollout()
        assert torch.isfinite(metrics).all()
        assert replays == [rollout+1]*steps and trainer.target_version == rollout+1
        assert (trainer.history["target_versions"] == rollout+1).all()
        assert (trainer.updates, trainer.sampled_examples) == ((rollout+1)*steps, (rollout+1)*steps*rows)
        for optimizer, parameters in ((trainer.critic_optimizer, trainer.critic_parameters),
                                      (trainer.encoder_optimizer, trainer.encoder_parameters)):
            assert all(int(optimizer.state[p]["step"]) == (rollout+1)*steps for p in parameters)
        # One snapshot, before the first step, of the encoder as it stood at the phase start.
        for name, value in agent.fixed_encoder.state_dict().items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)
        assert any(not torch.equal(value, frozen[name]) for name, value in agent.encoder.state_dict().items())
        history = trainer.history
        # Rows are this rollout's canonical rows, stored once.
        expected_rows = candidate.normalize_rows(buffer.data, buffer.fields, trainer.obs_means, trainer.obs_scales,
                                                 trainer.reward_scales)
        for name, value in zip(("observations", "actions", "next_observations", "rewards", "terminations"),
                               expected_rows):
            torch.testing.assert_close(history[name], value, rtol=0, atol=0)
        # Step 0 starts from the fresh reset (uniform); each later step uses the previous step's |td|.
        torch.testing.assert_close(history["probabilities"].sum(1), torch.ones(steps, device="cuda"), rtol=1e-5, atol=0)
        torch.testing.assert_close(history["probabilities"][0], torch.full((rows,), 1/rows, device="cuda"))
        priorities = history["absolute_td"].clamp_min(args.min_priority).pow(args.lap_alpha)
        torch.testing.assert_close(history["probabilities"][1:], (priorities/priorities.sum(1, keepdim=True))[:-1],
                                   rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(buffer.priority, priorities[-1], rtol=0, atol=0)
        # Next actions are redrawn every step, so no two steps share their bootstrap.
        bootstrap = history["bootstrap_before_clip"]
        assert all(not torch.equal(bootstrap[step], bootstrap[step+1]) for step in range(steps-1))
        torch.testing.assert_close(history["bootstrap_after_clip"], bootstrap, rtol=0, atol=0)
        # Returned metrics average the per-step LAP expectations over exactly `steps` steps.
        expected = (history["probabilities"]*history["targets"].squeeze(-1)).sum(1).mean()
        torch.testing.assert_close(metrics[trainer.metric_names.index("target_mean")], expected, rtol=1e-4, atol=1e-6)
        assert float(metrics[trainer.metric_names.index("target_clip_fraction")]) == 0
    assert trainer.running_min < trainer.running_max


def test_fullbatch_captured_compiled_step_matches_the_eager_step():
    args, agent, buffer, eager = _system(compile=True, critic_weight_decay=.5, **FULL)
    fields, terminations, truncations = _rollout(args, reward_scale=2.)
    # All-terminal rows make targets = rewards, so the comparison does not
    # depend on graph-vs-eager next-action RNG streams.
    buffer.add(fields, torch.ones_like(terminations), truncations, fresh=True)
    buffer.priority.copy_(.5+3*torch.rand(args.batch_size, device="cuda"))
    _perturb(agent.critic, .2)
    agent_copy, buffer_copy = copy.deepcopy(agent), copy.deepcopy(buffer)
    captured = candidate.FullBatchCriticTrainer(agent_copy, buffer_copy, args, "cuda")
    eager.load_rows()
    captured.load_rows()
    captured.capture()
    for (name, value), reference in zip(agent_copy.state_dict().items(), agent.state_dict().values()):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)  # warmup is invisible
    start = [p.detach().clone() for p in agent.critic.parameters()]
    for step in range(2):
        captured.graph.replay()
        eager._step()
        for left, right in zip((*agent_copy.critic.parameters(), *agent_copy.encoder.parameters()),
                               (*agent.critic.parameters(), *agent.encoder.parameters())):
            torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(buffer_copy.priority, buffer.priority, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(captured.metrics, eager.metrics, rtol=1e-3, atol=1e-5)
    assert int(captured.history_position) == 2
    assert any(not torch.equal(a, b) for a, b in zip(agent.critic.parameters(), start))


def _normalizers(num_envs, state_dim):
    return (SimpleNamespace(means=np.zeros((num_envs, state_dim)), variances=np.ones((num_envs, state_dim)),
                            counts=np.ones(num_envs), epsilon=1e-8),
            SimpleNamespace(means=np.zeros(num_envs), variances=np.ones(num_envs), counts=np.ones(num_envs),
                            returns=np.zeros(num_envs), epsilon=1e-8))


@pytest.mark.parametrize("update", ["minibatch", "fullbatch"])
def test_checkpoints_describe_the_active_mode_and_restore_the_captured_adamw_state(update, tmp_path):
    overrides = dict(critic_update=update, critic_fullbatch_steps=5, critic_weight_decay=.03)
    args, agent, buffer, trainer = _system(**overrides)
    buffer.add(*_rollout(args), fresh=True)
    obs_norm, rew_norm = _normalizers(args.num_envs, STATE)
    trainer.set_normalizers(obs_norm, rew_norm)
    prefit = candidate.prefit_snapshot(agent, trainer, None, 16)
    trainer.train_rollout()
    payload = candidate.checkpoint_payload(agent, trainer, None, args, obs_norm, rew_norm, 16, 1, None, prefit, None)
    torch.save(payload, tmp_path/"checkpoint.pt")
    loaded = torch.load(tmp_path/"checkpoint.pt", weights_only=False)
    assert loaded["version"] == 38 and loaded["matched_v37_implementation_sha256"] == base.IMPLEMENTATION_SHA256
    assert loaded["implementation_sha256"] == candidate.IMPLEMENTATION_SHA256
    assert (loaded["critic_update"], loaded["critic_weight_decay"]) == (update, .03)
    assert loaded["training_history_schema"] == trainer.history_schema
    assert trainer.history_schema == ("lap_minibatches_UxB_v37" if update == "minibatch"
                                      else "rollout_rows_once__per_step_SxN_v38")
    steps, rows = (6, 4) if update == "minibatch" else (5, args.batch_size)
    counters = loaded["counters"]
    assert (counters["critic_steps_per_rollout"], counters["critic_rows_per_step"]) == (steps, rows)
    assert (counters["critic_updates"], counters["sampled_examples"]) == (steps, steps*rows)
    assert counters["target_version"] == 1 and counters["next_target_update"] is None
    assert loaded["prefit"]["critic_updates"] == 0 and not loaded["prefit"]["history_valid"]
    assert set(loaded["training_history"]) == set(trainer.history)
    assert all(not value.is_cuda for value in loaded["training_history"].values())
    # A fresh trainer of the same mode accepts the modules and both optimizer states, and trains on.
    _, restored_agent, restored_buffer, restored = _system(**overrides)
    restored_agent.load_state_dict(loaded["agent"])
    restored.critic_optimizer.load_state_dict(loaded["optimizers"]["critic"])
    restored.encoder_optimizer.load_state_dict(loaded["optimizers"]["encoder"])
    groups = restored.critic_optimizer.param_groups
    assert [group["weight_decay"] for group in groups] == [.03, 0]
    assert all(group["lr"] == (args.critic_lr if update == "minibatch" else args.critic_fullbatch_lr)
               for group in groups)
    for mine, saved in zip(restored.critic_parameters, trainer.critic_parameters):
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(restored.critic_optimizer.state[mine][key],
                                       trainer.critic_optimizer.state[saved][key], rtol=0, atol=0)
        assert int(restored.critic_optimizer.state[mine]["step"]) == steps
    restored.set_normalizers(obs_norm, rew_norm)
    restored_buffer.add(*_rollout(args, seed=12), fresh=True)
    assert torch.isfinite(restored.train_rollout()).all()
    assert all(int(restored.critic_optimizer.state[p]["step"]) == 2*steps for p in restored.critic_parameters)
    # The prefit optimizer state is the untouched pre-training AdamW with the same groups.
    assert [group["weight_decay"] for group in loaded["prefit"]["optimizers"]["critic"]["param_groups"]] == [.03, 0]


@pytest.mark.parametrize("update", ["minibatch", "fullbatch"])
def test_production_shape_critic_and_actor_lifecycle_stays_finite(update):
    args = candidate.validate_args(candidate.Args(critic_update=update))
    assert args.critic_weight_decay == 1e-2 and args.compile
    state_dim, action_dim = 17, 6
    agent = candidate.Agent(_spaces(state_dim, action_dim), args).cuda()
    device = torch.device("cuda")
    buffer = candidate.LAPBuffer(args.batch_size, state_dim, action_dim, device)
    critic = candidate.CRITIC_TRAINERS[update](agent, buffer, args, device)
    actor = candidate.ActorTrainer(agent, args, device)
    generator = torch.Generator(device="cuda").manual_seed(38)
    steps, rows = (1024, 256) if update == "minibatch" else (64, 16384)
    decayed = _decayed_names(agent.critic)
    for rollout in range(3):
        fields, terminations, truncations = _rollout(args, state_dim, action_dim, seed=50+rollout)
        policy = torch.randn(args.batch_size, state_dim, device="cuda")
        canonical = fields["raw_observations"].flatten(0, 1)
        with torch.no_grad():
            alpha, beta = (x.clone() for x in agent.policy(policy))
            native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
            logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        fields["native_actions"] = native.view(args.num_steps, args.num_envs, action_dim)
        buffer.add(fields, terminations, truncations, fresh=True)
        metrics = critic.train_rollout()
        assert torch.isfinite(metrics).all(), dict(zip(critic.metric_names, metrics.tolist()))
        assert critic.target_version == rollout+1
        assert (critic.updates, critic.sampled_examples) == ((rollout+1)*steps, (rollout+1)*steps*rows)
        assert all(int(critic.critic_optimizer.state[p]["step"]) == (rollout+1)*steps
                   for p in critic.critic_parameters)
        actor.train_rollout(policy, native, logprob, torch.zeros(args.batch_size, device="cuda"), generator,
                            critic_observations=canonical, old_alpha=alpha, old_beta=beta,
                            encoder_version=critic.target_version)
        torch.cuda.synchronize()
        report = actor.zs_report
        assert np.isfinite(report["zs_switch_kl"])
        if report["zs_switch_accepted"]:
            assert report["zs_snapshot_lag"] == 0
            for mine, fixed in zip(agent.actor_encoder.parameters(), agent.fixed_encoder.parameters()):
                torch.testing.assert_close(mine, fixed, rtol=0, atol=0)
        assert actor.last_report["joint_kl"] <= args.actor_kl_target-args.actor_kl_margin
        assert np.isfinite(actor.last_report["raw_gradient_norm"]) and actor.last_report["raw_gradient_norm"] > 0
        assert torch.isfinite(actor.metrics_history).all()
        assert all(torch.isfinite(p).all() for p in agent.parameters())
        assert torch.isfinite(critic.history["targets"]).all() and torch.isfinite(buffer.priority).all()
        assert float(buffer.priority.min()) >= args.min_priority**args.lap_alpha
    assert {name for name, _ in agent.critic.named_parameters()} > decayed and len(decayed) == 18
