"""Contracts of the symmetric pairwise energy, its conditionals and its host Gibbs sampler."""
import itertools

import numpy as np
import torch

from cleanrl.shared.energy_gibbs import EnergyGibbs, EnergyGibbsSampler
from cleanrl.shared.energy_sweep import head_size


class FixedUniforms:
    def __init__(self, values):
        self.values = values

    def random(self, dtype, out):
        out[...] = self.values.astype(dtype)


def random_head(rows, act_dim, scale, seed):
    return scale * torch.randn(rows, head_size(act_dim), generator=torch.Generator().manual_seed(seed))


def test_conditionals_are_those_of_the_symmetric_energy():
    act_dim, bins = 4, 7
    model = EnergyGibbs(act_dim, bins).double()
    head = random_head(32, act_dim, 1.5, seed=0).double()
    state = torch.randint(bins, (32, act_dim), generator=torch.Generator().manual_seed(1))
    logits = model.conditional_logits(head, state).log_softmax(-1)
    for i in range(act_dim):
        swapped = state.unsqueeze(1).repeat(1, bins, 1)
        swapped[:, :, i] = torch.arange(bins)
        energy = model.energy(head.repeat_interleave(bins, 0), swapped.view(-1, act_dim)).view(32, bins)
        torch.testing.assert_close(logits[:, i], energy.log_softmax(-1))


def test_last_cell_of_final_sweep_follows_device_conditional():
    rows, act_dim, bins, sweeps = 64, 6, 64, 2
    head = random_head(rows, act_dim, 2.0, seed=2)
    head[:, :2 * act_dim] = 4.0 * head[:, :2 * act_dim].abs()
    uniforms = np.random.default_rng(3).random((rows, (sweeps + 2) * act_dim))
    sampler = EnergyGibbsSampler(rows, act_dim, -np.ones(act_dim), np.ones(act_dim), bins, sweeps)
    trajectory, actions = sampler(np.ascontiguousarray(head.numpy()), FixedUniforms(uniforms))
    drawn = trajectory[:, -1]
    indices = torch.as_tensor(drawn).long()
    probs = EnergyGibbs(act_dim, bins).double().conditional_logits(head.double(), indices).softmax(-1)[:, -1]
    cdf = probs.cumsum(-1)
    lower = torch.cat((torch.zeros_like(cdf[:, :1]), cdf[:, :-1]), -1)
    u = torch.as_tensor(uniforms[:, sweeps * act_dim + act_dim - 1], dtype=torch.float64).unsqueeze(-1)
    pick = indices[:, -1:]
    assert torch.all(lower.gather(-1, pick) <= u + 1e-4) and torch.all(u < cdf.gather(-1, pick) + 1e-4)
    expected = -1.0 + 2.0 * (drawn + uniforms[:, -act_dim:].astype(np.float32)) / bins
    np.testing.assert_allclose(actions, expected, atol=1e-6)


def test_gibbs_chain_samples_the_boltzmann_joint():
    rows, act_dim, bins, sweeps = 40000, 3, 5, 100
    head = random_head(1, act_dim, 1.2, seed=4)
    sampler = EnergyGibbsSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), bins, sweeps)
    drawn = sampler(np.ascontiguousarray(head.expand(rows, -1).numpy()), np.random.default_rng(5))[0][:, -1]
    joint = torch.tensor(list(itertools.product(range(bins), repeat=act_dim)))
    exact = EnergyGibbs(act_dim, bins).double().energy(head.double().expand(len(joint), -1), joint).softmax(0)
    codes = (drawn.astype(np.int64) * bins ** np.arange(act_dim)[::-1]).sum(-1)
    empirical = np.bincount(codes, minlength=bins ** act_dim) / rows
    # Strong random couplings mix slowly (TV ~0.9 after 1 sweep, 0.05 after 25).
    assert 0.5 * np.abs(empirical - exact.numpy()).sum() < 0.02


def test_without_coupling_pseudolikelihood_is_the_exact_likelihood():
    act_dim, bins = 3, 6
    model = EnergyGibbs(act_dim, bins, coupling=False).double()
    head = random_head(1, act_dim, 1.5, seed=6).double()
    joint = torch.tensor(list(itertools.product(range(bins), repeat=act_dim)))
    log_prob, _ = model.cell_log_prob_entropy(head.expand(len(joint), -1), joint)
    mass = (log_prob.sum(-1) - act_dim * np.log(bins)).exp().sum()
    assert torch.isclose(mass, torch.tensor(1.0, dtype=torch.float64))


def test_trajectory_likelihood_matches_a_replay_of_the_chain():
    """Replays the host chain draw by draw in torch and sums the exact draw log-probabilities."""
    rows, act_dim, bins, sweeps = 16, 4, 8, 2
    head = random_head(rows, act_dim, 1.5, seed=7).double()
    uniforms = np.random.default_rng(8).random((rows, (sweeps + 2) * act_dim))
    sampler = EnergyGibbsSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), bins, sweeps)
    trajectory = torch.as_tensor(sampler(np.ascontiguousarray(head.float().numpy()), FixedUniforms(uniforms))[0]).long()
    model = EnergyGibbs(act_dim, bins).double()
    base, psi = model.features(head)
    unary = head[:, 2 * act_dim:4 * act_dim].view(rows, act_dim, 2)
    start = (base + (unary.unsqueeze(-1) * psi).sum(2)).log_softmax(-1)
    expected = start.gather(-1, trajectory[:, 0].unsqueeze(-1)).squeeze(-1).sum(-1)
    state = trajectory[:, 0].clone()
    for sweep in range(1, sweeps + 1):
        for i in range(act_dim):
            log_q = model.conditional_logits(head, state)[:, i].log_softmax(-1)
            state[:, i] = trajectory[:, sweep, i]
            expected = expected + log_q.gather(-1, state[:, i:i + 1]).squeeze(-1)
    assert torch.equal(state, trajectory[:, -1])
    log_prob, _ = model.trajectory_log_prob_entropy(head, trajectory)
    torch.testing.assert_close(log_prob, expected + (sweeps + 1) * act_dim * np.log(bins))


def test_trainer_host_mirror_matches_device_actor():
    import gymnasium as gym

    from cleanrl.ppo_continuous_action_sepclip_energy_gibbs_v2 import Agent, Args, ResidualHostMirror

    if not torch.cuda.is_available():
        return

    class Spaces:
        single_action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        single_observation_space = gym.spaces.Box(-np.inf, np.inf, (17,), np.float64)

    for likelihood in ("pl", "trajectory"):
        torch.manual_seed(0)
        agent = Agent(Spaces(), Args(likelihood=likelihood)).cuda()
        agent.normalize_matrices()
        observations = np.random.default_rng(5).standard_normal((16, 17)).astype(np.float32)
        host = ResidualHostMirror(agent.actor, 16)(observations)
        device = agent.actor(torch.as_tensor(observations, device="cuda"))
        np.testing.assert_allclose(host, device.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
        trajectory = torch.randint(64, (16, 3, 6), device="cuda")
        log_prob, entropy = agent.log_prob_entropy(device, trajectory)
        assert log_prob.shape == ((16, 1) if likelihood == "trajectory" else (16, 6)) and entropy.shape == (16,)


def test_every_host_draw_replays_in_torch():
    """Replay the whole chain (start and every sweep, every cell) from the same uniforms."""
    rows, act_dim, bins, sweeps = 64, 4, 8, 2
    head = 1.5 * torch.randn(rows, head_size(act_dim), generator=torch.Generator().manual_seed(9))
    uniforms = np.random.default_rng(10).random((rows, (sweeps + 2) * act_dim))
    sampler = EnergyGibbsSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), bins, sweeps)
    trajectory = sampler(np.ascontiguousarray(head.numpy()), FixedUniforms(uniforms))[0]
    model, h = EnergyGibbs(act_dim, bins).double(), head.double()
    base, psi = model.features(h)
    unary = h[:, 2 * act_dim:4 * act_dim].view(rows, act_dim, 2)

    def pick(logits, u):
        return (logits.softmax(-1).cumsum(-1) <= torch.as_tensor(u).unsqueeze(-1)).sum(-1).clamp(max=bins - 1)

    state = pick(base + (unary.unsqueeze(-1) * psi).sum(2), uniforms[:, :act_dim])
    np.testing.assert_array_equal(state.numpy(), trajectory[:, 0])
    for sweep in range(1, sweeps + 1):
        for i in range(act_dim):
            state[:, i] = pick(model.conditional_logits(h, state)[:, i], uniforms[:, sweep * act_dim + i])
        np.testing.assert_array_equal(state.numpy(), trajectory[:, sweep])


def test_mode_start_trajectory_scores_only_the_sweeps():
    rows, act_dim, bins, sweeps = 16, 4, 8, 1
    head = random_head(rows, act_dim, 1.5, seed=11)
    uniforms = np.random.default_rng(12).random((rows, (sweeps + 2) * act_dim))
    sampler = EnergyGibbsSampler(rows, act_dim, np.zeros(act_dim), np.ones(act_dim), bins, sweeps, mode_start=True)
    trajectory = torch.as_tensor(sampler(np.ascontiguousarray(head.numpy()), FixedUniforms(uniforms))[0]).long()
    model, h = EnergyGibbs(act_dim, bins, mode_start=True).double(), head.double()
    base, psi = model.features(h)
    unary = h[:, 2 * act_dim:4 * act_dim].view(rows, act_dim, 2)
    torch.testing.assert_close(trajectory[:, 0], (base + (unary.unsqueeze(-1) * psi).sum(2)).argmax(-1))
    state, expected = trajectory[:, 0].clone(), torch.zeros(rows, dtype=torch.float64)
    for i in range(act_dim):
        log_q = model.conditional_logits(h, state)[:, i].log_softmax(-1)
        state[:, i] = trajectory[:, 1, i]
        expected = expected + log_q.gather(-1, state[:, i:i + 1]).squeeze(-1)
    log_prob, _ = model.trajectory_log_prob_entropy(h, trajectory)
    torch.testing.assert_close(log_prob, expected + act_dim * np.log(bins))
