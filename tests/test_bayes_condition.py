"""GPU reference checks for exact Bayesian evidence and value of information."""
import pytest
import torch

from cleanrl.shared.bayes_condition import FiniteBayesMDP

DEVICE = "cuda"


def tensor(values):
    return torch.tensor(values, device=DEVICE, dtype=torch.float64)


def doors(accuracy=1.0):
    # State 0 offers skip or inspect. Inspection exposes one of two labels
    # (states 1/2), which have identical door payoffs under each hidden model.
    prob = torch.zeros(3, 2, 2, 2, dtype=torch.float64, device=DEVICE)
    prob[0, 0, 0] = 1
    prob[0, 1] = tensor([[accuracy, 1-accuracy], [1-accuracy, accuracy]])
    prob[1:, 0] = tensor([[1, 0], [0, 1]])
    prob[1:, 1] = tensor([[0, 1], [1, 0]])
    reward = tensor([[[0, 0], [-1, -1]], [[10, 0], [10, 0]], [[10, 0], [10, 0]]])
    successor = torch.zeros_like(reward, dtype=torch.long)
    successor[0, :, 0] = 1
    successor[0, :, 1] = 2
    terminal = torch.ones_like(reward, dtype=torch.bool)
    terminal[0] = False
    return FiniteBayesMDP(prob, reward, successor, terminal)


def test_paying_for_information_depends_on_future_decisions():
    mdp = doors()
    prior = tensor([0.5, 0.5]).log()
    torch.testing.assert_close(mdp.plan(prior, 0, 1), tensor([0, -1]))
    torch.testing.assert_close(mdp.plan(prior, 0, 2), tensor([5, 9]))
    torch.testing.assert_close(mdp.plan(prior, 0, 2, gamma=0.1), tensor([0.5, 0]))
    torch.testing.assert_close(mdp.plan(prior, 0, 3), tensor([5, 9]))
    torch.testing.assert_close(doors(0.5).plan(prior, 0, 2), tensor([5, 4]))
    torch.testing.assert_close(doors(0.8).plan(prior, 0, 2), tensor([5, 7]))
    torch.testing.assert_close(mdp.plan(tensor([1, 0]).log(), 0, 2), tensor([10, 9]))


def test_batched_stochastic_filter():
    mdp = doors(0.75)
    prior = tensor([[1, 3], [1, 1]]).log()
    predictive = mdp.predictive(prior, 0, 1)
    torch.testing.assert_close(predictive, tensor([[0.375, 0.625], [0.5, 0.5]]))
    posterior = mdp.condition(prior, 0, 1, torch.arange(2, device=DEVICE))
    torch.testing.assert_close(posterior.exp(), tensor([[0.5, 0.5], [0.25, 0.75]]))
    torch.testing.assert_close(mdp.plan(prior, 0, 2), tensor([[7.5, 6.5], [5, 6.5]]))
    states = torch.arange(3, device=DEVICE)
    values = mdp.plan(prior[:, None], states, 2)
    torch.testing.assert_close(values, tensor([[[7.5, 6.5], [2.5, 7.5], [2.5, 7.5]],
                                               [[5, 6.5], [5, 5], [5, 5]]]))


def test_reusable_log_weights_keep_tiny_possible_hypotheses():
    mdp = doors()
    rare = tensor([-1000., 0.])
    torch.testing.assert_close(mdp.condition(rare, 0, 1, 0), tensor([0., -torch.inf]))
    with pytest.raises(ValueError, match="impossible"):
        mdp.condition(tensor([0., -torch.inf]), 0, 1, 1)
    with pytest.raises(ValueError, match="impossible"):
        mdp.condition(rare, 0, 0, 1)


def test_identical_observable_labels_cannot_reveal_hidden_model():
    reward = tensor([[[1, 1]]])
    with pytest.raises(ValueError, match="indistinguishable"):
        FiniteBayesMDP(tensor([[[[1, 0], [0, 1]]]]), reward, reward.long() - 1, reward.bool())


def test_only_actual_termination_ends_continuation():
    # Truncated data carries the true final state with terminated=False.
    reward = tensor([[[1], [1]]])
    done = torch.tensor([[[True], [False]]], device=DEVICE)
    mdp = FiniteBayesMDP(reward.unsqueeze(-1), reward, reward.long() - 1, done)
    torch.testing.assert_close(mdp.plan(tensor([0]), 0, 3, gamma=0.5), tensor([1, 1.75]))
