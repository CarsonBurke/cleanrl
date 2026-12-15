"""Exact finite-model Bayes-adaptive Bellman reference for small decision trees.

The latent model persists through time. A row of the observation table enumerates
joint (reward, successor, terminated) events shared by all models. Include any
observable side information in the successor state. A time-limit truncation uses
the actual final state and terminated=False. The planning horizon is separate.
"""
import torch


class FiniteBayesMDP:
    """Tables have shape (state, action, outcome), plus a final model axis for likelihood.

    Log beliefs may be unnormalized and have shape (..., models). State, action,
    and outcome indices broadcast against the leading batch dimensions. A zero
    likelihood is allowed, including whole padding outcomes. Distinct active
    indices must correspond to distinct observations to avoid leaking latent data.
    """

    def __init__(self, likelihood, reward, successor, terminated):
        if likelihood.ndim != 4 or not all(likelihood.shape) or not likelihood.is_floating_point():
            raise ValueError("expected a nonempty floating likelihood table of shape (S,A,O,M)")
        if any(t.shape != likelihood.shape[:-1] or t.device != likelihood.device
               for t in (reward, successor, terminated)):
            raise ValueError("event tables must share the likelihood's device and first three axes")
        if successor.dtype != torch.long or terminated.dtype != torch.bool:
            raise TypeError("successor must be int64 and terminated must be bool")
        if not torch.isfinite(reward).all() or ((successor < 0) | (successor >= len(likelihood))).any():
            raise ValueError("use finite rewards and valid successor indices even for padding")
        mass = likelihood.sum(-2)
        if (likelihood < 0).any() or not torch.allclose(mass, torch.ones_like(mass), atol=0, rtol=1e-6):
            raise ValueError("outcome probabilities must be nonnegative and sum to one per model")
        active = likelihood.any(-1)
        same = active[..., :, None] & active[..., None, :]
        for table in (reward, successor, terminated):
            same &= table[..., :, None] == table[..., None, :]
        if same.triu(1).any():
            raise ValueError("merge indistinguishable outcomes before conditioning")
        self.log_likelihood = likelihood.log()
        self.reward = reward.to(likelihood.dtype)
        self.successor = successor
        self.terminated = terminated

    def _belief(self, log_belief):
        if log_belief.shape[-1:] != self.log_likelihood.shape[-1:]:
            raise ValueError("expected one log weight per model")
        normalizer = log_belief.logsumexp(-1, keepdim=True)
        if not torch.isfinite(normalizer).all():
            raise ValueError("each prior must have positive finite total mass in log space")
        return log_belief - normalizer

    def _indices(self, *indices):
        result = []
        for index, size in zip(indices, self.log_likelihood.shape):
            idx = torch.as_tensor(index, device=self.log_likelihood.device)
            if idx.dtype not in (torch.int32, torch.int64) or ((idx < 0) | (idx >= size)).any():
                raise ValueError("invalid state, action or outcome index")
            result.append(idx)
        return result

    def predictive(self, log_belief, state, action):
        """Return joint event probabilities for the selected action."""
        state, action = self._indices(state, action)
        joint = self._belief(log_belief).unsqueeze(-2) + self.log_likelihood[state, action]
        return joint.logsumexp(-1).exp()

    def condition(self, log_belief, state, action, outcome):
        """Return normalized log model weights after an observed event."""
        state, action, outcome = self._indices(state, action, outcome)
        joint = self._belief(log_belief) + self.log_likelihood[state, action, outcome]
        evidence = joint.logsumexp(-1, keepdim=True)
        if not torch.isfinite(evidence).all():
            raise ValueError("observed outcome is impossible under this belief")
        return joint - evidence

    def plan(self, log_belief, state, horizon, gamma=1.0):
        """Return all action values for a positive number of remaining decisions.

        The exact tree grows exponentially in horizon. Vectorize over histories,
        including zero-probability branches whose continuation has zero weight.
        """
        if not isinstance(horizon, int) or horizon < 1 or not 0 <= gamma <= 1:
            raise ValueError("expected positive integer horizon and gamma in [0,1]")
        state, = self._indices(state)
        return self._plan(self._belief(log_belief), state, horizon, gamma)

    def _plan(self, log_belief, state, horizon, gamma):
        joint = log_belief[..., None, None, :] + self.log_likelihood[state]
        evidence = joint.logsumexp(-1)
        value = self.reward[state]
        if horizon > 1 and gamma:
            # Leave the prior on unreachable branches to avoid -inf minus -inf.
            reachable = evidence.isfinite().unsqueeze(-1)
            posterior = torch.where(reachable, joint, log_belief[..., None, None, :])
            posterior = posterior - evidence.masked_fill(~reachable.squeeze(-1), 0).unsqueeze(-1)
            future = self._plan(posterior, self.successor[state], horizon - 1, gamma)
            value = value + gamma * future.amax(-1).masked_fill(self.terminated[state], 0)
        return (evidence.exp() * value).sum(-1)
