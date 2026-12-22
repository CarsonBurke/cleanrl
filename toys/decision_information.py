"""Exact arithmetic certificates for finite-horizon information and choice.

Run with Python. These are small rational identities, with no sampling,
training, tensor computation or benchmark dependencies.
"""

from fractions import Fraction as F
from functools import lru_cache


def dot(weights, values):
    return sum(w * v for w, v in zip(weights, values, strict=True))


def information_value(prior, plans, signals):
    """Expected gain from revising a plan, given a specified observation channel.

    Each plan is a vector of expected payoffs by world. Each signal row is
    P(signal | world). Signals may inform which plan to use, but cannot change
    its conditional payoff within a world. Include payoff-relevant state in
    the world when necessary.
    """
    if not plans or not signals:
        raise ValueError("Require at least one plan and one signal")
    assert sum(prior) == 1 and min(prior) >= 0
    assert all(sum(column) == 1 and min(column) >= 0 for column in zip(*signals, strict=True))
    incumbent = max(plans, key=lambda plan: dot(prior, plan))
    gain = F(0)
    for likelihood in signals:
        # Unnormalized posterior weights already include the signal probability.
        joint = tuple(p * l for p, l in zip(prior, likelihood, strict=True))
        gain += max(dot(joint, plan) for plan in plans) - dot(joint, incumbent)
    return gain


@lru_cache(None)
def choice_values(p, prior, safe, pulls):
    """First-action values against one Bernoulli arm with finite support."""
    if pulls == 0:
        return F(0), F(0)
    commit = safe + max(choice_values(p, prior, safe, pulls - 1))
    sample = dot(prior, p)
    for likelihood in (p, tuple(1 - x for x in p)):
        mass = dot(prior, likelihood)
        if mass:
            posterior = tuple(w * l / mass for w, l in zip(prior, likelihood, strict=True))
            sample += mass * max(choice_values(p, posterior, safe, pulls - 1))
    return commit, sample


def switch_law(p, prior, safe, remaining):
    """Signal mass and gain over a safe incumbent with the same future horizon."""
    assert max(choice_values(p, prior, safe, remaining)) == remaining * safe
    result = []
    for likelihood in (p, tuple(1 - x for x in p)):
        mass = dot(prior, likelihood)
        if mass:
            posterior = tuple(w * l / mass for w, l in zip(prior, likelihood, strict=True))
            value = max(choice_values(p, posterior, safe, remaining))
            result.append((mass, value - remaining * safe))
    return tuple(result)


def two_pull_scores(safe):
    """Independent Beta arms. Subtract the last pull's safe payoff from all values."""
    scores = [safe]
    for a, b in ((F(1), F(2, 3)), (F(11, 40), F(9, 40))):
        mean = a / (a + b)
        assert safe >= mean
        after_success = (a + 1) / (a + b + 1)
        scores.append(mean + mean * max(0, after_success - safe))
    return tuple(scores)


def verify():
    left = (F(0), F(3, 4)), (F(1, 3), F(2, 3))
    right = (F(1, 4), F(1)), (F(2, 3), F(1, 3))
    for p, prior in (left, right):
        mean = dot(prior, p)
        assert mean == F(1, 2)
        assert dot(prior, [(x - mean) ** 2 for x in p]) == F(1, 8)
    safe = F("0.64")
    assert choice_values(*left, safe, 3) == (F("1.92"), F("1.89"))
    assert choice_values(*right, safe, 3) == (F("1.92"), F("1.93875"))

    half = F(1, 2)
    immediate = ((half, F(".11")), (half, F(0)))
    assert switch_law(*left, safe, 1) == switch_law(*right, safe, 1) == immediate
    assert switch_law(*left, safe, 2) == ((half, F(".22")), (half, F(0)))
    assert switch_law(*right, safe, 2) == ((half, F(".3175")), (half, F(0)))

    assert two_pull_scores(F(".62")) == (F(".62"), F(".678"), F(".6765"))
    assert two_pull_scores(F(".655")) == (F(".655"), F(".657"), F(".65725"))

    # Same possible continuations, same oracle value. Only observation quality varies.
    prior = (F(1, 2), F(1, 2))
    plans = ((1, 0), (0, 1))
    for accuracy in (F(1, 2), F(3, 4), F(1)):
        channel = ((accuracy, 1 - accuracy), (1 - accuracy, accuracy))
        assert information_value(prior, plans, channel) == accuracy - F(1, 2)


if __name__ == "__main__":
    verify()
    print("Verified moment and revision aliasing, preference reversal and the value of three observation channels.")
