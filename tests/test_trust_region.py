"""Contract of cleanrl/shared/trust_region.py (lead-explore's mw_explore v7/v8 solve, shared): lands in
[0.5, 2] x budget from proposals 1e8-1e31x over budget, through a fp32 noise floor and for super-/sub-quadratic and
exponential-in-scale KLs; never jumps toward scale 1 on a failed landing; isolates bad agents; v13's gradient;
float64 Beta KL below the fp32 floor; bitwise identical to the explore v8 copy."""
import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.distributions import Beta

from cleanrl.shared import trust_region as TR

DEVICE = torch.device("cuda")
BUDGET = 0.01


def per_agent(fn):
    return lambda scale: fn(torch.arange(scale.shape[0], device=scale.device), scale.double())


def solve(kl_at, rows):
    full = kl_at(torch.ones(rows, dtype=torch.float64, device=DEVICE)).double()
    return TR.solve_trust_scale(kl_at, full, BUDGET, ~full.isfinite())


def in_band(kl):
    return bool(((kl >= 0.5 * BUDGET) & (kl <= 2.0 * BUDGET)).all())


def curved(c):
    """Per agent: quadratic, saturating, quartic (first rescale lands ~1e-14, below the fp32 floor), quadratic
    under budget, s^1.5; the true KL below 1e-7 reads as fp32 closed-form noise (-2.3e-8)."""
    def kl(agent, s):
        true = torch.stack((c * s ** 2, c * s ** 2 / (1.0 + 30.0 * s), c * s ** 4, c * s ** 2,
                            c * s ** 1.5))[agent, agent]
        return torch.where(true < 1e-7, torch.full_like(true, -2.3e-8), true)
    return per_agent(kl)


CURVED = torch.tensor([1e8, 3e3, 1e12, 0.5, 1e14], dtype=torch.float64) * BUDGET


def test_quadratic_kl_from_1e8_to_1e31_over_budget_lands_on_budget():
    c = torch.logspace(8, 31, 24, dtype=torch.float64, device=DEVICE) * BUDGET
    scale, fired, written = solve(lambda s: c * s.double() ** 2, len(c))
    assert in_band(written) and not fired.any()
    torch.testing.assert_close(written, torch.full_like(written, BUDGET))


def test_fp32_noise_floor_and_curved_kls_land_in_band_and_never_jump_to_one():
    scale, fired, written = solve(curved(CURVED.to(DEVICE)), 5)
    keep = torch.tensor([True, True, True, False, True], device=DEVICE)
    assert in_band(written[keep]), written
    assert fired[2] and not fired[0] and scale[2] < 1e-2  # safeguard on the noise-floor agent, no jump to 1
    assert scale[3] == 1.0 and float(written[3]) == pytest.approx(0.5 * BUDGET)  # under budget: untouched


def test_exponential_in_scale_kl_lands_in_band():
    # A log-gain step: KL exponential in the scale, >1e6x over budget (finite) at s = 1.
    k = torch.tensor([10.0, 12.0], dtype=torch.float64, device=DEVICE)
    kl_at = lambda s: 1e-3 * (torch.exp(k * s.double()) - 1).square()  # noqa: E731
    assert float(kl_at(torch.ones(2, device=DEVICE)).min()) > 1e6 * BUDGET
    _, _, written = solve(kl_at, 2)
    assert in_band(written)


def test_nonfinite_full_kl_isolates_the_agent_with_scale_zero():
    k = torch.tensor([10.0, 800.0], dtype=torch.float64, device=DEVICE)  # exp(800)^2 overflows
    kl_at = lambda s: 1e-3 * (torch.exp(k * s.double()) - 1).square()  # noqa: E731
    scale, _, written = solve(kl_at, 2)
    assert scale[1] == 0 and float(written[1]) == 0 and in_band(written[:1])


def test_bad_agents_get_zero_and_the_gradient_is_v13s():
    p = torch.tensor([1e4 * BUDGET, 1e6 * BUDGET], dtype=torch.float64, device=DEVICE, requires_grad=True)
    kl_at = per_agent(lambda agent, s: p[agent] * s ** 2)
    full = kl_at(torch.ones(2, device=DEVICE))
    scale, fired, _ = TR.solve_trust_scale(kl_at, full, BUDGET, torch.tensor([False, True], device=DEVICE))
    assert scale[1] == 0 and not fired.any()
    scale[0].backward()
    expected = -0.5 * math.sqrt(BUDGET) * float(p[0].detach()) ** -1.5  # d sqrt(budget / p) / dp
    assert float(p.grad[0]) == pytest.approx(expected, rel=1e-6)


def test_float64_beta_kl_resolves_kls_below_the_fp32_floor():
    a = torch.rand(4096, device=DEVICE) * 20 + 1.5
    b = torch.rand(4096, device=DEVICE) * 20 + 1.5
    a2, b2 = a * (1 + 1e-5), b * (1 - 1e-5)
    ours = TR.beta_kl(a, b, a2, b2)
    ref = torch.distributions.kl_divergence(Beta(a.double(), b.double()), Beta(a2.double(), b2.double()))
    fp32 = torch.distributions.kl_divergence(Beta(a, b), Beta(a2, b2))
    assert ours.dtype == torch.float64 and torch.allclose(ours, ref, rtol=1e-4, atol=1e-16)
    assert ((fp32.double() - ref).abs() / ref).max() > 1e-2  # the floor this fixes


def test_nonfinite_rows_and_isolation():
    state = {"w": torch.randn(4, 3, 5, device=DEVICE), "g": torch.randn(4, 7, device=DEVICE)}
    state["w"][1, 2, 3] = math.nan
    state["g"][3, 0] = math.inf
    bad = TR.nonfinite_rows(list(state.values()), 4)
    assert bad.tolist() == [False, True, False, True]
    out = TR.isolate_rows(state, bad, {k: torch.zeros_like(v) for k, v in state.items()})
    for k in state:
        assert torch.equal(out[k][[0, 2]], state[k][[0, 2]]) and not out[k][[1, 3]].any()


def test_bitwise_identical_to_the_explore_v8_solve():
    v8 = load("mw_explore_v8")
    kl_at = curved(CURVED.to(DEVICE))
    full = kl_at(torch.ones(5, device=DEVICE))
    bad = torch.tensor([False, False, False, False, True], device=DEVICE)
    ours = TR.solve_trust_scale(kl_at, full, BUDGET, bad)
    theirs = v8.solve_trust_scale(kl_at, full, BUDGET, bad)
    for a, b in zip(ours, theirs):
        assert torch.equal(a, b)


def test_known_limit_a_budget_scale_below_the_bisection_floor_is_written_at_1e12():
    # Pinned so a change is deliberate: s^1.5 KL 1e20x over budget needs s ~ 2e-14 < 1e-12; steps 1-2 miss the
    # band and the bisection returns its floor, 1e-12, where the KL is 100x budget (above the 2x guarantee).
    kl_at = lambda s: 1e20 * BUDGET * s.double() ** 1.5  # noqa: E731
    scale, fired, written = solve(kl_at, 1)
    assert fired.all() and float(scale) == pytest.approx(1e-12) and float(written) > 2 * BUDGET


def load(name):
    path = Path(__file__).resolve().parents[1] / f"cleanrl/meta_writer/ppo_continuous_action_{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_tr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalized_cases():
    """Normalized-proposal KLs (scale 1 = PROBE_RMS): quadratic over/under budget, quartic, saturating, a fp32
    noise floor below 1e-7, and one nonfinite beyond s = 0.5."""
    c = torch.tensor([3.0, 1e-4, 50.0, 2.0, 1e-3, 40.0], dtype=torch.float64, device=DEVICE) * BUDGET

    def kl(agent, s):
        true = torch.stack((c * s ** 2, c * s ** 2, c * s ** 4, c * s ** 2 / (1 + 3 * s), c * s ** 2,
                            torch.where(s > 0.5, torch.full_like(s, math.inf), c * s ** 2)))[agent, agent]
        return torch.where(true < 1e-7, torch.full_like(true, -2.3e-8), true)
    return per_agent(kl)


def test_normalized_solve_lands_in_band_or_at_max_scale():
    kl_at = normalized_cases()
    scale, info = TR.solve_normalized_trust(kl_at, BUDGET, torch.ones(6, dtype=torch.float64, device=DEVICE))
    written = info["written_kl"]
    at_max = scale >= TR.MAX_SCALE
    assert bool(((written <= 2 * BUDGET) & ((written >= 0.5 * BUDGET) | at_max)).all()), (scale, written)
    assert at_max[1] and not at_max[0]


def test_normalized_solve_is_bitwise_mw_min_v1():
    mw_min = load("mw_min_v1")
    assert (mw_min.PROBE_RMS, mw_min.MAX_SCALE) == (TR.PROBE_RMS, TR.MAX_SCALE)
    kl_at = normalized_cases()
    ones = torch.ones(6, dtype=torch.float64, device=DEVICE)
    ours, ours_info = TR.solve_normalized_trust(kl_at, BUDGET, ones)
    theirs, theirs_info = mw_min.solve_trust(kl_at, BUDGET, ones)
    assert torch.equal(ours, theirs)
    for key in ours_info:
        assert torch.equal(ours_info[key], theirs_info[key])
    flat = torch.randn(3, 50, device=DEVICE)
    unit, size = TR.normalize_proposal(flat)
    torch.testing.assert_close((unit.square().mean(1)).sqrt(), torch.full((3,), TR.PROBE_RMS, device=DEVICE))


def test_v2_removes_the_floor_limit_and_otherwise_matches_v1():
    kl_at = lambda s: 1e20 * BUDGET * s.double() ** 1.5  # noqa: E731
    full = kl_at(torch.ones(1, device=DEVICE))
    scale, fired, written = TR.solve_trust_scale_v2(kl_at, full, BUDGET, torch.zeros(1, dtype=torch.bool, device=DEVICE))
    assert fired.all() and in_band(written) and float(scale) < 1e-12
    c = torch.logspace(8, 31, 24, dtype=torch.float64, device=DEVICE) * BUDGET
    q = lambda s: c * s.double() ** 2  # noqa: E731
    full = q(torch.ones(24, device=DEVICE))
    bad = torch.zeros(24, dtype=torch.bool, device=DEVICE)
    for a, b in zip(TR.solve_trust_scale(q, full, BUDGET, bad), TR.solve_trust_scale_v2(q, full, BUDGET, bad)):
        assert torch.equal(a, b)
    scale, fired, written = TR.solve_trust_scale_v2(curved(CURVED.to(DEVICE)), curved(CURVED.to(DEVICE))(
        torch.ones(5, device=DEVICE)), BUDGET, torch.zeros(5, dtype=torch.bool, device=DEVICE))
    keep = torch.tensor([True, True, True, False, True], device=DEVICE)
    assert in_band(written[keep])
