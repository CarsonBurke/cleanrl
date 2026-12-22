"""qsd_opt_v1 trust-step wiring: the W_mix line search, its distillation descent, the
per-metric defaults and the host index schedule (CUDA, float64)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
DTYPE = torch.float64
TRAINER_PATH = Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_opt_v1.py"


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    spec = importlib.util.spec_from_file_location("qsd_opt_v1_trust", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toy(gen, n=256, d=6, low=25.0, high=125.0):
    """Logit leaves through the softplus Beta head, near conc 150 (the late regime)."""
    logits = torch.empty(n, 2 * d, device=DEVICE, dtype=DTYPE).uniform_(low, high, generator=gen)

    def concentrations(weights):
        return 1.0 + F.softplus(weights[0])

    return logits, concentrations


@pytest.mark.parametrize("target", [1e-5, 1e-3, 0.015])
def test_wmix_line_search_hits_target_divergence(mod, target):
    gen = torch.Generator(device=DEVICE).manual_seed(61)
    logits, concentrations = _toy(gen)
    n, d = logits.shape[0], logits.shape[1] // 2
    alpha0, beta0 = concentrations((logits,)).chunk(2, -1)
    # Exact natural direction in logit space: per (s, j) solve (J'WJ) x = g with J = diag(sigmoid).
    aa, bb, cross = mod.wmix_blocks(alpha0, beta0)
    ja, jb = torch.sigmoid(logits[:, :d]), torch.sigmoid(logits[:, d:])
    g = torch.randn(n, 2 * d, device=DEVICE, dtype=DTYPE, generator=gen)
    m00, m11, m01 = aa * ja * ja, bb * jb * jb, cross * ja * jb
    det = m00 * m11 - m01 * m01
    ga, gb = g[:, :d], g[:, d:]
    direction = torch.cat(((m11 * ga - m01 * gb) / det, (m00 * gb - m01 * ga) / det), -1)
    xa, xb = direction[:, :d], direction[:, d:]
    quadratic = float((m00 * xa * xa + 2 * m01 * xa * xb + m11 * xb * xb).sum() / n)

    def measure(scale):
        alpha, beta = concentrations((logits + scale * direction,)).chunk(2, -1)
        return mod.joint_divergence("wmix", alpha0, beta0, alpha, beta)

    limit = target - 1e-6 * min(target, 1e-3)
    scale, attempts = mod.divergence_line_search(measure, 0.0, limit, quadratic, backtracks=12, refinements=8)
    assert scale is not None and attempts
    reached = measure(scale)
    assert reached <= limit
    assert reached >= 0.98 * limit, (reached, limit, attempts)
    # The 0.5 d'Wd model must be near exact in W_mix units at this radius (first proposal).
    first = attempts[0]["divergence"]
    assert abs(first / limit - 1) < (0.05 if target <= 1e-3 else 0.5)


def test_wmix_line_search_respects_distill_offset(mod):
    """The budget is limit - start: a distilled start shrinks the step, never the limit."""
    gen = torch.Generator(device=DEVICE).manual_seed(67)
    logits, concentrations = _toy(gen, low=0.5, high=5.0)
    alpha0, beta0 = concentrations((logits,)).chunk(2, -1)
    offset = 0.01 * torch.randn(logits.shape, device=DEVICE, dtype=DTYPE, generator=gen)
    direction = torch.randn(logits.shape, device=DEVICE, dtype=DTYPE, generator=gen)

    def measure(scale):
        alpha, beta = concentrations((logits + offset + scale * direction,)).chunk(2, -1)
        return mod.joint_divergence("wmix", alpha0, beta0, alpha, beta)

    start, limit = measure(0.0), 0.01
    assert 0 < start < limit
    # A far too small quadratic forces backtracking; a 10x too large one forces expansion.
    scale, attempts = mod.divergence_line_search(measure, start, limit, 1e-4, backtracks=12, refinements=10)
    assert scale is not None and attempts[0]["phase"] == "backtrack" and attempts[0]["divergence"] > limit
    assert 0.97 * limit <= measure(scale) <= limit
    fitted = 2 * (limit - start) / scale**2
    scale, attempts = mod.divergence_line_search(measure, start, limit, 10 * fitted, backtracks=12, refinements=10)
    assert scale is not None and any(attempt["phase"] == "expand" for attempt in attempts)
    assert 0.97 * limit <= measure(scale) <= limit


def test_wmix_descent_is_exact_negative_gradient(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(71)
    logits, concentrations = _toy(gen, n=64, low=0.2, high=60.0)
    old_alpha, old_beta = concentrations((logits + 0.3 * torch.randn(logits.shape, device=DEVICE, dtype=DTYPE, generator=gen),)).chunk(2, -1)
    alpha, beta = concentrations((logits,)).chunk(2, -1)
    descent = mod.wmix_descent(concentrations, (logits,), alpha, beta, old_alpha, old_beta)
    leaf = logits.clone().requires_grad_(True)
    a1, b1 = concentrations((leaf,)).chunk(2, -1)
    objective = mod.wmix_divergence(old_alpha, old_beta, a1, b1).sum(-1).mean()
    (grad,) = torch.autograd.grad(objective, leaf)
    torch.testing.assert_close(descent, -grad.flatten(), rtol=1e-10, atol=1e-13)


def test_fisher_divergence_matches_exact_beta_kl(mod):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import exact_beta_kl

    gen = torch.Generator(device=DEVICE).manual_seed(73)
    a0, b0, a1, b1 = (1.1 + 80 * torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) for _ in range(4))
    assert mod.joint_divergence("fisher", a0, b0, a1, b1) == float(exact_beta_kl(a0, b0, a1, b1))


def test_metric_defaults_and_distill_ratio(mod):
    def args(metric, **overrides):
        base = dict(base_metric=metric, actor_kl_target=None, trust_min_kl=None, trust_max_kl=None,
                    zs_distill_budget=None, actor_kl_margin=1e-6, actor_fisher_damping=None)
        base.update(overrides)
        return mod.resolve_metric_defaults(SimpleNamespace(**base))

    w = args("wmix")
    assert (w.actor_kl_target, w.trust_min_kl, w.trust_max_kl) == (0.015, 1e-5, 0.25)
    assert math.isclose(w.zs_distill_budget / w.actor_kl_target, 0.008 / 0.03)
    f = args("fisher")
    assert (f.actor_kl_target, f.trust_min_kl, f.trust_max_kl) == (0.03, 0.005, 0.5)
    assert math.isclose(f.zs_distill_budget, 0.008)
    assert (f.actor_fisher_damping, w.actor_fisher_damping) == (1e-3, 1e-5)
    with pytest.raises(ValueError):
        args("wmix", actor_kl_margin=1e-5)


def test_host_schedule_is_zero_sum_and_redraws_only_reset_rows(mod):
    schedule = mod.GaussianIndexSchedule(16, 8, seed=3)
    assert schedule.z.shape == (16, 8) and schedule.z.dtype == np.float32
    assert np.abs(schedule.z.sum(-1)).max() < 1e-5
    before = schedule.z.copy()
    reset = np.zeros(16, dtype=bool)
    reset[[2, 9]] = True
    schedule.redraw(reset)
    assert np.array_equal(schedule.z[~reset], before[~reset])
    assert not np.allclose(schedule.z[reset], before[reset])
    assert np.abs(schedule.z.sum(-1)).max() < 1e-5


def test_host_index_head_matches_device_for_continuous_z(mod):
    torch.manual_seed(5)
    head = mod.IndexHead(40, 8, 64, 12)
    torch.nn.init.normal_(head.out.weight, std=0.1)
    joint = torch.randn(16, 40)
    z = torch.from_numpy(mod.GaussianIndexSchedule(16, 8, seed=7).z)
    host = mod.host_index_logits(head.host_parameters(), joint.numpy(), z.numpy())
    with torch.no_grad():
        device = head(joint, z).numpy()
        odd = head(joint, -z).numpy()
    np.testing.assert_allclose(host, device, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(odd, -device, rtol=1e-6, atol=1e-6)


def test_cli_defaults_resolve_and_validate(mod):
    import tyro

    args = mod.validate_args(mod.resolve_metric_defaults(tyro.cli(mod.Args, args=[])))
    assert args.base_metric == "wmix" and args.actor_kl_target == 0.015 and args.env_id == "HalfCheetah-v4"
    args = mod.validate_args(mod.resolve_metric_defaults(tyro.cli(mod.Args, args=["--base-metric", "fisher"])))
    assert args.actor_kl_target == 0.03 and args.trust_min_kl == 0.005
