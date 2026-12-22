"""qsd_opt_v3 (repointed copy of test_qsd_opt_v2.py) — qsd_opt_v2: opt_v1's continuous-index contracts and trust-step wiring (W_mix removed,
Fisher/KL only), and v8-style speedups checked against qsd_opt_v1 --base-metric fisher
(CUDA). The span/c_cal/schedule tests are ported from tests/test_qsd_opt_v1*.py."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import cleanrl.ppo_continuous_action_qsd_opt_v3 as v2_module
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
DTYPE = torch.float64


@pytest.fixture(autouse=True)
def cuda_only():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    return v2_module

def _zero_sum_orthonormal_basis(k: int, device, dtype) -> torch.Tensor:
    """Helmert orthonormal basis U of shape (K-1, K): U @ 1 = 0, U @ U.T = I_{K-1}, U.T @ U = I_K - 11'/K."""
    rows = []
    for r in range(1, k):
        v = torch.zeros(k, device=device, dtype=dtype)
        v[:r] = 1.0
        v[r] = -float(r)
        v /= math.sqrt(r * (r + 1))
        rows.append(v)
    return torch.stack(rows, 0)


def _sample_cov_unbiased(q: torch.Tensor) -> torch.Tensor:
    """Unbiased (K-1) sample covariance across heads for q of shape (N, K) -> (N, N)."""
    centered = q - q.mean(-1, keepdim=True)
    return (centered @ centered.T) / (q.shape[-1] - 1)


def test_centered_gaussian_z_exact_covariance_and_zero_sum(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    for k in (2, 4, 8):
        m = 200_000
        z = mod.sample_centered_gaussian_z((m,), k, device=DEVICE, dtype=DTYPE, generator=gen)
        assert z.shape == (m, k)
        assert z.sum(-1).abs().max() < 1e-10  # v3: the sphere rescale amplifies fp64 rounding
        # v3 sphere normalization: every draw sits at ||z|| = sqrt(K-1) (no tails).
        torch.testing.assert_close(z.norm(dim=-1), torch.full((m,), math.sqrt(k - 1), device=DEVICE, dtype=DTYPE), rtol=0, atol=1e-12)
        # Exact population covariance of u - mean(u) is I_K - (1/K) 11^T (NO K/(K-1) rescaling!).
        emp_cov = (z.T @ z) / m
        expected = torch.eye(k, device=DEVICE, dtype=DTYPE) - torch.full((k, k), 1.0 / k, device=DEVICE, dtype=DTYPE)
        torch.testing.assert_close(emp_cov, expected, rtol=0, atol=0.015)


def test_continuous_span_exact_mean_antithetic_and_joint_covariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    n = 24
    for k in (2, 4, 8):
        q = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen) * 7.0 + 13.0
        q_bar = q.mean(-1)
        cov_ens = _sample_cov_unbiased(q)
        basis = _zero_sum_orthonormal_basis(k, DEVICE, DTYPE)  # (K-1, K)
        for c_cal in (0.7, 2.3):
            # Zero index reproduces exact Qbar.
            z0 = torch.zeros(n, k, device=DEVICE, dtype=DTYPE)
            torch.testing.assert_close(mod.continuous_span_q(q, z0, c_cal), q_bar, rtol=0, atol=1e-12)
            # Antithetic symmetry: 0.5 * (Q_{+z} + Q_{-z}) == Qbar identically.
            z = mod.sample_centered_gaussian_z((n,), k, device=DEVICE, dtype=DTYPE, generator=gen)
            qp = mod.continuous_span_q(q, z, c_cal)
            qm = mod.continuous_span_q(q, -z, c_cal)
            torch.testing.assert_close(0.5 * (qp + qm), q_bar, rtol=0, atol=1e-12)
            # Exact analytical population covariance via orthonormal basis of {z : sum z = 0}:
            # since z = basis^T xi with xi ~ N(0, I_{K-1}), Cov_z(Q_z) = sum_r (Q_{u_r} - Qbar)(Q_{u_r} - Qbar)^T.
            q_basis = mod.continuous_span_q(q[None], basis[:, None], c_cal)  # (K-1, N)
            dev = q_basis - q_bar[None]
            exact_cov = dev.T @ dev
            torch.testing.assert_close(exact_cov, (c_cal**2) * cov_ens, rtol=1e-12, atol=1e-12)
            # Monte-Carlo covariance check with random centered z draws.
            m = 80_000
            zm = mod.sample_centered_gaussian_z((m,), k, device=DEVICE, dtype=DTYPE, generator=gen)
            q_mc = mod.continuous_span_q(q[None], zm[:, None], c_cal)  # (M, N)
            q_mc_centered = q_mc - q_bar[None]
            mc_cov = (q_mc_centered.T @ q_mc_centered) / m
            torch.testing.assert_close(mc_cov, (c_cal**2) * cov_ens, rtol=0.03, atol=0.03 * float(cov_ens.diag().max()) * (c_cal**2))


def test_continuous_span_weights_sum_one_and_state_shift_invariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(23)
    n, k = 32, 8
    # Even uncentered z must produce weights summing to 1 (defensive centering in continuous_span_weights).
    raw_z = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen) + 5.0
    w = mod.continuous_span_weights(raw_z, 1.9)
    torch.testing.assert_close(w.sum(-1), torch.ones(n, device=DEVICE, dtype=DTYPE), rtol=0, atol=1e-12)
    q1 = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen)
    q2 = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen)
    shift = torch.randn(n, 1, device=DEVICE, dtype=DTYPE, generator=gen) * 100.0
    # Shared state offset shifts Q_z by +shift and cancels identically in any action contrast Q_z(a1) - Q_z(a2).
    qz1 = mod.continuous_span_q(q1, raw_z, 1.9)
    qz1_s = mod.continuous_span_q(q1 + shift, raw_z, 1.9)
    torch.testing.assert_close(qz1_s - qz1, shift.squeeze(-1), rtol=1e-12, atol=1e-11)
    diff_raw = mod.continuous_span_q(q1, raw_z, 1.9) - mod.continuous_span_q(q2, raw_z, 1.9)
    diff_shifted = mod.continuous_span_q(q1 + shift, raw_z, 1.9) - mod.continuous_span_q(q2 + shift, raw_z, 1.9)
    torch.testing.assert_close(diff_shifted, diff_raw, rtol=1e-12, atol=1e-11)


def test_continuous_span_action_gradient_covariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(29)
    n, k, d = 16, 8, 6
    c_cal = 2.15
    w_lin = torch.randn(k, d, device=DEVICE, dtype=DTYPE, generator=gen)
    w_quad = torch.randn(k, d, device=DEVICE, dtype=DTYPE, generator=gen) * 0.3
    actions = (torch.rand(n, d, device=DEVICE, dtype=DTYPE, generator=gen) * 2 - 1).requires_grad_(True)

    def eval_heads(a):
        return (a[:, None] * w_lin[None]).sum(-1) + (a[:, None].square() * w_quad[None]).sum(-1)

    q = eval_heads(actions)  # (N, K)
    # Reference per-head action gradients (N, K, d)
    g_heads = torch.stack([torch.autograd.grad(q[:, h].sum(), actions, retain_graph=True)[0] for h in range(k)], 1)
    g_centered = g_heads - g_heads.mean(1, keepdim=True)
    ref_g_cov = torch.einsum("nki,nkj->nij", g_centered, g_centered) / (k - 1)

    # Exact gradient covariance of Q_z^cal over the (K-1) zero-sum orthonormal basis
    basis = _zero_sum_orthonormal_basis(k, DEVICE, DTYPE)
    g_bar = g_heads.mean(1)
    g_basis = []
    for r in range(k - 1):
        zr = basis[r].expand(n, -1)
        qr = mod.continuous_span_q(eval_heads(actions), zr, c_cal)
        (gr,) = torch.autograd.grad(qr.sum(), actions)
        g_basis.append(gr - g_bar)
    g_basis = torch.stack(g_basis, 1)  # (N, K-1, d)
    span_g_cov = torch.einsum("nri,nrj->nij", g_basis, g_basis)
    torch.testing.assert_close(span_g_cov, (c_cal**2) * ref_g_cov, rtol=1e-12, atol=1e-12)


def test_gain_c_cal_invariance_and_step_size_invariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(31)
    n = 512
    c_true = 2.35
    # Exact recovery across varying Q-scales (a_t) and step sizes (r_t)
    num, den = 0.0, 0.0
    for step_idx in range(1, 25):
        a_t = 0.4 + 0.3 * step_idx
        r_t = 0.05 + 0.04 * (step_idx % 5)
        sigma = (torch.rand(n, device=DEVICE, dtype=DTYPE, generator=gen) + 0.1) * r_t * a_t
        # Construct delta_g with exact RMS(delta_g) == c_true * RMS(sigma)
        raw_err = torch.randn(n, device=DEVICE, dtype=DTYPE, generator=gen)
        raw_err = raw_err - raw_err.mean()  # v3 c_cal centers delta_g per rollout
        delta_g = raw_err * (c_true * sigma.square().mean().sqrt() / raw_err.square().mean().sqrt())
        num, den, c_cal = mod.gain_c_cal_update(num, den, delta_g, sigma, a_t, decay=0.9)
    assert abs(c_cal - c_true) < 1e-12

    # Double invariance: (1) Q -> 37 Q leaves c_cal unchanged; (2) sigma -> 19 sigma scales c_cal by 1/19
    sigma = torch.rand(n, device=DEVICE, dtype=DTYPE, generator=gen) + 0.2
    delta_g = torch.randn(n, device=DEVICE, dtype=DTYPE, generator=gen) * 0.7
    a_t = 1.7
    _, _, c_base = mod.gain_c_cal_update(0.0, 0.0, delta_g, sigma, a_t)
    _, _, c_q37 = mod.gain_c_cal_update(0.0, 0.0, 37.0 * delta_g, 37.0 * sigma, 37.0 * a_t)
    _, _, c_s19 = mod.gain_c_cal_update(0.0, 0.0, delta_g, 19.0 * sigma, a_t)
    assert abs(c_q37 - c_base) < 1e-12
    assert abs(19.0 * c_s19 - c_base) < 1e-12


def test_continuous_span_matches_k2_twin(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(37)
    n = 32
    q = torch.randn(n, 2, device=DEVICE, dtype=DTYPE, generator=gen) * 5.0
    basis = _zero_sum_orthonormal_basis(2, DEVICE, DTYPE)  # (1, 2) = [1/sqrt(2), -1/sqrt(2)]
    q_b = mod.continuous_span_q(q, basis.expand(n, -1), 1.0)
    var_span = (q_b - q.mean(-1)).square()
    # Unbiased K-1=1 sample variance of two values (q0, q1) is 0.5 * (q0 - q1)^2.
    expected = 0.5 * (q[:, 0] - q[:, 1]).square()
    torch.testing.assert_close(var_span, expected, rtol=1e-12, atol=1e-12)



def _toy(gen, n=256, d=6, low=25.0, high=125.0):
    """Logit leaves through the softplus Beta head, near conc 150 (the late regime)."""
    logits = torch.empty(n, 2 * d, device=DEVICE, dtype=DTYPE).uniform_(low, high, generator=gen)

    def concentrations(weights):
        return 1.0 + F.softplus(weights[0])

    return logits, concentrations


@pytest.mark.parametrize("target", [1e-5, 1e-3, 0.015])
def test_kl_line_search_hits_target_divergence(mod, target):
    gen = torch.Generator(device=DEVICE).manual_seed(61)
    logits, concentrations = _toy(gen)
    n, d = logits.shape[0], logits.shape[1] // 2
    alpha0, beta0 = concentrations((logits,)).chunk(2, -1)
    # Exact natural direction in logit space: per (s, j) solve (J'WJ) x = g with J = diag(sigmoid).
    aa, bb, cross = mod.fisher_blocks(alpha0, beta0)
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
        return mod.joint_divergence(alpha0, beta0, alpha, beta)

    limit = target - 1e-6 * min(target, 1e-3)
    scale, attempts = mod.divergence_line_search(measure, 0.0, limit, quadratic, backtracks=12, refinements=8)
    assert scale is not None and attempts
    reached = measure(scale)
    assert reached <= limit
    assert reached >= 0.98 * limit, (reached, limit, attempts)
    # The 0.5 d'Wd model must be near exact in W_mix units at this radius (first proposal).
    first = attempts[0]["divergence"]
    assert abs(first / limit - 1) < (0.05 if target <= 1e-3 else 0.5)


def test_kl_line_search_respects_distill_offset(mod):
    """The budget is limit - start: a distilled start shrinks the step, never the limit."""
    gen = torch.Generator(device=DEVICE).manual_seed(67)
    logits, concentrations = _toy(gen, low=0.5, high=5.0)
    alpha0, beta0 = concentrations((logits,)).chunk(2, -1)
    offset = 0.01 * torch.randn(logits.shape, device=DEVICE, dtype=DTYPE, generator=gen)
    direction = torch.randn(logits.shape, device=DEVICE, dtype=DTYPE, generator=gen)

    def measure(scale):
        alpha, beta = concentrations((logits + offset + scale * direction,)).chunk(2, -1)
        return mod.joint_divergence(alpha0, beta0, alpha, beta)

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



def test_divergence_matches_exact_beta_kl(mod):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import exact_beta_kl

    gen = torch.Generator(device=DEVICE).manual_seed(73)
    a0, b0, a1, b1 = (1.1 + 80 * torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) for _ in range(4))
    assert mod.joint_divergence(a0, b0, a1, b1) == float(exact_beta_kl(a0, b0, a1, b1))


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



def test_cli_defaults_validate(mod):
    import tyro

    args = mod.validate_args(mod.check_trust_args(tyro.cli(mod.Args, args=[])))
    assert not hasattr(args, "base_metric") and args.behavior == "sample" and args.env_id == "HalfCheetah-v4"
    assert (args.actor_kl_target, args.trust_min_kl, args.trust_max_kl) == (0.03, 0.005, 0.5)
    assert args.zs_distill_budget == 0.008 and args.actor_fisher_damping == 1e-3
    with pytest.raises(ValueError):
        mod.check_trust_args(tyro.cli(mod.Args, args=["--actor-kl-margin", "0.01"]))


# ---------------------------------------------------------------------------
# v8-style speedups against qsd_opt_v1 (--base-metric fisher), continuous z
# ---------------------------------------------------------------------------
import gymnasium as gym  # noqa: E402
import tyro  # noqa: E402
from torch.distributions import Beta  # noqa: E402

v1 = pytest.importorskip("cleanrl.ppo_continuous_action_qsd_opt_v1")
v2 = pytest.importorskip("cleanrl.ppo_continuous_action_qsd_opt_v3")
FLAGS = ["--num-envs", "4", "--num-steps", "256", "--no-compile", "--target", "ens_pess"]
C_CAL = 1.3


def build(module, seed=0, concentration=0.0, minibatch=256):
    flags = FLAGS + ["--actor-gradient-batch-size", str(minibatch)]
    flags += ["--actor-cotangent-rows", "4096"] if module is v2 else ["--base-metric", "fisher"]
    args = tyro.cli(module.Args, args=flags)
    args = module.validate_args(module.check_trust_args(args) if module is v2 else module.resolve_metric_defaults(args))
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
    )
    agent = module.EnsembleAgent(envs, args).to(DEVICE)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in agent.actor.parameters():  # also gives the zero-init index head a slope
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


def prepare_rows(trainer, obs, critic_obs, native):
    """train_rollout's row preparation (dense z, calibrated weights) followed by load_rollout."""
    n, heads, agent = trainer.mean_rows, trainer.heads, trainer.agent
    with torch.no_grad():
        z = v2.sample_centered_gaussian_z((n,), heads, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(5))
        trainer.state_z[:n].zero_()
        trainer.state_z[n:].copy_(z)
        trainer.row_weights[:n].fill_(1 / heads)
        trainer.row_weights[n:].copy_(v2.continuous_span_weights(z, C_CAL))
        rows_obs, rows_native, rows_critic = obs.repeat(2, 1), native.repeat(2, 1), critic_obs.repeat(2, 1)
        alpha, beta = trainer.policy_statistics(rows_obs, agent.actor_encoder.zs(rows_obs))
        logprobs = (Beta(alpha, beta).log_prob(rows_native) - agent.log_action_scale).sum(-1)
        trainer.load_rollout(rows_obs, rows_native, logprobs, rows_critic)


def relative(a, b):
    return float((a - b).detach().norm() / b.detach().norm().clamp_min(1e-30))


@pytest.mark.parametrize("concentration", [0.0, 8.0, 200.0])
def test_fisher_product_matches_opt_v1_dense_z(concentration):
    _, _, reference, obs, critic_obs, native = build(v1, concentration=concentration)
    _, _, fast, *_ = build(v2, concentration=concentration)
    prepare_rows(reference, obs, critic_obs, native)
    prepare_rows(fast, obs, critic_obs, native)
    assert all(torch.equal(a, b) for a, b in zip(reference.base_weights, fast.base_weights))
    assert float(fast.state_z[fast.mean_rows:].abs().min()) > 0  # dense z, not one-hot
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    for metric_swap in (False, True):
        if metric_swap:  # SOCP's solve writes M = F + ratio Sigma into the live blocks
            for trainer in (reference, fast):
                trainer.aa.mul_(1.7).add_(0.3)
                trainer.bb.mul_(1.2).add_(0.1)
                trainer.cross.mul_(0.5)
        for _ in range(3):
            vector = torch.randn(reference.cg_x.shape, device=DEVICE, dtype=torch.float64, generator=generator)
            assert relative(fast.fisher_product(vector), reference.fisher_product(vector)) < 2e-5, (concentration, metric_swap)


def test_weighted_action_gradient_matches_head_copies():
    """sum_k w_k dQ_k from the shared all-heads path equals opt_v1's per-head copies contracted with w."""
    _, _, trainer, _, critic_obs, _ = build(v2)
    k, r = trainer.heads, 512
    actions = 2 * torch.rand(r, 6, device=DEVICE) - 1
    states = critic_obs[:r]
    z = v2.sample_centered_gaussian_z((r,), k, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(9))
    w = v2.continuous_span_weights(z, C_CAL)
    with torch.enable_grad():
        per_head = actions.expand(k, -1, -1).clone().requires_grad_(True)
        q_ref = trainer._head_values(states, per_head)
        (dq_ref,) = torch.autograd.grad((q_ref * w).sum(), per_head)
    dq, q = trainer._mean_gradients(states, actions[None])
    assert relative(q[:, 0].T, q_ref) < 1e-6
    assert relative((dq[:, 0] * w.T[..., None]).sum(0), dq_ref.sum(0)) < 1e-5


def test_validation_matches_opt_v1():
    _, _, reference, obs, critic_obs, native = build(v1)
    _, _, fast, *_ = build(v2)
    prepare_rows(reference, obs, critic_obs, native)
    prepare_rows(fast, obs, critic_obs, native)
    n = fast.mean_rows
    reference.validation_twins = reference.q_twins  # opt_v1 builds it in capture()
    with torch.no_grad():
        alpha, beta = reference.policy_statistics(reference.observations)
    old, new = (alpha[:n], beta[:n]), (alpha[:n] * 1.05, beta[:n] * 0.97)
    expected = reference.paired_stats(critic_obs, old, new, 11)
    actual = fast.paired_stats(critic_obs, old, new, 11)
    scale = float(fast.head_means(critic_obs, *new, 11).abs().mean())
    for key in ("gain", "twin", "ens"):
        error = float((actual[key] - expected[key]).abs().max()) / scale
        print(f"paired {key}: max error / |Q| = {error:.1e}")
        assert error < 2e-6, key
    gain_ref, sem_ref = reference.expected_q_gain(alpha, beta, alpha * 1.05, beta * 0.97, 13)
    gain, sem = fast.expected_q_gain(alpha, beta, alpha * 1.05, beta * 0.97, 13)
    assert abs(float(gain) - float(gain_ref)) < 1e-6 * scale
    assert float(sem) == pytest.approx(float(sem_ref), rel=1e-3)


@pytest.fixture
def deterministic_draws(monkeypatch):
    """A smooth deterministic stand-in for Beta.rsample, so opt_v1's per-pass draws and v2's
    collapsed draws see identical noise and the comparison isolates the restructuring."""

    def rsample(self, sample_shape=torch.Size()):
        a, b = self.concentration1, self.concentration0
        x = 0.05 + 0.9 * a / (a + b) + 0.04 * torch.sin(3 * a - b)
        return x.expand(torch.Size(sample_shape) + x.shape)

    monkeypatch.setattr(Beta, "rsample", rsample)


def run_v1_gradient(trainer):
    args = trainer.args
    for _ in range(args.actor_gradient_passes):
        for start in range(0, args.batch_size, args.minibatch_size):
            trainer.indices.copy_(torch.arange(start, start + args.minibatch_size, device=DEVICE))
            trainer._gradient_step()


def test_hoisted_gradient_matches_opt_v1_minibatch_loop(deterministic_draws):
    _, _, reference, obs, critic_obs, native = build(v1)
    _, _, fast, *_ = build(v2)
    prepare_rows(reference, obs, critic_obs, native)
    prepare_rows(fast, obs, critic_obs, native)
    run_v1_gradient(reference)
    fast._accumulate_gradient()
    # float32 noise floor: the same opt_v1 loop with half-size minibatches (only the reduction changes).
    _, _, regrouped, *_ = build(v1, minibatch=128)
    prepare_rows(regrouped, obs, critic_obs, native)
    run_v1_gradient(regrouped)
    floor = relative(regrouped.gradient_sum, reference.gradient_sum)
    error = relative(fast.gradient_sum, reference.gradient_sum)
    print(f"gradient relative error {error:.2e}, opt_v1 reduction-order floor {floor:.2e}")
    assert error < max(4 * floor, 1e-6) and error < 1e-4
    assert relative(fast.metrics_history, reference.metrics_history) < 1e-5
    floor = relative(regrouped.cotangents, reference.cotangents)
    error = relative(fast.cotangents, reference.cotangents)  # every head on every row, as opt_v1
    print(f"cotangent relative error {error:.2e}, opt_v1 floor {floor:.2e}")
    assert error < max(4 * floor, 1e-5) and error < 1e-4


class Gate:
    c_cal = C_CAL

    def socp_parameters(self):
        return 0.3, 0.4


def test_train_rollout_end_to_end(deterministic_draws, monkeypatch):
    # v3 draws actor-row z on the sphere by design; parity with opt_v1 is checked at opt_v1's Gaussian z.
    monkeypatch.setattr(v2, "sample_centered_gaussian_z", v1.sample_centered_gaussian_z)
    results = []
    for module in (v1, v2):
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
    (acc1, rep1, socp1, theta1), (acc2, rep2, socp2, theta2) = results
    assert acc1 == acc2
    assert socp2["socp/engaged"] == socp1["socp/engaged"] == 1.0
    assert rep1["cg_iterations"] == rep2["cg_iterations"]
    for key in ("joint_div", "joint_kl", "accepted_scale", "estimated_q_gain", "raw_gradient_norm", "da_mean", "da_indexed"):
        assert rep2[key] == pytest.approx(rep1[key], rel=1e-3, abs=1e-7), key
    assert relative(theta2, theta1) < 1e-4


def test_action_span_report_bounds():
    _, agent, *_ = build(v2)
    obs = torch.randn(256, 17, device=DEVICE)
    z = v2.sample_centered_gaussian_z((16, 256), agent.critic.heads, device=DEVICE)
    report = v2.action_span_report(agent, obs, z)
    rank, share = float(report["index/action_rank"]), float(report["index/action_var_share"])
    assert 1.0 - 1e-6 <= rank <= 6.0 + 1e-6 and 0.0 < share < 1.0
    with torch.no_grad():
        agent.actor.index.out.weight.zero_()
        agent.actor.index.out.bias.zero_() if agent.actor.index.out.bias is not None else None
    cold = v2.action_span_report(agent, obs, z)
    assert float(cold["index/action_var_share"]) < 1e-12  # zero-init head: mu does not depend on z


# ---------------------------------------------------------------------------
# v3: sphere z, centered c_cal, HindsightTrust wiring (probe Kalman radius, continuous share)
# ---------------------------------------------------------------------------
def test_sphere_z_covariance_is_exactly_centering_projector():
    """Cov z = I - 11'/K exactly: by symmetry E[z z'] = c P on the sum-zero subspace and tr = K - 1 = c (K - 1).
    The orthonormal-basis average of z z' (exact, no MC) and a large MC estimate both hit P."""
    gen = torch.Generator(device=DEVICE).manual_seed(41)
    for k in (2, 3, 8):
        projector = torch.eye(k, device=DEVICE, dtype=DTYPE) - 1.0 / k
        z = v2.sample_centered_gaussian_z((400_000,), k, device=DEVICE, dtype=DTYPE, generator=gen)
        torch.testing.assert_close(torch.einsum("mi,mj->ij", z, z).trace() / z.shape[0],
                                   torch.tensor(float(k - 1), device=DEVICE, dtype=DTYPE), rtol=0, atol=1e-9)
        torch.testing.assert_close((z.T @ z) / z.shape[0], projector, rtol=0, atol=0.01)
        host = torch.from_numpy(v2.GaussianIndexSchedule(200_000, k, seed=k).z.astype(np.float64))
        np.testing.assert_allclose(host.norm(dim=-1).numpy(), math.sqrt(k - 1), rtol=1e-6)
        torch.testing.assert_close((host.T @ host) / host.shape[0], projector.cpu(), rtol=0, atol=0.01)


def test_centered_c_cal_invariant_to_common_shift():
    gen = torch.Generator(device=DEVICE).manual_seed(43)
    delta = torch.randn(512, device=DEVICE, dtype=DTYPE, generator=gen)
    sigma = torch.rand(512, device=DEVICE, dtype=DTYPE, generator=gen) + 0.2
    base = v2.gain_c_cal_update(0.3, 0.4, delta, sigma, 1.3)
    for shift in (-7.0, 0.5, 40.0):
        shifted = v2.gain_c_cal_update(0.3, 0.4, delta + shift, sigma, 1.3)
        np.testing.assert_allclose(shifted, base, rtol=1e-12, atol=1e-12)


def _trust_args(**overrides):
    args = dict(
        actor_kl_target=0.03, zs_distill_budget=0.008, trust_ema=0.9, trust_growth=2.0, trust_min_kl=0.005,
        trust_max_kl=0.5, socp_warmup_updates=2, calibration_gate=0.05, ccal_warmup_updates=2, ccal_max=4.0,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def _trust_round(trust, gen, *, share=1.0, a_curve=1.0, b_curve=0.4, g_hat=0.2, e_full=0.04, n=64, dim=3, heads=4):
    """One record + update with probe gains on G(r) = a (A r - B r^2), a = G_hat / r1 (noise-free)."""
    r1, rh = math.sqrt(e_full), math.sqrt(e_full / 4)
    a_t = g_hat / r1
    gains = {"old": 0.0, "half": a_t * (a_curve * rh - b_curve * rh * rh), "new": a_t * (a_curve * r1 - b_curve * r1 * r1)}
    noise = 0.01 * torch.randn(n, generator=gen, dtype=torch.float64)
    predicted = {
        "gain": g_hat + noise - noise.mean(),
        "ens": 0.05 + torch.rand(n, generator=gen, dtype=torch.float64),
        "twin": torch.rand(n, generator=gen, dtype=torch.float64),
        "div": torch.full((n,), e_full, dtype=torch.float64),
    }
    actor = SimpleNamespace(head_means=lambda states, tag, seed: torch.full((states.shape[0], heads), gains[tag], dtype=torch.float64))
    critic = SimpleNamespace(obs_means=torch.zeros(1, dim), obs_scales=torch.ones(1, dim))
    trust.record(torch.randn(n, dim, generator=gen), torch.zeros(n), ("old",), ("half",), ("new",),
                 e_full / 4, e_full, predicted, 0, joint_div=e_full / share)
    trust.update(actor, critic)


def test_hindsight_trust_kalman_wiring():
    """update() feeds z1 = G_full/G_hat, z2 = (r1/rh) G_half/G_hat to probe_trust_step, keeps the
    growth limit and [trust_min_kl, trust_max_kl], scales the distill budget, and logs the filter."""
    args = _trust_args()
    trust, gen = v2.HindsightTrust(args, adapt=True), torch.Generator().manual_seed(0)
    eps_prev = args.actor_kl_target
    for _ in range(8):
        _trust_round(trust, gen)
        eps = trust.epsilon
        assert args.trust_min_kl <= eps <= args.trust_max_kl
        assert eps_prev / args.trust_growth - 1e-15 <= eps <= eps_prev * args.trust_growth + 1e-15
        assert math.isclose(args.zs_distill_budget / args.actor_kl_target, 0.008 / 0.03, rel_tol=1e-12)
        eps_prev = eps
    report = trust.report
    for key in ("kf_A", "kf_B", "kf_sB", "kf_R11", "kf_R12", "kf_R22", "kf_qA", "kf_qB"):
        assert math.isfinite(report[f"trust/{key}"]), key
    # Noise-free probes pin the posterior at (A, B) and the radius at (A / 2B)^2 = 1.5625 -> clipped 0.5.
    assert abs(report["trust/kf_A"] - 1.0) < 0.05 and abs(report["trust/kf_B"] - 0.4) < 0.1
    assert math.isclose(report["trust/slope_ratio"], 1.0, rel_tol=1e-9)
    assert math.isclose(report["trust/penalty_ratio"], 0.4, rel_tol=1e-9)
    assert trust.epsilon == args.trust_max_kl


def test_hindsight_trust_share_is_continuous():
    """radius = eps / max(share_ema, 0.25): crossing the old share = 0.5 cliff moves the radius by one
    EMA step, not a 2x jump, and very small shares cap the inflation at 4x."""
    args = _trust_args(trust_max_kl=10.0)
    trust, gen = v2.HindsightTrust(args, adapt=True), torch.Generator().manual_seed(1)
    ratios, shares = [], [0.52] * 6 + [0.48] * 6 + [0.05] * 60
    for share in shares:
        _trust_round(trust, gen, share=share, b_curve=2.5)  # (A / 2B)^2 = 0.04: well inside the clip
        ratios.append(args.actor_kl_target / trust.epsilon)
        assert math.isclose(ratios[-1], 1.0 / max(trust.share_ema, 0.25), rel_tol=1e-12)
    assert max(abs(math.log(b / a)) for a, b in zip(ratios, ratios[1:])) < 0.1 * math.log(0.52 / 0.05) + 1e-12
    assert abs(ratios[6] / ratios[5] - 1.0) < 0.01  # 0.52 -> 0.48 crossing: < 1% radius change
    assert math.isclose(ratios[-1], 4.0, rel_tol=1e-12)
