"""Contracts of cleanrl/hindsight_writer (v1): the maths of the writer, its judge, and what each half may see."""
import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl.hindsight_writer.hw_core_v1 import (
    ActionGradient,
    CriticSnapshot,
    FisherSystems,
    LaggedScales,
    Writer,
    beta_fisher,
    exact_kl,
    expected_action_gradient,
    full_fp32_matmul,
    judge_cotangent,
    lambda_returns,
    normalized_score,
    policy_shapes,
    scale_to_kl,
    score_adjoint,
    split_step,
    sym_sqrt,
    to_logit_cotangent,
    write,
    writer_features,
)
from cleanrl.hindsight_writer.hw_engine_v1 import HWActorStep, HWAgent
from cleanrl.hindsight_writer.hw_fused_rollout_v1 import FusedCheetahRollout
from cleanrl.hindsight_writer import hw_shadow_v1, hw_shadow_v2
from cleanrl.hindsight_writer.hw_shadow_v1 import Rollout, by_half
from cleanrl.hindsight_writer.hw_small_critic_v1 import HalfCritics
from cleanrl.hindsight_writer.ppo_continuous_action_hindsight_writer_v1 import Args, flat_step
from cleanrl.hindsight_writer.ppo_continuous_action_hindsight_writer_v2 import Args as ArgsV2
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import TrackingObsNorm, make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import validate_args
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorRewardNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
DEVICE = torch.device("cuda")
SOLVER = dict(tolerance=1e-6, max_iterations=600)


@pytest.fixture(scope="module", autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)


@pytest.fixture(scope="module")
def args():
    return validate_args(Args(compile=False))


@pytest.fixture(scope="module")
def agent(args):
    torch.manual_seed(0)
    envs = make_training_env(args, "hw_test")
    agent = HWAgent(envs, args).to(DEVICE)
    envs.close()
    with torch.no_grad():  # a trained-looking policy: spread means, concentrations around 10
        agent.actor.head.weight.normal_(0, 0.15)
        agent.actor.head.bias[6:] = 4.0
    return agent


def snapshot_of(agent, shift=0.0):
    snapshot = CriticSnapshot.take(agent.fixed_encoder, agent.critic, torch.zeros(17, device=DEVICE), torch.ones(17, device=DEVICE))
    snapshot.heads["q3_w"] = snapshot.heads["q3_w"] + shift
    return snapshot


def small_policy(width=6, s_dim=3, zs_dim=4, d=2, rows=64, seed=0):
    g = torch.Generator(DEVICE).manual_seed(seed)
    shapes = ((width, s_dim), (width,), (width, width + zs_dim), (width,), (2 * d, width), (2 * d,))
    weights = [0.7 * torch.randn(s, device=DEVICE, generator=g) for s in shapes]
    weights[-1][d:] += 2.0
    return weights, torch.randn(rows, s_dim, device=DEVICE, generator=g), torch.randn(rows, zs_dim, device=DEVICE, generator=g)


def dense_jacobian(weights, observations, zs):
    """FP64 autograd Jacobian of the stacked logits [N, 2d, n] in FisherSystems' [w | b] layout."""
    weights = [w.double() for w in weights]
    shapes = [torch.cat((w, b[:, None]), 1).shape for w, b in zip(weights[::2], weights[1::2])]
    flat = torch.cat([torch.cat((w, b[:, None]), 1).flatten() for w, b in zip(weights[::2], weights[1::2])])

    def logits(vector):
        blocks, start = [], 0
        for rows, cols in shapes:
            blocks.append(vector[start : start + rows * cols].view(rows, cols))
            start += rows * cols
        (w1, b1), (w2, b2), (w3, b3) = ((x[:, :-1], x[:, -1]) for x in blocks)
        stem = torch.tanh(F.linear(observations.double(), w1, b1))
        return F.linear(torch.tanh(F.linear(torch.cat((stem, zs.double()), -1), w2, b2)), w3, b3)

    return torch.autograd.functional.jacobian(logits, flat), logits(flat)


def dense_fisher(jacobian, logits):
    """Mean J' F J from an autograd logit -> (alpha, beta) Jacobian and torch's trigamma, independent of the module."""
    d = logits.shape[-1] // 2
    first, second = logits.chunk(2, -1)
    p = 2 * F.softplus(second)
    a, b = 1 + first.sigmoid() * p, 1 + (-first).sigmoid() * p
    tri = lambda x: torch.polygamma(1, x)  # noqa: E731
    out = torch.zeros(jacobian.shape[-1], jacobian.shape[-1], dtype=torch.float64, device=DEVICE)
    for j in range(d):
        block = jacobian[:, (j, j + d)]
        m, dp = first[:, j].sigmoid(), 2 * second[:, j].sigmoid()
        chain = torch.stack((torch.stack((m * (1 - m) * p[:, j], m * dp), -1), torch.stack((-m * (1 - m) * p[:, j], (1 - m) * dp), -1)), 1)
        shared = -tri(a[:, j] + b[:, j])
        fisher = torch.stack((torch.stack((tri(a[:, j]) + shared, shared), -1), torch.stack((shared, tri(b[:, j]) + shared), -1)), 1)
        ab = chain @ block
        out += torch.einsum("nip,nij,njq->pq", ab, fisher, ab) / len(logits)
    return out


def test_beta_fisher_is_the_score_covariance():
    alpha, beta = torch.tensor([[2.3]], device=DEVICE), torch.tensor([[7.1]], device=DEVICE)
    from cleanrl.hindsight_writer.hw_core_v1 import score_cotangent

    x = torch.linspace(5e-6, 1 - 5e-6, 200001, device=DEVICE, dtype=torch.float64)
    weight = Beta(alpha.double(), beta.double()).log_prob(x).exp().flatten()
    score = score_cotangent(alpha.expand(len(x), 1), beta.expand(len(x), 1), x[:, None])[:, 0]
    covariance = (score.T * weight) @ score * (x[1] - x[0])
    aa, bb, ab = (m.item() for m in beta_fisher(alpha, beta))
    np.testing.assert_allclose(covariance.cpu().numpy(), [[aa, ab], [ab, bb]], rtol=2e-3)
    root = torch.stack([m.flatten() for m in sym_sqrt((torch.tensor(aa), torch.tensor(bb), torch.tensor(ab)))]).flatten()
    r = torch.tensor([[root[0], root[2]], [root[2], root[1]]])
    np.testing.assert_allclose((r @ r).numpy(), [[aa, ab], [ab, bb]], rtol=1e-5)


def test_critic_action_gradient_matches_autograd(agent):
    snapshot = snapshot_of(agent)
    states, actions = torch.randn(32, 17, device=DEVICE), 2 * torch.rand(3, 32, 6, device=DEVICE) - 1
    q, g = snapshot.q_and_grad(states, actions)
    leaf = actions.reshape(-1, 6).clone().requires_grad_(True)
    s = states.expand(3, 32, 17).reshape(-1, 17)
    zs = agent.fixed_encoder.zs(s)
    reference = agent.critic(s, leaf, agent.fixed_encoder.zsa(zs, leaf), zs)
    torch.testing.assert_close(q.reshape(-1, q.shape[-1]), reference.detach(), rtol=2e-2, atol=2e-3)
    for k in range(q.shape[-1]):
        expected = torch.autograd.grad(reference[:, k].sum(), leaf, retain_graph=True)[0]
        torch.testing.assert_close(g[..., k].reshape(-1, 6), expected, rtol=3e-2, atol=2e-3)


def test_pathwise_cotangent_matches_quadrature():
    alpha, beta = torch.tensor([[1.6, 9.0]], device=DEVICE), torch.tensor([[3.2, 4.0]], device=DEVICE)

    def q_and_grad(a):  # additive over dimensions, so the marginal quadrature below is exact
        return torch.sin(3 * a).sum(-1)[..., None], (3 * torch.cos(3 * a))[..., None]

    generator = torch.Generator(DEVICE).manual_seed(0)
    estimate = expected_action_gradient(q_and_grad, alpha, beta, 400_000, generator, chunk=100_000).u0[0].double()
    x = torch.linspace(1e-7, 1 - 1e-7, 400001, device=DEVICE, dtype=torch.float64)
    for j in range(2):
        ab = torch.stack((alpha[0, j], beta[0, j])).double().requires_grad_(True)
        expectation = torch.trapezoid(Beta(ab[0], ab[1]).log_prob(x).exp() * torch.sin(3 * (2 * x - 1)), x)
        torch.testing.assert_close(estimate[j], torch.autograd.grad(expectation, ab)[0], rtol=2e-2, atol=1e-4)


def test_fisher_products_damping_and_solve_match_dense():
    weights, observations, zs = small_policy()
    systems = FisherSystems.build(weights, observations, zs, 1e-3, systems=2)
    vectors = torch.randn(2, 3, systems.n, device=DEVICE, dtype=torch.float64)
    cotangent = torch.randn(2, 32, 3, 4, device=DEVICE)
    for h in range(2):
        rows = slice(32 * h, 32 * h + 32)
        jacobian, logits = dense_jacobian(weights, observations[rows], zs[rows])
        fisher = dense_fisher(jacobian, logits)
        torch.testing.assert_close(systems.jvp(vectors)[h].double(), torch.einsum("nip,rp->nri", jacobian, vectors[h]), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(systems.vjp(cotangent)[h], torch.einsum("nip,nri->rp", jacobian, cotangent[h].double()) / 32, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(systems.product(vectors)[h], vectors[h] @ fisher, rtol=1e-4, atol=1e-5)
        rho = 1e-3 * fisher.diagonal().mean()
        torch.testing.assert_close(systems.damping[h], rho, rtol=1e-4, atol=0)
        exact = torch.linalg.solve(fisher + rho * torch.eye(systems.n, device=DEVICE), vectors[h].T).T
        solved, residual, _ = systems.solve(vectors, **SOLVER)
        assert residual.max() < 1e-4
        torch.testing.assert_close(solved[h], exact, rtol=2e-3, atol=2e-3 * exact.abs().max().item())
        plain = systems.solve(vectors, tolerance=1e-4, max_iterations=600, check_every=1)[2]
        systems.dense = systems.dense_inverse(30.0)
        solved, residual, iterations = systems.solve(vectors, tolerance=1e-4, max_iterations=600, check_every=1)
        assert iterations <= plain and residual.max() < 1e-3  # same operator, better preconditioner
        torch.testing.assert_close(solved[h], exact, rtol=2e-3, atol=2e-3 * exact.abs().max().item())
        systems.dense = None


def synthetic_proposal(alpha, beta, seed=0):
    g = torch.Generator(DEVICE).manual_seed(seed)
    N, d = alpha.shape
    now = ActionGradient(torch.randn(N, d, 2, 3, device=DEVICE, generator=g), torch.randn(N, d, device=DEVICE, generator=g), None)
    before = torch.randn(N, d, 2, device=DEVICE, generator=g)
    return now, writer_features(now, before, alpha, beta, beta_fisher(alpha, beta))


def test_writer_is_the_ordinary_natural_step_at_initialization():
    weights, observations, zs = small_policy()
    systems = FisherSystems.build(weights, observations, zs, 1e-3)
    now, features = synthetic_proposal(systems.alpha, systems.beta)
    scales = LaggedScales()
    scales.update(features)
    m, r = Writer().to(DEVICE)(scales.apply(features))
    u = write(now.u0, m, r, sym_sqrt(beta_fisher(systems.alpha, systems.beta)), scales.u_scale)
    assert torch.equal(u, now.u0.double())
    steps = [systems.solve(systems.vjp(to_logit_cotangent(systems.slopes, x.float()).view(1, 64, 1, 4)), **SOLVER)[0] for x in (u, now.u0)]
    assert torch.equal(*steps)


def test_implicit_gradient_matches_finite_differences():
    """Autograd through the writer plus the adjoint solve, against central differences of a dense FP64 pipeline."""
    weights, observations, zs = small_policy()
    systems = FisherSystems.build(weights, observations, zs, 1e-3)
    metric = beta_fisher(systems.alpha, systems.beta)
    now, features = synthetic_proposal(systems.alpha, systems.beta)
    scales = LaggedScales()
    scales.update(features)
    inputs = scales.apply(features)
    writer = Writer().to(DEVICE)
    with torch.no_grad():
        for p in writer.parameters():
            p.add_(0.1 * torch.randn(p.shape, device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(p.numel())))
    g_real = torch.randn(1, 1, systems.n, device=DEVICE, dtype=torch.float64)

    cotangent = to_logit_cotangent(systems.slopes, write(now.u0, *writer(inputs), sym_sqrt(metric), scales.u_scale).float())
    rhs = systems.vjp(cotangent.detach().view(1, 64, 1, 4))
    step, _, _ = systems.solve(rhs, **SOLVER)
    adjoint, _, _ = score_adjoint(systems, step, rhs, g_real, **SOLVER)
    cotangent.backward(adjoint.view_as(cotangent).to(cotangent.dtype))
    analytic = torch.cat([p.grad.flatten() for p in writer.parameters()]).double()

    jacobian, logits = dense_jacobian(weights, observations, zs)
    fisher = dense_fisher(jacobian, logits)
    damped = fisher + 1e-3 * fisher.diagonal().mean() * torch.eye(len(fisher), device=DEVICE)
    precise = copy.deepcopy(writer).double()
    slopes = tuple(s.double() for s in systems.slopes)

    def loss():
        with torch.no_grad():
            u = write(now.u0, *precise(inputs.double()), sym_sqrt(metric), scales.u_scale)
            delta = torch.linalg.solve(damped, torch.einsum("nip,ni->p", jacobian, to_logit_cotangent(slopes, u)) / 64)
            return -(delta @ g_real[0, 0]) / (delta @ fisher @ delta).sqrt()

    torch.testing.assert_close(-normalized_score(step, g_real, systems.quadratic(step))[0, 0], loss(), rtol=1e-3, atol=1e-6)
    numeric, h = [], 1e-5
    for p in precise.parameters():
        flat = p.data.view(-1)
        for i in range(0, len(flat), max(1, len(flat) // 12)):
            keep = flat[i].item()
            flat[i] = keep + h
            up = loss()
            flat[i] = keep - h
            numeric.append((up - loss()) / (2 * h))
            flat[i] = keep
    picks, offset = [], 0
    for p in writer.parameters():
        picks += [offset + i for i in range(0, p.numel(), max(1, p.numel() // 12))]
        offset += p.numel()
    numeric, analytic = torch.stack(numeric), analytic[picks]
    assert torch.nn.functional.cosine_similarity(numeric, analytic, dim=0) > 0.99999
    torch.testing.assert_close(analytic, numeric, rtol=5e-3, atol=2e-3 * numeric.abs().max().item())


def test_lambda_returns_bootstrap_time_limits_on_the_true_successor():
    rng = torch.Generator().manual_seed(0)
    rewards, values = torch.randn(9, 2, generator=rng, dtype=torch.float64), torch.randn(9, 2, generator=rng, dtype=torch.float64)
    ends, cut = torch.zeros(9, 2, dtype=torch.float64), torch.zeros(9, 2, dtype=torch.bool)
    cut[-1] = True
    cut[4, 0] = True  # env 0: time limit after row 4
    ends[6, 1] = 1.0  # env 1: true termination at row 6
    gamma = 0.9
    ones = lambda_returns(rewards, values, ends, cut, gamma, 1.0)
    direct = sum(gamma**i * rewards[1 + i, 0] for i in range(4)) + gamma**4 * values[4, 0]
    assert ones[1, 0].item() == pytest.approx(direct.item())
    direct = sum(gamma**i * rewards[2 + i, 1] for i in range(5))
    assert ones[2, 1].item() == pytest.approx(direct.item())
    zero = lambda_returns(rewards, values, ends, cut, gamma, 0.0)
    torch.testing.assert_close(zero, rewards + gamma * (1 - ends) * values)
    lam = 0.7
    mixed = lambda_returns(rewards, values, ends, cut, gamma, lam)
    n_step = [sum(gamma**i * rewards[2 + i, 0] for i in range(n)) + gamma**n * values[1 + n, 0] for n in (1, 2, 3)]
    assert mixed[2, 0].item() == pytest.approx(((1 - lam) * (n_step[0] + lam * n_step[1]) + lam**2 * n_step[2]).item())


def test_real_gradient_is_unbiased_with_a_wrong_critic():
    """Three states, three steps, Beta actions. Exact values by quadrature; the critic is deliberately wrong."""
    S, T, gamma, N = 3, 3, 0.9, 3_000_000
    alpha = torch.tensor([[2.0], [1.5], [4.0]], device=DEVICE, dtype=torch.float64)
    beta = torch.tensor([[3.0], [1.2], [2.0]], device=DEVICE, dtype=torch.float64)
    grid = torch.linspace(1e-7, 1 - 1e-7, 200001, device=DEVICE, dtype=torch.float64)

    def reward(s, x):
        return torch.sin(4 * x + s) + 0.5 * s

    def move_up(s, x):
        return 0.1 + 0.8 * (x if isinstance(s, int) and s == 0 else torch.where(torch.as_tensor(s, device=DEVICE) == 0, x, 1 - x))

    value, truth = torch.zeros(S, device=DEVICE, dtype=torch.float64), {}
    for t in reversed(range(T)):
        fresh = torch.zeros_like(value)
        for s in range(S):
            up = move_up(s, grid)
            q = reward(s, grid) + (gamma * (up * value[(s + 1) % S] + (1 - up) * value[s]) if t < T - 1 else 0)
            ab = torch.stack((alpha[s, 0], beta[s, 0])).requires_grad_(True)
            expectation = torch.trapezoid(Beta(ab[0], ab[1]).log_prob(grid).exp() * q, grid)
            truth[t, s] = torch.autograd.grad(expectation, ab)[0]
            fresh[s] = expectation.detach()
        value = fresh

    generator = torch.Generator(DEVICE).manual_seed(7)
    state = torch.randint(S, (N,), device=DEVICE, generator=generator)
    states, natives, rewards = [], [], []
    for t in range(T):
        x = torch._sample_dirichlet(torch.stack((alpha[state], beta[state]), -1), generator=generator)[:, 0, 0]
        states.append(state)
        natives.append(x)
        rewards.append(reward(state, x))
        state = torch.where(torch.rand(N, device=DEVICE, generator=generator, dtype=torch.float64) < move_up(state, x), (state + 1) % S, state)
    ends = torch.zeros(T, N, device=DEVICE, dtype=torch.float64)
    ends[-1] = 1
    cut = ends > 0
    returns = lambda_returns(torch.stack(rewards), torch.full((T, N), 123.0, device=DEVICE, dtype=torch.float64), ends, cut, gamma, 1.0)
    for t in range(T):
        s = states[t]

        def wrong(a):  # nothing like the true action value
            return (4 * torch.cos(3 * a) + 2 * s[:, None] * a)[..., 0:1], (-12 * torch.sin(3 * a) + 2 * s[:, None])[..., None]

        a, b = alpha[s], beta[s]
        u0 = expected_action_gradient(wrong, a, b, 4, generator).u0
        taken = wrong(2 * natives[t][None, :, None] - 1)[0][0, :, 0]
        sample = judge_cotangent(a, b, natives[t][:, None], returns[t], taken, u0)[:, 0]
        for k in range(S):
            rows = sample[s == k]
            error = (rows.mean(0) - truth[t, k]) / (rows.std(0) / math.sqrt(len(rows)))
            assert error.abs().max() < 4.5, (t, k, error)
            critic_only = (u0[s == k][:, 0].double().mean(0) - truth[t, k]) / (rows.std(0) / math.sqrt(len(rows)))
            assert critic_only.abs().max() > 20  # the wrong critic alone would be caught


def synthetic_rollout(args, agent, number, seed=0):
    g = torch.Generator(DEVICE).manual_seed(seed)
    raw = torch.randn(args.batch_size, 17, device=DEVICE, generator=g)
    weights = tuple(p.detach().clone() for p in agent.actor.parameters())
    zs = agent.actor_encoder.zs(raw).detach()
    alpha, beta = policy_shapes(weights, raw, zs)
    native = torch._sample_dirichlet(torch.stack((alpha, beta), -1), generator=g)[..., 0].clamp(1e-6, 1 - 1e-6)
    truncations = torch.zeros(args.batch_size, device=DEVICE)
    truncations[8 * 100 + 3] = truncations[args.batch_size // 2 + 8 * 300 + 5] = 1
    after = torch.randn(args.batch_size, 17, device=DEVICE, generator=g)
    return Rollout(number, weights, raw, zs, raw, native, alpha, beta, torch.randn(args.batch_size, device=DEVICE, generator=g),
                   torch.zeros(args.batch_size, device=DEVICE), truncations, after, after)


@pytest.fixture(scope="module")
def solver_args():
    return validate_args(ArgsV2(compile=False))


@pytest.mark.parametrize("Shadow", [hw_shadow_v1.Shadow, hw_shadow_v2.Shadow])
def test_no_information_crosses_the_halves(solver_args, agent, Shadow):
    args, half = solver_args, solver_args.batch_size // 2
    now, before = snapshot_of(agent), snapshot_of(agent, 0.02)
    results = []
    for tampered in (False, True):
        shadow = Shadow(args, agent.actor_encoder.zs, DEVICE)
        with torch.no_grad():
            shadow.writer.net[-1].bias.add_(0.1)  # a writer that does something
        assert shadow.run(synthetic_rollout(args, agent, 1), now, before, None) is None  # fills the lagged scales only
        roll = synthetic_rollout(args, agent, 2, seed=1)
        if tampered:  # replace every quantity of half B: states, actions, rewards, successors
            other = synthetic_rollout(args, agent, 2, seed=99)
            for name in ("observations", "zs", "raw", "native", "alpha", "beta", "rewards", "next_raw", "next_observations"):
                getattr(roll, name)[half:] = 3 * getattr(other, name)[half:] if name == "rewards" else getattr(other, name)[half:]
        shadow.run(roll, now, before, None)
        results.append((shadow.last["step"].clone(), shadow.last["own"].clone()))
    (step, own), (step_t, own_t) = results
    assert torch.equal(step[0], step_t[0]), "half A's steps moved when only half B's data changed"
    assert torch.equal(own[0, :2], own_t[0, :2]), "half A's judge moved when only half B's data changed"
    assert not torch.equal(step[1], step_t[1]) and not torch.equal(own[1], own_t[1])


@pytest.mark.parametrize("Shadow", [hw_shadow_v1.Shadow, hw_shadow_v2.Shadow])
def test_steps_never_depend_on_rewards_and_scores_do(solver_args, agent, Shadow):
    now, before = snapshot_of(agent), snapshot_of(agent, 0.02)
    steps, scores = [], []
    for factor in (1.0, -2.0):
        shadow = Shadow(solver_args, agent.actor_encoder.zs, DEVICE)
        shadow.run(synthetic_rollout(solver_args, agent, 1), now, before, None)
        roll = synthetic_rollout(solver_args, agent, 2, seed=1)
        roll.rewards = roll.rewards * factor
        report = shadow.run(roll, now, before, None)
        steps.append(shadow.last["step"].clone())
        scores.append(report["score/ordinary_lam97"])
        assert report["score/writer_lam97"] == report["score/ordinary_lam97"]  # zero-initialized writer
        assert report["score/gain_lam97"].item() == pytest.approx(report["score/ordinary_lam97"].item(), rel=1e-6)
    assert torch.equal(*steps)
    assert scores[0] != scores[1]


def test_clean_teacher_undoes_a_planted_sign_flip(solver_args, agent):
    """The whole v2 pipeline with a noise-free teacher: on one repeated rollout the writer must recover the lost step."""
    now, before = snapshot_of(agent), snapshot_of(agent, 0.02)
    args = copy.copy(solver_args)
    args.writer_lr = 1e-2
    shadow = hw_shadow_v2.Shadow(args, agent.actor_encoder.zs, DEVICE)
    roll = synthetic_rollout(args, agent, 1)
    shadow.run(roll, now, before, None)
    cosines = []
    for number in range(2, 32):
        roll.number = number
        report = shadow.run(roll, now, before, None)
        cosines.append(float(report["cosine/clean_writer"]))
    assert float(report["solver/adjoint_residual"]) < 2e-2
    assert cosines[0] == pytest.approx(float(report["cosine/clean_ordinary"]), abs=0.1)
    assert cosines[-1] > cosines[0] + 0.3, cosines[::5]


def test_half_major_order():
    x = torch.arange(12 * 4).view(12 * 4)  # 12 steps, 4 envs
    y = by_half(x, 12, 4)
    assert set((y[:24] % 4).tolist()) == {0, 1} and set((y[24:] % 4).tolist()) == {2, 3}
    assert (y[:4] // 4).tolist() == [0, 0, 1, 1]


def test_kl_after_scaling_is_on_target(agent):
    args = validate_args(Args(compile=False))
    roll = synthetic_rollout(args, agent, 1)
    systems = FisherSystems.build(roll.weights, roll.observations, roll.zs, args.relative_damping)
    c = torch.randn(1, args.batch_size, 1, 12, device=DEVICE) + 1.0
    step, residual, _ = systems.solve(systems.vjp(c), tolerance=1e-3, max_iterations=300)
    assert residual.max() < 2e-3
    quadratic = float(systems.quadratic(step))
    pieces = split_step(systems.shapes, step[0, 0])
    scale, kl = scale_to_kl(roll.weights, pieces, roll.observations, roll.zs, 0.01, quadratic)
    assert kl == pytest.approx(0.01, rel=1e-4)
    # The quadratic scaling used for shadow scores agrees with the exact KL to a few percent.
    scaled = [w + math.sqrt(0.02 / quadratic) * s.to(w.dtype) for w, s in zip(roll.weights, pieces)]
    assert float(exact_kl(roll.alpha, roll.beta, *policy_shapes(scaled, roll.observations, roll.zs))) == pytest.approx(0.01, rel=0.15)
    # The deployed path: encoder distill, then the captured line search, measured against the behavior law.
    actor = HWActorStep(agent, args, DEVICE)
    saved = copy.deepcopy(agent.actor.state_dict()), copy.deepcopy(agent.actor_encoder.state_dict())
    with torch.no_grad():
        for p in agent.fixed_encoder.parameters():
            p.add_(0.003 * torch.randn_like(p))
        actor.begin(roll.observations, roll.alpha, roll.beta, 1)
        moved = FisherSystems.build([p.detach() for p in actor.parameters], roll.observations, actor.actor_zs, args.relative_damping)
        step, _, _ = moved.solve(moved.vjp(c), tolerance=1e-3, max_iterations=300)
        actor.finish(flat_step(moved.shapes, step[0, 0]), float(moved.quadratic(step)))
        kl = float(exact_kl(roll.alpha, roll.beta, *agent.policy(roll.observations)))
    agent.actor.load_state_dict(saved[0])
    agent.actor_encoder.load_state_dict(saved[1])
    assert actor.report["zs_distill_tau"] > 0 and actor.report["start_kl"] <= args.zs_distill_budget
    assert kl == pytest.approx(0.01, rel=1e-2) and actor.report["joint_kl"] == pytest.approx(kl, rel=1e-3)


@pytest.mark.parametrize("width", [64, 256])
@pytest.mark.parametrize("freeze", [False, True])
def test_c_rollout_matches_torch_policy_and_freezes_statistics(width, freeze):
    args = validate_args(Args(compile=False, actor_width=width))
    envs = make_training_env(args, "hw_test")
    torch.manual_seed(1)
    agent = HWAgent(envs, args).to(DEVICE)
    with torch.no_grad():
        agent.actor.head.weight.normal_(0, 0.3)
    fields = {"observations": (17,), "native_actions": (6,), "behavior_alpha": (6,), "behavior_beta": (6,),
              "raw_observations": (17,), "raw_next": (17,), "raw_rewards": (1,), "env_ids": (1,)}
    transfer = RolloutTransfer(64, 16, (17,), DEVICE, store_transition_observations=True, fields=fields)
    obs_norm = TrackingObsNorm(16, (17,))
    raw, _ = envs.reset(seed=1)
    first = obs_norm.normalize(raw)
    fused = FusedCheetahRollout(envs, agent.actor, agent.actor_encoder, obs_norm, VectorRewardNorm(16, 0.99), transfer, first,
                                np.zeros(16, bool), -np.ones(6, np.float32), np.ones(6, np.float32), beta_head="mode_softplus",
                                seed=3, num_threads=4, freeze_norm=freeze)
    before = obs_norm.means.copy(), obs_norm.variances.copy(), obs_norm.counts.copy()
    fused.run(64)
    batch = transfer.upload()
    with full_fp32_matmul():  # TF32's own error reaches 0.5% at width 256
        alpha, beta = agent.policy(batch.fields["observations"].flatten(0, 1))
    torch.testing.assert_close(batch.fields["behavior_alpha"].flatten(0, 1), alpha.detach(), rtol=3e-3, atol=1e-3)
    torch.testing.assert_close(batch.fields["behavior_beta"].flatten(0, 1), beta.detach(), rtol=3e-3, atol=1e-3)
    same = all(np.array_equal(x, y) for x, y in zip(before, (obs_norm.means, obs_norm.variances, obs_norm.counts)))
    assert same == freeze
    if freeze:
        expected = ((batch.fields["raw_observations"][5].cpu().numpy() - before[0]) / np.sqrt(before[1] + obs_norm.epsilon)).clip(-10, 10)
        np.testing.assert_allclose(batch.fields["observations"][5].cpu().numpy(), expected, rtol=1e-3, atol=1e-3)
    fused.close()
    envs.close()


def test_half_critics_learn_from_their_own_half_only(args):
    class Cache:
        pass

    def trainer(tamper):
        g = torch.Generator(DEVICE).manual_seed(0)
        cache, rows = Cache(), args.batch_size
        cache.buffer = Cache()
        cache.buffer.size = rows
        cache.cached_oano = torch.randn(rows, 40, device=DEVICE, generator=g).bfloat16()
        cache.cached_alpha = 1 + torch.rand(rows, 6, device=DEVICE, generator=g)
        cache.cached_beta = 1 + torch.rand(rows, 6, device=DEVICE, generator=g)
        cache.cached_rew = torch.randn(rows, 1, device=DEVICE, generator=g)
        cache.cached_term = torch.zeros(rows, 1, device=DEVICE)
        cache.reward_scales = torch.ones(16, device=DEVICE)
        if tamper:
            cache.cached_rew[torch.arange(rows, device=DEVICE) % 16 >= 8] = 50.0
        return cache

    small = copy.copy(args)
    small.small_updates = 64
    critics = []
    for tamper in (False, True):
        critic = HalfCritics(small, 17, 6, args.batch_size, DEVICE)
        critic.train(trainer(tamper))
        critics.append(critic)
    for p, q in zip(critics[0].net.parameters(), critics[1].net.parameters()):
        assert torch.equal(p[:2], q[:2]) and not torch.equal(p[2:], q[2:])
    states = torch.randn(args.batch_size, 17, device=DEVICE)
    actions = torch.zeros(1, args.batch_size, 6, device=DEVICE)
    (qa, ga), (qb, gb) = (c.q_and_grad(states)(actions) for c in critics)
    half = args.batch_size // 2
    assert torch.equal(ga[:, :half], gb[:, :half]) and not torch.equal(qa[:, half:], qb[:, half:])


def test_composite_actor_takes_modes_and_concentrations_from_different_policies():
    from cleanrl.hindsight_writer.accounting_v1 import compose
    from cleanrl.hindsight_writer.hw_core_v1 import policy_logits

    g = torch.Generator().manual_seed(0)
    shapes = ((64, 17), (64,), (64, 320), (64,), (12, 64), (12,))
    a, b = ([torch.randn(s, generator=g) / 8 for s in shapes] for _ in range(2))
    observations, zs = torch.randn(9, 17, generator=g), torch.randn(9, 256, generator=g)
    mixed = policy_logits(compose(a, b), observations, zs)
    torch.testing.assert_close(mixed[:, :6], policy_logits(a, observations, zs)[:, :6])
    torch.testing.assert_close(mixed[:, 6:], policy_logits(b, observations, zs)[:, 6:])
