"""CUDA contracts for SBOPO-RLSVI v4 (exact per-draw Bellman-residual posterior); run through mlq."""
import math
import time

import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v4 as rl
from cleanrl.shared.rlsvi_sparse import SolveStats, assemble, solve_draws
from cleanrl.shared.runtime import configure_runtime

OBS, ACT, K = 5, 2, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.backends.cuda.preferred_linalg_library("cusolver")  # as the trainer
    torch.manual_seed(1)


def make_agent(obs_dim=OBS, act_dim=ACT, **overrides):
    fields = dict(actor_hidden=64, hidden_dim=64, zs_dim=32, code_dim=8, hash_planes=4, action_knots=5)
    fields.update(overrides)
    args = rl.Args(**fields)
    agent = rl.Agent(obs_dim, act_dim, args).cuda()
    agent.features.start(torch.randn(8192, obs_dim, device="cuda"))
    return agent, args


def dense_psi(features, cell, action):
    psi = torch.zeros(*action.shape[:-1], features.cells, features.block, device="cuda")
    psi.view(-1, features.cells, features.block)[torch.arange(cell.numel(), device="cuda"),
                                                 cell.flatten()] = features.hats(action).view(-1, features.block)
    return psi.flatten(-2)


def posterior(features, cell, action, next_cell, next_action, discount, y, prior, lam):
    index, value = rl.residual_design(features, cell, action, next_cell, next_action, discount)
    gram, rhs = assemble(index, value, y, features.cells * features.block)
    stats = SolveStats()
    weights, constrained = solve_draws(gram, rhs, prior.flatten(1), lam, diagnose=True, stats=stats)
    assert stats.failures == 0
    return weights, constrained


def test_sparse_hats_equal_the_dense_compact_partition_of_unity():
    agent, _ = make_agent()
    features = agent.features
    action = torch.cat([torch.rand(4096, ACT, device="cuda") * 2 - 1,
                        torch.tensor([[-1.0, 1.0], [0.0, 0.5]], device="cuda")])  # knots and both edges
    index, value = features.sparse_hats(action)
    dense = torch.zeros(action.shape[0], features.block, device="cuda").scatter_add_(1, index, value)
    assert torch.equal(dense, features.hats(action))
    hats = features.hats(action).view(-1, ACT, features.knots.numel()) / features.scale
    torch.testing.assert_close(hats.sum(-1), torch.ones(action.shape[0], ACT, device="cuda"))
    assert features.hats(action[:4096]).square().sum(-1).mean().item() == pytest.approx(1.0, rel=0.05)


def test_exact_solve_matches_the_dense_bellman_residual_posterior_and_its_covariance():
    agent, _ = make_agent(hash_planes=1, action_knots=3)
    features = agent.features
    g = torch.Generator(device="cuda").manual_seed(2)
    n, sigma, beta = 300, 0.5, 3.0
    lam = sigma ** 2 / beta ** 2
    raw = torch.randn(n, OBS, device="cuda", generator=g)
    cell, next_cell = features.cell(raw), features.cell(raw + 0.5 * torch.randn(n, OBS, device="cuda", generator=g))
    action = torch.rand(n, ACT, device="cuda", generator=g) * 2 - 1
    next_action = torch.rand(K, n, ACT, device="cuda", generator=g) * 2 - 1
    discount = torch.where(torch.rand(n, device="cuda", generator=g) < 0.1, 0.0, 0.9)
    design = (dense_psi(features, cell, action).double()[None] - discount.double()[None, :, None]
              * dense_psi(features, next_cell.expand(K, -1), next_action).double())
    d = design.shape[-1]
    y = torch.randn(K, n, device="cuda", generator=g)
    w0 = beta * torch.randn(K, features.cells, features.block, device="cuda", generator=g)
    index, value = rl.residual_design(features, cell, action, next_cell, next_action, discount)
    gram, rhs = assemble(index, value, y, d)
    oracle = design.mT @ design
    torch.testing.assert_close(gram, oracle.tril(), rtol=1e-12, atol=1e-12)  # the stored lower triangle
    torch.testing.assert_close(rhs, (design.mT @ y.double()[..., None]).squeeze(-1), rtol=1e-12, atol=1e-12)
    w, _ = posterior(features, cell, action, next_cell, next_action, discount, y, w0, lam)
    eye = torch.eye(d, dtype=torch.float64, device="cuda")
    expected = torch.linalg.solve(design.mT @ design + lam * eye,
                                  (design.mT @ y.double()[..., None]).squeeze(-1)[..., None]
                                  + lam * w0.flatten(1).double()[..., None]).squeeze(-1)
    torch.testing.assert_close(w, expected, rtol=1e-8, atol=1e-8)
    # perturbed targets y + s c and w0 ~ N(0, beta^2): Cov(w) = s^2 (D^T D + l I)^-1 <= beta^2 I
    draws = 4000
    base = design[0]
    tiled = next_action[:1].expand(draws, -1, -1)
    y = 1.0 + sigma * torch.randn(draws, n, device="cuda", generator=g)
    w0 = beta * torch.randn(draws, features.cells, features.block, device="cuda", generator=g)
    w, _ = posterior(features, cell, action, next_cell, tiled, discount, y, w0, lam)
    cov = sigma ** 2 * torch.linalg.inv(base.T @ base + lam * eye)
    assert (torch.cov(w.T) - cov).norm() < 0.1 * cov.norm()
    assert torch.linalg.eigvalsh(cov).max() <= beta ** 2 * (1 + 1e-9)


def test_untouched_features_keep_the_prior_draw_exactly():
    agent, _ = make_agent()
    features = agent.features
    g = torch.Generator(device="cuda").manual_seed(3)
    n = 2048
    raw = torch.randn(n, OBS, device="cuda", generator=g)
    cell, next_cell = features.cell(raw), features.cell(raw + 0.1)
    action = 0.1 * torch.rand(n, ACT, device="cuda", generator=g)  # knots 0 and 0.5 only
    next_action = 0.1 * torch.rand(K, n, ACT, device="cuda", generator=g)
    w0 = 50.0 * torch.randn(K, features.cells, features.block, device="cuda", generator=g)
    y = 10.0 * torch.randn(K, n, device="cuda", generator=g)
    w, _ = posterior(features, cell, action, next_cell, next_action, torch.full((n,), 0.99, device="cuda"),
                     y, w0, 1e-8)
    touched = torch.zeros(K, features.cells * features.block, dtype=torch.bool, device="cuda")
    index, value = rl.residual_design(features, cell, action, next_cell, next_action,
                                      torch.full((n,), 0.99, device="cuda"))
    for k in range(K):
        touched[k, index[k][value[k] != 0]] = True
    assert (~touched).float().mean() > 0.5
    assert torch.equal(w[~touched], w0.flatten(1).double()[~touched])


def test_hc_scale_posterior_is_bounded_concentrates_on_data_and_stays_at_the_prior_off_data():
    """131k rows of HalfCheetah shape (17 + 6), policy actions in a narrow band, gamma 0.99. Every factorization
    must be positive definite and pass the true-residual check, weights stay O(beta sqrt(d)) (no expansion),
    and for a common next policy the draws agree on the band and keep most of the prior spread at random or
    flipped actions. With each draw's own (shifted) next policy the draws' on-band values also differ by
    policy value, not only by posterior noise; that spread is reported, and must stay bounded."""
    obs_dim, act_dim, n, samples = 17, 6, 131_072, 15
    agent, args = make_agent(obs_dim, act_dim, hash_planes=7, action_knots=5)
    features = agent.features
    g = torch.Generator(device="cuda").manual_seed(4)
    raw = torch.randn(n, obs_dim, device="cuda", generator=g)
    features.start(raw[:16384])
    nxt = 0.9 * raw + 0.3 * torch.randn(n, obs_dim, device="cuda", generator=g)

    def policy(states, shift):
        return 0.3 + 0.1 * torch.tanh(states[..., :act_dim]) + shift

    band = policy(raw, 0.02 * torch.randn(n, act_dim, device="cuda", generator=g))
    cell, next_cell = features.cell(raw), features.cell(nxt)
    beta, sigma, gamma = 200.0, 0.2, 0.99
    lam = sigma ** 2 / beta ** 2
    discount = torch.full((n,), gamma, device="cuda")
    y = (raw[:, 0] + band[:, 0])[None] + sigma * torch.randn(samples, n, device="cuda", generator=g)
    w0 = beta * torch.randn(samples, features.cells, features.block, device="cuda", generator=g)
    d = features.cells * features.block
    probe = slice(0, 8192)
    random_action = torch.rand(8192, act_dim, device="cuda", generator=g) * 2 - 1
    shifts = {"common": torch.zeros(samples, 1, act_dim, device="cuda"),
              "own": 0.05 * torch.randn(samples, 1, act_dim, device="cuda", generator=g)}
    torch.cuda.reset_peak_memory_stats()
    result = {}
    for name, shift in shifts.items():
        next_action, pieces = policy(nxt[None], shift), []
        for first in range(0, samples, args.solve_group):
            draws = slice(first, first + args.solve_group)
            pieces.append(posterior(features, cell, band, next_cell, next_action[draws], discount, y[draws],
                                    w0[draws], lam))  # asserts no solver failure
        w = torch.cat([p[0] for p in pieces]).float().view_as(w0)
        assert torch.isfinite(w).all()
        result[name] = dict(
            constrained=pieces[0][1], norm=float(w.flatten(1).norm(dim=1).mean() / (beta * math.sqrt(d))),
            on=float(rl.epistemic(w, cell[probe], features.hats(band[probe])).std(0).mean() / beta),
            off=float(rl.epistemic(w, cell[probe], features.hats(random_action)).std(0).mean() / beta),
            flipped=float(rl.epistemic(w, cell[probe], features.hats(-band[probe])).std(0).mean() / beta))
        print(f"\nHC scale ({name} next policy): d={d} " + " ".join(f"{k}={v:.4g}" for k, v in result[name].items())
              + f" peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    common, own = result["common"], result["own"]
    assert 0.3 < common["norm"] < 3.0 and 0.3 < own["norm"] < 3.0
    assert common["on"] < 0.01
    assert common["off"] > 0.4 and common["flipped"] > 0.5
    assert common["constrained"] < 0.5 * d
    assert own["on"] < 0.5  # policy-value differences, bounded (no expansion)


def test_each_draw_propagates_a_far_reward_upstream_along_its_own_policy():
    """s0 -a-> s1 -a-> s2 -a-> end with reward 1 only on the last step. A draw whose policy keeps taking a
    at s1, s2 values (s0, a) at ~g^2; a draw whose policy leaves the path at s1 never sees the reward."""
    agent, args = make_agent(hash_planes=4)
    features = agent.features
    with torch.no_grad():  # Q = 0: the draws' values are psi^T w alone
        for head in (agent.critic_target.q3, agent.critic_target.q6):
            head.weight.zero_()
            head.bias.zero_()
    g = torch.Generator(device="cuda").manual_seed(6)
    while True:
        states = torch.randn(4, OBS, device="cuda", generator=g)
        if features.cell(states).unique().numel() == 4:
            break
    on_path, off_path = -torch.ones(ACT, device="cuda"), torch.ones(ACT, device="cuda")
    obs, nxt = states[:3], states[1:]
    action = on_path.expand(3, -1)
    window = dict(obs=obs, action=action, next_obs=nxt, reward=torch.tensor([0.0, 0.0, 1.0], device="cuda"),
                  discount=torch.tensor([0.99, 0.99, 0.0], device="cuda"), noise=torch.zeros(3, 2, device="cuda"))
    own = torch.stack([on_path.expand(3, -1), off_path.expand(3, -1)])

    def bootstrap(agent, next_obs, codes):
        return own, torch.zeros(2, 3, device="cuda")

    prior = torch.zeros(2, features.cells, features.block, device="cuda")
    weights, _ = rl.fit_draws(agent, bootstrap, window, features.cell(obs), features.cell(nxt), prior, 0.0, 1e-8,
                              2, 64, torch.zeros(2, args.code_dim, device="cuda"))
    value = rl.epistemic(weights, features.cell(obs[:1]), features.hats(action[:1]))[:, 0]
    assert value[0].item() == pytest.approx(0.99 ** 2, abs=1e-3)
    assert abs(value[1].item()) < 1e-3


def test_bootstrap_and_actor_losses_compile_and_stay_isolated():
    agent, args = make_agent()
    n = 64
    obs = torch.randn(n, OBS, device="cuda")
    codes = torch.randn(K, args.code_dim, device="cuda")
    # broadcast bootstrap == tiling every draw through the full networks
    with torch.no_grad():
        agent.thompson.net[0].weight.normal_(0, 0.5)
        action, q = rl.bootstrap_chunk(agent, obs, codes)
        tiled = obs.repeat(K, 1)
        a_ref = agent.thompson(tiled, codes.repeat_interleave(n, 0))
        q_ref = agent.q_values(tiled, a_ref, target=True).min(1).values
    torch.testing.assert_close(action, a_ref.view(K, n, -1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q, q_ref.view(K, n), rtol=1e-4, atol=1e-4)
    compiled = torch.compile(rl.bootstrap_chunk, fullgraph=True, dynamic=False)(agent, obs, codes)
    for e, c in zip((action, q), compiled):
        torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-4)
    cell = agent.features.cell(obs)
    sample = torch.randint(0, K, (n,), device="cuda")
    weights = 10.0 * torch.randn(K, agent.features.cells, agent.features.block, device="cuda")
    loss, exploit_q, _, _ = rl.actor_loss(agent, obs, obs, cell, sample, codes, weights)
    exploit_grads = torch.autograd.grad(-exploit_q, list(agent.thompson.parameters()), allow_unused=True,
                                        retain_graph=True)
    assert all(g is None or g.abs().sum() == 0 for g in exploit_grads)
    grads = torch.autograd.grad(loss, list(agent.critic.parameters()) + list(agent.encoder.parameters()),
                                allow_unused=True)
    assert all(g is None or g.abs().sum() == 0 for g in grads)
    compiled = torch.compile(rl.actor_loss, fullgraph=True, dynamic=False)(agent, obs, obs, cell, sample, codes, weights)
    for e, c in zip(rl.actor_loss(agent, obs, obs, cell, sample, codes, weights), compiled):
        torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-4)


def test_refit_cost_at_halfcheetah_scale():
    """Measured, not asserted tightly: full window (8 x 16384 rows), K = 15, HalfCheetah-sized networks."""
    obs_dim, act_dim, n, samples = 17, 6, 131_072, 15
    configure_runtime()  # the trainer's precision settings
    torch.backends.cuda.preferred_linalg_library("cusolver")
    args = rl.Args()
    agent = rl.Agent(obs_dim, act_dim, args).cuda()
    raw = torch.randn(n, obs_dim, device="cuda")
    agent.features.start(raw[:16384])
    action = torch.rand(n, act_dim, device="cuda") * 0.4
    nxt = 0.9 * raw + 0.3 * torch.randn(n, obs_dim, device="cuda")
    window = dict(obs=raw, action=action, next_obs=nxt, reward=torch.randn(n, device="cuda"),
                  discount=torch.full((n,), 0.99, device="cuda"), noise=torch.randn(n, samples, device="cuda"))
    cell, next_cell = agent.features.cell(raw), agent.features.cell(nxt)
    codes = torch.randn(samples, args.code_dim, device="cuda")
    prior = 200.0 * torch.randn(samples, agent.features.cells, agent.features.block, device="cuda")
    bootstrap = torch.compile(rl.bootstrap_chunk, fullgraph=True, dynamic=False)

    def run(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - start

    def forward():
        for start in range(0, n, args.posterior_chunk):
            bootstrap(agent, nxt[start:start + args.posterior_chunk], codes)

    for _ in range(2):  # compile + warm
        rl.fit_draws(agent, bootstrap, window, cell, next_cell, prior, 0.2, 1e-6, args.solve_group,
                     args.posterior_chunk, codes)
    torch.cuda.reset_peak_memory_stats()
    stats = SolveStats()
    (weights, _), total = run(lambda: rl.fit_draws(agent, bootstrap, window, cell, next_cell, prior, 0.2, 1e-6,
                                                   args.solve_group, args.posterior_chunk, codes, stats=stats))
    _, fwd = run(forward)
    next_action = torch.rand(args.solve_group, n, act_dim, device="cuda") * 0.4
    index, value = rl.residual_design(agent.features, cell, action, next_cell, next_action, window["discount"])
    y = torch.randn(args.solve_group, n, device="cuda")
    dim = agent.features.cells * agent.features.block
    (gram, rhs), assembly = run(lambda: assemble(index, value, y, dim))
    _, solve = run(lambda: solve_draws(gram, rhs, prior[:args.solve_group].flatten(1), 1e-6))
    groups = math.ceil(samples / args.solve_group)
    print(f"\nrefit: total {total:.3f}s | bootstrap forward {fwd:.3f}s | per group of {args.solve_group}: "
          f"assembly {assembly:.3f}s, solve {solve:.3f}s (x{groups}) | peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB | d={dim}, active draw0="
          f"{int((gram[0].diagonal() > 0).sum())}")
    assert torch.isfinite(weights).all()
    print(f"solver {stats.scalars()}")
