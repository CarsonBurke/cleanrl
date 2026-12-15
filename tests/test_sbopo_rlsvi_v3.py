"""CUDA contracts for SBOPO-RLSVI v3 (fitted RLSVI on compact cell x knot features); run through mlq."""
import time

import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v3 as rl
from cleanrl.shared.runtime import configure_runtime

OBS, ACT, K = 5, 2, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(obs_dim=OBS, act_dim=ACT, **overrides):
    fields = dict(actor_hidden=64, hidden_dim=64, zs_dim=32, code_dim=8, hash_planes=4, action_knots=5)
    fields.update(overrides)
    args = rl.Args(**fields)
    agent = rl.Agent(obs_dim, act_dim, args).cuda()
    agent.features.start(torch.randn(8192, obs_dim, device="cuda"))
    return agent, args


def dense_psi(agent, cell, hats):
    psi = torch.zeros(cell.shape[0], agent.features.cells, agent.features.block, device="cuda")
    psi[torch.arange(cell.shape[0], device="cuda"), cell] = hats
    return psi.flatten(1)


def test_features_are_compact_partitions_of_unity():
    agent, _ = make_agent()
    action = torch.rand(4096, ACT, device="cuda") * 2 - 1
    hats = agent.features.hats(action).view(4096, ACT, -1) / agent.features.scale
    torch.testing.assert_close(hats.sum(-1), torch.ones(4096, ACT, device="cuda"))
    assert ((hats > 0).sum(-1) <= 2).all()  # compact: at most two live knots per joint
    prior = (agent.features.hats(action).square().sum(-1)).mean()
    assert prior.item() == pytest.approx(1.0, rel=0.05)  # prior std of psi^T w is beta
    cells = agent.features.cell(torch.randn(65536, OBS, device="cuda"))
    assert cells.min() >= 0 and cells.max() < agent.features.cells


def test_block_solve_matches_dense_closed_form_and_draws_have_the_posterior_covariance():
    agent, _ = make_agent(hash_planes=1, action_knots=3)
    g = torch.Generator(device="cuda").manual_seed(2)
    n, sigma, beta = 400, 0.5, 3.0
    lam = sigma ** 2 / beta ** 2
    cell = agent.features.cell(torch.randn(n, OBS, device="cuda", generator=g))
    hats = agent.features.hats(torch.rand(n, ACT, device="cuda", generator=g) * 2 - 1)
    psi = dense_psi(agent, cell, hats).double()
    d = psi.shape[1]
    y = torch.randn(K, n, device="cuda", generator=g)
    w0 = beta * torch.randn(K, agent.features.cells, agent.features.block, device="cuda", generator=g)
    w = rl.solve_blocks(rl.block_gram(cell, hats, agent.features.cells),
                        rl.block_moment(cell, hats, y, agent.features.cells), w0, lam)
    eye = torch.eye(d, dtype=torch.float64, device="cuda")
    expected = torch.linalg.solve(psi.T @ psi + lam * eye, psi.T @ y.double().T + lam * w0.flatten(1).double().T)
    torch.testing.assert_close(w.flatten(1).double(), expected.T, rtol=1e-4, atol=1e-4)
    # perturbed targets y = y0 + s c, w0 ~ N(0, beta^2): Cov(w) = s^2 (G + l I)^-1
    draws = 20_000
    y = (psi[:, :1].T.float() + sigma * torch.randn(draws, n, device="cuda", generator=g))
    w0 = beta * torch.randn(draws, agent.features.cells, agent.features.block, device="cuda", generator=g)
    w = rl.solve_blocks(rl.block_gram(cell, hats, agent.features.cells),
                        rl.block_moment(cell, hats, y, agent.features.cells), w0, lam).flatten(1).double()
    posterior = sigma ** 2 * torch.linalg.inv(psi.T @ psi + lam * eye)
    assert (torch.cov(w.T) - posterior).norm() < 0.05 * posterior.norm()


def test_untouched_features_keep_the_prior_draw_exactly():
    agent, _ = make_agent()
    g = torch.Generator(device="cuda").manual_seed(3)
    n = 2048
    cell = agent.features.cell(torch.randn(n, OBS, device="cuda", generator=g))
    hats = agent.features.hats(0.1 * torch.rand(n, ACT, device="cuda", generator=g))  # knots 0 and 0.5 only
    gram = rl.block_gram(cell, hats, agent.features.cells)
    w0 = 50.0 * torch.randn(K, agent.features.cells, agent.features.block, device="cuda", generator=g)
    y = 10.0 * torch.randn(K, n, device="cuda", generator=g)
    w = rl.solve_blocks(gram, rl.block_moment(cell, hats, y, agent.features.cells), w0, 1e-8)
    untouched = gram.diagonal(dim1=1, dim2=2) == 0
    assert untouched.float().mean() > 0.5
    assert torch.equal(w[:, untouched], w0[:, untouched])


def test_hc_scale_posterior_stays_at_the_prior_off_data_and_concentrates_on_data():
    """131k rows of HalfCheetah shape (17 + 6) with policy actions in a narrow band: draws must agree on
    the band and keep (most of) the prior spread at random or flipped actions."""
    obs_dim, act_dim, n = 17, 6, 131_072
    agent, args = make_agent(obs_dim, act_dim, hash_planes=7, action_knots=5)
    g = torch.Generator(device="cuda").manual_seed(4)
    raw = torch.randn(n, obs_dim, device="cuda", generator=g)
    agent.features.start(raw[:16384])
    band = 0.3 + 0.1 * torch.tanh(raw[:, :act_dim]) + 0.02 * torch.randn(n, act_dim, device="cuda", generator=g)
    cell, hats = agent.features.cell(raw), agent.features.hats(band)
    cells = agent.features.cells
    gram = rl.block_gram(cell, hats, cells)
    beta, sigma, samples = 200.0, 0.2, 15
    lam = sigma ** 2 / beta ** 2
    reward = raw[:, 0] + band[:, 0]
    y = reward[None] + sigma * torch.randn(samples, n, device="cuda", generator=g)  # terminal transitions
    w0 = beta * torch.randn(samples, cells, agent.features.block, device="cuda", generator=g)
    w = rl.solve_blocks(gram, rl.block_moment(cell, hats, y, cells), w0, lam)
    probe = slice(0, 8192)
    on = rl.epistemic(w, cell[probe], hats[probe]).std(0).mean() / beta
    random_action = torch.rand(8192, act_dim, device="cuda", generator=g) * 2 - 1
    off = rl.epistemic(w, cell[probe], agent.features.hats(random_action)).std(0).mean() / beta
    flipped = rl.epistemic(w, cell[probe], agent.features.hats(-band[probe])).std(0).mean() / beta
    constrained = rl.effective_constrained(gram, lam)
    print(f"\nHC scale: d={cells * agent.features.block} constrained={constrained:.0f} "
          f"on={on:.4f} beta random={off:.3f} beta flipped={flipped:.3f} beta")
    assert on < 0.02
    assert off > 0.4 and flipped > 0.5
    assert constrained < 0.5 * cells * agent.features.block


def test_each_draw_bootstraps_through_its_own_action_and_weights():
    agent, args = make_agent()
    g = torch.Generator(device="cuda").manual_seed(5)
    n, cells, block = 1024, agent.features.cells, agent.features.block
    raw = torch.randn(n, OBS, device="cuda", generator=g)
    nxt = raw + 0.1 * torch.randn(n, OBS, device="cuda", generator=g)
    action = 0.2 * torch.rand(n, ACT, device="cuda", generator=g)
    window = dict(obs=raw, action=action, next_obs=nxt, reward=torch.randn(n, device="cuda", generator=g),
                  discount=torch.full((n,), 0.99, device="cuda"), noise=torch.randn(n, K, device="cuda", generator=g),
                  hats=agent.features.hats(action))
    with torch.no_grad():  # make the Thompson actor depend on its code
        agent.thompson.net[0].weight.normal_(0, 0.5)
    cell, next_cell = agent.features.cell(raw), agent.features.cell(nxt)
    gram = rl.block_gram(cell, window["hats"], cells)
    codes = torch.randn(K, args.code_dim, device="cuda", generator=g)
    prior = 5.0 * torch.randn(K, cells, block, device="cuda", generator=g)
    weights = prior.clone()
    rl.fit_draws(agent, rl.bootstrap_chunk, window, cell, next_cell, gram, weights, codes, prior, 0.3, 1e-4, 1, 512)
    # manual backup for draw k through ITS action a_k(s') and ITS prior weights
    k = 2
    with torch.no_grad():
        a_k = agent.thompson(nxt, codes[k].expand(n, -1))
        q_next = agent.q_values(nxt, a_k, target=True).min(1).values
        q_base = agent.q_values(raw, action, target=True).min(1).values
        epi_next = (prior[k, next_cell] * agent.features.hats(a_k)).sum(-1)
        y = window["reward"] + 0.3 * window["noise"][:, k] + 0.99 * (q_next + epi_next) - q_base
    expected = rl.solve_blocks(gram, rl.block_moment(cell, window["hats"], y[None], cells), prior[k:k + 1], 1e-4)
    torch.testing.assert_close(weights[k], expected[0], rtol=1e-4, atol=1e-3)
    # another code changes the design: the draws are not one shared backup
    other = codes.clone()
    other[k] = torch.randn(args.code_dim, device="cuda", generator=g)
    moved = prior.clone()
    rl.fit_draws(agent, rl.bootstrap_chunk, window, cell, next_cell, gram, moved, other, prior, 0.3, 1e-4, 1, 512)
    assert (moved[k] - weights[k]).abs().max() > 1e-3
    torch.testing.assert_close(moved[k + 1], weights[k + 1])


def test_actor_losses_reach_only_their_own_networks_and_compile_matches_eager():
    agent, args = make_agent()
    n = 64
    obs, raw = torch.randn(n, OBS, device="cuda"), torch.randn(n, OBS, device="cuda")
    cell = agent.features.cell(raw)
    sample = torch.randint(0, K, (n,), device="cuda")
    codes = torch.randn(K, args.code_dim, device="cuda")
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
    eager = rl.bootstrap_chunk(agent, obs, codes)
    compiled = torch.compile(rl.bootstrap_chunk, fullgraph=True, dynamic=False)(agent, obs, codes)
    for e, c in zip(eager, compiled):
        torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-4)


def test_refit_cost_at_halfcheetah_scale():
    """Measured, not asserted tightly: full window (8 x 16384 rows), K = 15, HalfCheetah-sized networks."""
    obs_dim, act_dim, n, samples = 17, 6, 131_072, 15
    configure_runtime()  # the trainer's precision settings
    args = rl.Args()
    agent = rl.Agent(obs_dim, act_dim, args).cuda()
    raw = torch.randn(n, obs_dim, device="cuda")
    agent.features.start(raw[:16384])
    action = torch.rand(n, act_dim, device="cuda") * 0.4
    window = dict(obs=raw, action=action, next_obs=raw + 0.05, reward=torch.randn(n, device="cuda"),
                  discount=torch.full((n,), 0.99, device="cuda"), noise=torch.randn(n, samples, device="cuda"),
                  hats=agent.features.hats(action))
    cell, next_cell = agent.features.cell(raw), agent.features.cell(raw + 0.05)
    cells, block = agent.features.cells, agent.features.block
    gram = sum(rl.block_gram(cell[i:i + 16384], window["hats"][i:i + 16384], cells) for i in range(0, n, 16384))
    codes = torch.randn(samples, args.code_dim, device="cuda")
    prior = 200.0 * torch.randn(samples, cells, block, device="cuda")
    weights = prior.clone()
    bootstrap = torch.compile(rl.bootstrap_chunk, fullgraph=True, dynamic=False)
    for _ in range(2):  # compile + warm
        rl.fit_draws(agent, bootstrap, window, cell, next_cell, gram, weights, codes, prior, 0.2, 1e-6,
                     args.sweeps, args.posterior_chunk)
    torch.cuda.synchronize()
    start = time.perf_counter()
    rl.fit_draws(agent, bootstrap, window, cell, next_cell, gram, weights, codes, prior, 0.2, 1e-6,
                 args.sweeps, args.posterior_chunk)
    torch.cuda.synchronize()
    total = time.perf_counter() - start
    start = time.perf_counter()
    rl.fit_draws(agent, bootstrap, window, cell, next_cell, gram, weights, codes, prior, 0.2, 1e-6, 0,
                 args.posterior_chunk)
    torch.cuda.synchronize()
    forward = time.perf_counter() - start
    start = time.perf_counter()
    slot_gram = rl.block_gram(cell[:16384], window["hats"][:16384], cells)
    torch.cuda.synchronize()
    print(f"\nrefit: total {total:.3f}s (bootstrap forward {forward:.3f}s, {args.sweeps} sweeps "
          f"{total - forward:.3f}s), slot gram {time.perf_counter() - start:.4f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, d={cells * block}")
    assert torch.isfinite(weights).all() and slot_gram.isfinite().all()
