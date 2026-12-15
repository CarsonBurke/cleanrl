"""Action-gradient Epinet identities. Run on CUDA through mlq."""
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_epinet_probe_bellman_v7 as direct
from cleanrl import ppo_continuous_action_sepclip_epinet_probe_innovation_v8 as observed
from cleanrl import ppo_continuous_action_sepclip_epinet_probe_v6 as probe


@pytest.fixture(autouse=True)
def cuda():
    assert torch.cuda.is_available()
    direct.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_frozen_warp_preserves_density_ratio_and_fisher_length():
    shape = (16, 6)
    rng = np.random.default_rng(1)
    alpha, beta = [rng.uniform(1, 50, shape).astype(np.float32) for _ in range(2)]
    y = rng.beta(alpha, beta).astype(np.float32)
    original = y.copy()
    d = rng.standard_normal(shape, dtype=np.float32)
    a, shift = probe.warp_action(y, alpha, beta, d, 0.55, -1., 2.)
    np.testing.assert_array_equal(y, original)
    np.testing.assert_allclose(((alpha * beta / (alpha + beta + 1)) * shift**2).sum(1), 0.55**2, rtol=1e-6)
    u, s, al, be, raw = [torch.as_tensor(v, device="cuda", dtype=torch.float64) for v in
                         ((a + 1) / 2, shift, alpha, beta, y)]
    inv = (u.logit() - s).sigmoid()
    jac = (inv * (1 - inv) / (u * (1 - u))).log()
    old, new = torch.distributions.Beta(al, be), torch.distributions.Beta(al + 0.5, be + 0.25)
    transformed = (new.log_prob(inv) + jac) - (old.log_prob(inv) + jac)
    torch.testing.assert_close(transformed, new.log_prob(raw) - old.log_prob(raw), atol=1e-5, rtol=1e-5)


def test_beta_advantage_integrates_to_zero_and_linear_score_is_orthogonal():
    # Gauss-Legendre is exact here since integer concentrations give polynomial densities.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    x = torch.tensor((nodes + 1) / 2, device="cuda")[:, None]
    a, b = torch.tensor([[2., 10., 3.], [8., 2., 3.]], device="cuda", dtype=torch.float64)
    probs = torch.distributions.Beta(a, b).log_prob(x).exp() * torch.tensor(weights / 2, device="cuda")[:, None]
    first, second = direct.beta_basis(a, b, x).chunk(2, dim=1)
    for v in (first, second, first * second, first.square() - 1):
        torch.testing.assert_close((probs * v).sum(0), torch.zeros_like(a), atol=1e-10, rtol=0)


@pytest.mark.parametrize("impl", [direct, observed])
def test_bellman_matches_explicit_double_precision_projected_equations(impl):
    def rand(k):
        return torch.randn(512, k, device="cuda")
    state, following, action, noise = rand(9), rand(9), rand(4), rand(16)
    state[:, -1] = following[:, -1] = 1
    reward = rand(1).flatten()
    v, adv, delta, coeff, perturb, info, *_ = impl.bellman_fit(state, following, action, reward, 0.99, noise)
    assert info == 0
    x = torch.cat((state, action), 1).double()
    d = x - 0.99 * torch.cat((following, torch.zeros_like(action)), 1).double()
    reg = torch.tensor([0.001] * 8 + [0.] + [0.01] * 4, device="cuda", dtype=torch.float64)
    projected = x.T @ d + 512 * reg.diag()
    w = torch.linalg.solve(projected, x.T @ reward.double())
    error = reward.double() - d @ w
    change = torch.linalg.solve(projected, x.T @ (error[:, None] * noise.double()))
    for actual, expected in [(v + adv, x @ w), (delta, error), (coeff[:, 0], w[9:]), (perturb, change[9:])]:
        torch.testing.assert_close(actual.double(), expected, atol=2e-4, rtol=2e-4)


def test_terminal_timeout_tail_and_cluster_resets():
    state = torch.arange(12, device="cuda", dtype=torch.float32).view(6, 2)
    terms = torch.zeros(3, 2, device="cuda")
    truncs = torch.zeros_like(terms)
    terms[0, 0] = truncs[1, 1] = 1
    tail = state[-2:] + 4
    final = state[:1] + 100
    following = direct.successors(state, tail, final, torch.tensor([3], device="cuda"), terms)
    torch.testing.assert_close(following, torch.stack((state[0]*0, state[3], state[4], final[0], *tail)))
    noise = direct.cluster_weights(terms, truncs, 16, torch.Generator(device="cuda").manual_seed(1))
    assert not torch.equal(noise[0], noise[2]) and not torch.equal(noise[3], noise[5])
    assert torch.equal(noise[2], noise[4]) and torch.equal(noise[1], noise[3])


@pytest.mark.parametrize("horizon", [1, 3, 16])
def test_multistep_stops_on_first_boundary(horizon):
    from types import SimpleNamespace
    from cleanrl import ppo_continuous_action_sepclip_epinet_probe_multistep_v9 as multi

    rewards = torch.arange(1, 15, device="cuda", dtype=torch.float32).view(7, 2)
    terms, truncs = torch.zeros_like(rewards), torch.zeros_like(rewards)
    terms[1, 0] = truncs[3, 1] = truncs[5, 1] = 1
    batch = SimpleNamespace(rewards=rewards, terminations=terms, truncations=truncs)
    following = torch.randn(14, 5, device="cuda") * (1 - terms.reshape(-1, 1))
    sums, endpoints = multi.n_step_inputs(batch, following, 0.9, horizon)
    for t in range(7):
        for lane in range(2):
            total = 0
            for k in range(min(7 - t, horizon)):
                total = total + rewards[t + k, lane] * 0.9**k
                if (t + k, lane) in {(1, 0), (3, 1), (5, 1)}:
                    break
            torch.testing.assert_close(sums[2*t + lane], total)
            torch.testing.assert_close(endpoints[2*t + lane], following[2*(t+k) + lane] * 0.9**k)


def test_persistent_probes_match_latent_context_through_resets_and_bootstraps():
    from types import SimpleNamespace
    from cleanrl import ppo_continuous_action_sepclip_epinet_probe_context_v10 as persistent

    args = persistent.Args(num_steps=8, num_envs=2, probe_steps=4)
    model = persistent.Probe(args, 3, 2, "cuda")
    model.indices = torch.randn(8, 2, model.rank, device="cuda")
    model.maps = np.zeros((8, 2, 4, 2), dtype=np.float32)
    model.maps[:, :, -1] = model.indices[:, :, :2].cpu().numpy()
    terms = torch.zeros(8, 2, device="cuda")
    truncs = torch.zeros_like(terms)
    terms[0, 0] = truncs[1, 1] = truncs[3, 1] = truncs[6, 0] = 1
    batch = SimpleNamespace(rewards=terms, terminations=terms, truncations=truncs)
    slots = torch.tensor([3, 7, 12], device="cuda")
    context, boundary = model.contexts(batch, slots)
    applied = []
    for t in range(8):
        applied.append(model.direction(np.ones((2, 3), dtype=np.float32), t))
        for end, lane in [(0, 0), (1, 1), (3, 1), (6, 0)]:
            if t == end:
                model.reset_lane(t + 1, lane)
    np.testing.assert_array_equal(np.concatenate(applied), context[:, :2].cpu().numpy())
    assert not boundary[:2].any()
    assert not boundary[3].any()
    torch.testing.assert_close(boundary[2, :model.rank], model.indices[0, 1])
    torch.testing.assert_close(boundary[4, :model.rank], model.indices[4, 0])
    torch.testing.assert_close(boundary[4, model.rank:], model.indices[4, 0] / 4)
