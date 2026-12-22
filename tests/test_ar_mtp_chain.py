"""Contracts of the AR-MTP Beta chain: control limit, causality, host/device agreement, host draws."""
import numpy as np
import torch
from scipy import stats
from torch.distributions import Beta

from cleanrl.shared.ar_mtp_chain import ARMTPChain, ARMTPSampler, ValueChain


def inputs(rows, act_dim, width, seed):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.nn.functional.normalize(torch.randn(rows, width, generator=generator), dim=-1)
    logits = torch.randn(rows, 2 * act_dim, generator=generator).abs() * 3.0  # concentrations ~2 to ~20
    return hidden, logits


def coupled(act_dim, width=64, seed=0):
    torch.manual_seed(seed)
    chain = ARMTPChain(act_dim, width, width)
    with torch.no_grad():
        chain.gain.normal_(0.0, 0.7)
        chain.down_t.mul_(10.0)
    return chain


def test_zero_gain_is_the_factorized_control():
    act_dim = 6
    hidden, logits = inputs(32, act_dim, 64, seed=1)
    native = torch.rand(32, act_dim, generator=torch.Generator().manual_seed(2))
    chain = ARMTPChain(act_dim).double()
    log_prob, _ = chain.log_probs(hidden.double(), logits.double(), native.double())
    sa, sb = torch.nn.functional.softplus(logits.double()).chunk(2, -1)
    torch.testing.assert_close(log_prob, Beta(1 + sa, 1 + sb).log_prob(native.double()))


def test_conditionals_depend_only_on_earlier_joints():
    act_dim = 5
    hidden, logits = inputs(8, act_dim, 64, seed=3)
    native = torch.rand(8, act_dim, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    chain = coupled(act_dim).double()
    jacobian = torch.autograd.functional.jacobian(
        lambda u: torch.stack(chain(hidden.double(), logits.double(), u)[:2]).sum(1), native)
    influence = jacobian.abs().sum((0, 2))  # [i, j]: does joint j move joint i's conditional
    lower = torch.ones(act_dim, act_dim, dtype=torch.bool).tril(-1)
    assert torch.all(influence[~lower] == 0) and torch.all(influence[lower] > 0)


def test_value_chain_baseline_reads_only_earlier_joints():
    act_dim = 5
    hidden, _ = inputs(8, act_dim, 64, seed=5)
    torch.manual_seed(6)
    chain = ValueChain(act_dim).double()
    with torch.no_grad():
        chain.readout.normal_()
    native = torch.rand(8, act_dim, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    jacobian = torch.autograd.functional.jacobian(lambda u: chain(hidden.double(), u).sum(0), native)
    influence = jacobian.abs().sum(1)  # [k - 1, j]: does joint j move delta_k
    lower = torch.ones(act_dim, act_dim, dtype=torch.bool).tril(-1)[1:]
    assert torch.all(influence[~lower] == 0) and torch.all(influence[lower] > 0)


def test_host_concentrations_match_device_conditionals():
    rows, act_dim = 256, 6
    hidden, logits = inputs(rows, act_dim, 64, seed=8)
    chain = coupled(act_dim, seed=9)
    sampler = ARMTPSampler(chain, rows, -np.ones(act_dim), np.ones(act_dim), seed=10)
    native, actions = sampler(np.ascontiguousarray(hidden.numpy()), np.ascontiguousarray(logits.numpy()))
    with torch.no_grad():
        alpha, beta, g, _ = chain.double()(hidden.double(), logits.double(), torch.as_tensor(native).double())
    assert g[:, 1:].abs().mean() > 0.1  # the coupling is actually exercised
    np.testing.assert_allclose(sampler.concentrations[..., 0], alpha.numpy(), rtol=5e-4)
    np.testing.assert_allclose(sampler.concentrations[..., 1], beta.numpy(), rtol=5e-4)
    np.testing.assert_allclose(actions, -1.0 + 2.0 * native, atol=1e-6)


def test_host_draws_follow_their_conditionals():
    """Probability integral transform of every draw under its own conditional is uniform."""
    rows, act_dim = 20000, 4
    hidden, logits = inputs(rows, act_dim, 64, seed=11)
    chain = coupled(act_dim, seed=12)
    sampler = ARMTPSampler(chain, rows, np.zeros(act_dim), np.ones(act_dim), seed=13)
    native, _ = sampler(np.ascontiguousarray(hidden.numpy()), np.ascontiguousarray(logits.numpy()))
    alpha, beta = sampler.concentrations[..., 0], sampler.concentrations[..., 1]
    for i in range(act_dim):
        pit = stats.beta.cdf(native[:, i].astype(np.float64), alpha[:, i], beta[:, i])
        assert stats.kstest(pit, "uniform").pvalue > 1e-3
