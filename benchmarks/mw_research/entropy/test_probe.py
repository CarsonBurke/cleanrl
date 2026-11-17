"""Pins the entropy probe's instrumentation: route reconstruction is exact, h is the entropy gradient, and the
first-order route terms add up to the finite-difference entropy change of a small write."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_min_entropy_probe as P  # noqa: E402

M = P.M


def make_case(seed=0):
    torch.manual_seed(seed)
    args = M.Args(num_agents=2, num_envs=4, num_steps=64, writer_dim=64, writer_layers=1)
    layout = M.Layout(17, 12, 43)
    meta = P.ProbedMetaWriter(layout, args, torch.full((6,), float(np.log(2.0)), device="cuda")).cuda()
    meta.kept_raw = []
    with torch.no_grad():
        for p in (meta.flat.delta.weight, meta.flat.gate.weight):
            p.normal_(0, 0.05)
    state = M.initial_state(layout, args, "cuda", [1, 2])
    gen = torch.Generator(device="cuda").manual_seed(3)
    noise = meta.draw_noise(2, gen)
    weights = meta.sample(state, noise)
    n = 2 * args.num_envs
    data = {"obs": torch.randn(n, 64, 17, device="cuda"),
            "native": torch.rand(n, 64, 6, device="cuda").clamp(0.02, 0.98),
            "outer_adv": torch.randn(n, 64, device="cuda")}
    alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
    return args, layout, meta, state, noise, weights, data


def test_probe_decomposition_is_exact_and_first_order_consistent():
    args, layout, meta, state, noise, weights, data = make_case()
    gradient = M.policy_gradient(meta, weights, state, data, 2)
    graphs, aux = M.write_population(meta, state, gradient, data, noise, 2)
    raws = meta.kept_raw
    assert len(raws) == 2 and raws[0].requires_grad
    new = {n: torch.cat([g[n] for g in graphs]).detach() for n in state}
    probe = P.Probe(meta, layout, args, 2, Path("/dev/null"))
    probe.last_scale = aux["trust_scale"]
    snapshot = {n: p.detach().clone() + 0.01 for n, p in meta.flat.named_parameters()}
    with torch.no_grad():
        probe.on_write(1, state, new, graphs, gradient, weights, data, noise, snapshot, meta.flat,
                       torch.ones(2, device="cuda"))
    r = probe.rows[-1]
    assert r["recon_err"].max() < 1e-5
    np.testing.assert_allclose(r["fo_W"] + r["fo_G"], r["fo_write"], rtol=1e-4, atol=1e-9)
    # finite difference = first order + half the curvature, up to third order
    np.testing.assert_allclose(r["dH_write"], r["fo_write"] + 0.5 * r["curv_write"],
                               rtol=0.05, atol=1e-4 * np.abs(r["fo_write"]).max() + 1e-7)
    assert np.isfinite(r["meta_turn_cos"]).all() and np.isfinite(r["dH_cum"]).all()
    for name in ("pg", "ema09", "cum"):
        assert (r[f"kl_{name}"] < 2 * args.write_kl).all()
    # credit: d loss / d raw exists and is consistent
    lp = meta.logp(meta.sample(graphs[0], M.agent_rows(noise, 0)), M.agent_data(data, 0, args.num_envs))
    loss = -(M.agent_data(data, 0, args.num_envs)["outer_adv"] * lp).mean()
    (c,) = torch.autograd.grad(loss, [raws[0]])
    assert c.abs().sum() > 0
    probe.meta_credit(-c.expand(2, -1).detach(), state)
    assert torch.isfinite(probe.pending["c_cos_h"]).all()


def test_entropy_gradient_matches_finite_difference():
    args, layout, meta, state, noise, weights, data = make_case(1)
    probe = P.Probe(meta, layout, args, 2, Path("/dev/null"))
    h = P.entropy_gradient(meta, weights, state, data, 2)
    v = P.tangent_flat(layout, state, torch.randn_like(h))
    v = v * (1e-3 / v.square().mean(1, keepdim=True).sqrt())
    with torch.no_grad():
        base = probe._entropy(state, noise, data)
        fd = (probe._entropy(probe.moved(state, v), noise, data) - probe._entropy(probe.moved(state, -v), noise, data)) / 2
    np.testing.assert_allclose(fd.cpu().numpy(), (h * v).sum(1).double().cpu().numpy(), rtol=0.03, atol=1e-6)
    assert torch.isfinite(base).all()
