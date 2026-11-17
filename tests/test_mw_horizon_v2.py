"""MW horizon v2: the graded actor's exploration can be detached from the outer loss."""
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW = load("mw_horizon_v2", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v2.py")
T1 = load("test_mw_horizon_v1", "tests/test_mw_horizon_v1.py")
T1.MW = MW  # reuse v1's chain helpers on v2's module
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]


def exploration_grad(flat, meta):
    names = [n for n, _ in meta.named_parameters()]
    sizes = [p.numel() for _, p in meta.named_parameters()]
    parts = dict(zip(names, flat.split(sizes)))
    return torch.cat([parts["flat.exploration.weight"], parts["flat.exploration.bias"]])


def test_detached_exploration_gets_no_gradient_from_the_graded_rollout_without_a_trust_region():
    meta, state, generator = T1.build()
    meta.write_kl = 0.0  # no trust region: exploration reaches the outer loss only through the graded sample
    entries, noise_now, now = T1.executed_chain(meta, state, generator, 1)
    plain = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, T1.ENVS)[2]
    detached = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, T1.ENVS, detach_exploration=True)[2]
    assert exploration_grad(plain, meta).abs().max() > 0
    assert exploration_grad(detached, meta).abs().max() == 0
    # The weights' part of the meta-gradient is untouched by the detach.
    delta = dict(zip([n for n, _ in meta.named_parameters()], plain.split([p.numel() for p in meta.parameters()])))
    other = dict(zip([n for n, _ in meta.named_parameters()], detached.split([p.numel() for p in meta.parameters()])))
    torch.testing.assert_close(other["flat.delta.weight"], delta["flat.delta.weight"], rtol=0, atol=0)


def test_with_the_trust_region_exploration_still_learns_through_later_writes():
    meta, state, generator = T1.build()
    entries, noise_now, now = T1.executed_chain(meta, state, generator, 3)
    detached = MW.agent_meta_gradient(meta, entries, 0, noise_now, now, T1.ENVS, False, 2, detach_exploration=True)[2]
    assert exploration_grad(detached, meta).abs().max() > 0
    assert detached.isfinite().all()


def test_default_is_v1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    V1 = load("mw_horizon_v1", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v1.py")
    common = dict(lifetime_steps=8 * 4 * 256, total_timesteps=10 * 4 * 256, outer_window=2, **T1.E2E)
    ours = torch.load(Path(MW.main(MW.Args(exp_name="v2", **common))) / "rule.pt", weights_only=True)
    theirs = torch.load(Path(V1.main(V1.Args(exp_name="v1", **common))) / "rule.pt", weights_only=True)
    T1.assert_same_checkpoint(ours, theirs)
    flagged = torch.load(Path(MW.main(MW.Args(exp_name="v2d", detach_graded_exploration=True, **common)))
                         / "rule.pt", weights_only=True)
    assert flagged["meta_steps"] > 0
    assert not torch.equal(flagged["rule"]["flat.exploration.weight"], ours["rule"]["flat.exploration.weight"])
