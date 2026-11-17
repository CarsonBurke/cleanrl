import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cleanrl.shared.host_population_actor import make_population_actor

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v10_min.py"
SPEC = importlib.util.spec_from_file_location("mw_explore_v10_min", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64


def build(**overrides):
    torch.manual_seed(0)
    args = MW.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, **overrides)
    layout = MW.Layout(OBS, 2 * ACT, 43)
    state = MW.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = MW.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    return args, layout, state, meta, generator


def perturb_heads(meta, scale=1e-2, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for parameter in meta.flat.parameters():
            parameter.add_(scale * torch.randn(parameter.shape, device="cuda", generator=gen))


def rollout(meta, weights, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    n = AGENTS * ENVS
    data = {"obs": torch.randn(n, STEPS, OBS, device="cuda", generator=gen),
            "native": torch.rand(n, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01,
            "outer_adv": torch.randn(n, STEPS, device="cuda", generator=gen)}
    with torch.no_grad():
        alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
    data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
    return data


def setup_write(seed=0, **overrides):
    args, layout, state, meta, generator = build(**overrides)
    perturb_heads(meta, seed=seed)
    noise = meta.draw_noise(AGENTS, generator)
    with torch.no_grad():
        weights = meta.sample(state, noise)
    data = rollout(meta, weights, seed)
    gradient, _ = MW.policy_gradient(meta, weights, state, data, AGENTS)
    return args, layout, state, meta, generator, noise, weights, data, gradient


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


TAGS = ("level", "write_change", "pg_write_change", "sign_agreement", "pg_up", "write_up", "pg_up_write_down")


def test_gradient_write_lands_on_the_budget_along_the_gradient():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    after, kl = MW.gradient_write(meta, state, gradient, data, noise)
    assert ((kl >= 0.5 * args.write_kl) & (kl <= 2.0 * args.write_kl)).all(), kl
    step = MW.weight_step(layout, state, after)
    assert (torch.nn.functional.cosine_similarity(step, gradient, dim=1) > 0.99).all()


def test_entropy_matches_torch_and_an_unchanged_state_moves_nothing():
    args, layout, state, meta, generator, noise, weights, data, gradient = setup_write()
    base, write, pg = MW.entropy_changes(meta, state, state, state, noise, data)
    expected = torch.distributions.Beta(data["alpha"], data["beta"]).entropy().sum(-1)
    torch.testing.assert_close(base, expected.unflatten(0, (AGENTS, ENVS)).mean((1, 2)))
    assert write.abs().max() == 0 and pg.abs().max() == 0


def test_rates_do_not_count_an_identity_write_as_lowering():
    named = {}
    write = torch.tensor([0.0, -1e-3, 2e-3], device="cuda")
    pg = torch.tensor([1e-3, 1e-3, -1e-3], device="cuda")
    MW.log_entropy_agreement(named, "e/", torch.zeros(3, device="cuda"), write, pg, torch.ones(3, dtype=torch.bool,
                                                                                               device="cuda"))
    assert set(named) == {f"e/{t}" for t in TAGS}
    assert float(named["e/pg_up_write_down"]) == pytest.approx(1 / 3)
    assert float(named["e/write_up"]) == pytest.approx(1 / 3)


def test_run_logs_entropy_agreement_in_and_out_of_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="ent", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=False, entropy_interval=1, adam_features=True)
    run = Path(MW.main(args))
    scalars = read_scalars(run)
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    for prefix in ("entropy/", "entropy/oos_"):
        for tag in TAGS:
            assert scalars.get(prefix + tag), prefix + tag
    assert len(scalars["entropy/write_change"]) == iterations
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
