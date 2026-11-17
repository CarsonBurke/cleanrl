import importlib.util
import math
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / f"cleanrl/meta_writer/ppo_continuous_action_{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V7, V8 = load("mw_explore_v7"), load("mw_explore_v8")
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64
TAGS = ("level", "write_change", "pg_write_change", "sign_agreement", "pg_up", "write_up", "pg_up_write_down")


def build():
    torch.manual_seed(0)
    args = V7.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, noise="power_spherical")
    layout = V7.Layout(OBS, 2 * ACT, 43)
    state = V7.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = V7.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    gen = torch.Generator(device="cuda").manual_seed(0)
    data = {"obs": torch.randn(AGENTS * ENVS, STEPS, OBS, device="cuda", generator=gen),
            "native": torch.rand(AGENTS * ENVS, STEPS, ACT, device="cuda", generator=gen) * 0.98 + 0.01}
    return layout, state, meta, meta.draw_noise(state, gen), data


def test_entropy_matches_torch_and_an_unchanged_state_moves_nothing():
    layout, state, meta, noise, data = build()
    base, write, gradient = V7.entropy_changes(meta, state, state, state, noise, data)
    alpha, beta, _ = meta.policy(meta.actor(meta.sample(state, noise), data["obs"]), data["native"])
    expected = torch.distributions.Beta(alpha, beta).entropy().sum(-1).unflatten(0, (AGENTS, ENVS)).mean((1, 2))
    torch.testing.assert_close(base, expected)
    assert write.abs().max() == 0 and gradient.abs().max() == 0


def test_gradient_write_state_moves_only_weights_and_along_the_step():
    layout, state, meta, noise, data = build()
    # A PG step is tangent at the mean rows (policy_gradient projects it), as in every real call.
    raw = {n: torch.randn(state[n].shape, device="cuda") * 1e-4 for n in V7.GROUPS}
    step = layout.flatten({n: (V7.tangent(state[n], v) if n != "scalars" else v) for n, v in raw.items()})
    after = V7.gradient_write_state(layout, state, step)
    for name in state:
        if name not in V7.GROUPS:
            assert torch.equal(after[name], state[name]), name
    moved = V7.weight_step(layout, state, after)
    torch.testing.assert_close(moved, step, rtol=0, atol=1e-6)  # chord = tangent step to second order


def test_agreement_rates_count_a_narrowing_write_against_a_widening_pg():
    named, mask = {}, torch.tensor([True, True, True, False], device="cuda")
    write = torch.tensor([-1e-3, 2e-3, -1e-4, 5.0], device="cuda")
    gradient = torch.tensor([1e-3, 1e-3, -1e-3, -5.0], device="cuda")
    V7.log_entropy_agreement(named, "entropy/", torch.zeros(4, device="cuda"), write, gradient, mask)
    assert set(named) == {f"entropy/{t}" for t in TAGS}
    expected = {"sign_agreement": 2 / 3, "pg_up": 2 / 3, "write_up": 1 / 3, "pg_up_write_down": 1 / 3}
    for tag, value in expected.items():
        assert float(named[f"entropy/{tag}"]) == pytest.approx(value), tag
    assert float(named["entropy/write_change"]) == pytest.approx(3e-4)


@pytest.mark.parametrize("module", (V7, V8), ids=("v7", "v8"))
def test_deployment_logs_in_and_out_of_sample_entropy_agreement(tmp_path, monkeypatch, module):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = module.Args(exp_name="e", noise="power_spherical", num_agents=2, num_envs=4, num_steps=256, env_threads=2,
                       compile=False, checkpoint_interval=4, diagnostic_interval=2, critic_epochs=2,
                       lifetime_steps=12 * 4 * 256, total_timesteps=12 * 4 * 256, meta_learning_rate=1e-3)
    run = Path(module.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    for prefix in ("entropy/", "entropy/oos_"):
        for tag in TAGS:
            assert scalars.get(prefix + tag) and all(math.isfinite(v) for v in scalars[prefix + tag]), prefix + tag
    assert all(0 <= v <= 1 for v in scalars["entropy/sign_agreement"] + scalars["entropy/oos_pg_up_write_down"])
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3


BUDGET = 0.01


def per_agent(fn):
    """kl_at from a per-agent closed form fn(agent index, scale (A,)) -> (A,)."""
    return lambda scale: fn(torch.arange(scale.shape[0], device=scale.device), scale.double())


@pytest.mark.parametrize("module", (V7, V8), ids=("v7", "v8"))
def test_solve_hits_the_budget_at_1e8_over_and_through_a_fp32_noise_floor(module):
    c = torch.tensor([1e8 * BUDGET, 3e3 * BUDGET, 1e12 * BUDGET, 0.5 * BUDGET], dtype=torch.float64, device="cuda")

    def kl(agent, s):
        quadratic = c * s ** 2
        saturating = c * s ** 2 / (1.0 + 30.0 * s)  # KL grows slower than s^2: v13's single rescale overshoots
        quartic = c * s ** 4  # the first rescale lands at budget^2 / c ~ 1e-14: below the fp32 floor
        true = torch.stack((quadratic, saturating, quartic, quadratic))[agent, agent]
        return torch.where(true < 1e-7, torch.full_like(true, -2.3e-8), true)  # fp32 closed-form KL noise

    full = kl(torch.arange(4, device="cuda"), torch.ones(4, dtype=torch.float64, device="cuda"))
    bad = torch.zeros(4, dtype=torch.bool, device="cuda")
    scale, fired, written = module.solve_trust_scale(per_agent(kl), full, BUDGET, bad)
    assert ((written[:3] >= 0.5 * BUDGET) & (written[:3] <= 2.0 * BUDGET)).all(), written
    torch.testing.assert_close(scale[0], torch.tensor(1e-4, dtype=torch.float64, device="cuda"))
    assert not fired[0] and fired[2]  # the safeguard fires only on the noise-floor agent
    assert scale[2] < 1e-2  # never the v13 failure: a jump toward scale 1 (written 1e5 nats)
    assert scale[3] == 1.0 and float(written[3]) == pytest.approx(0.5 * BUDGET)  # under budget: untouched


@pytest.mark.parametrize("module", (V7, V8), ids=("v7", "v8"))
def test_solve_isolates_bad_agents_and_stays_differentiable(module):
    p = torch.tensor([1e4 * BUDGET, 1e6 * BUDGET], dtype=torch.float64, device="cuda", requires_grad=True)
    kl_at = per_agent(lambda agent, s: p[agent] * s ** 2)
    full = kl_at(torch.ones(2, device="cuda"))
    scale, fired, _ = module.solve_trust_scale(kl_at, full, BUDGET, torch.tensor([False, True], device="cuda"))
    assert scale[1] == 0 and not fired.any()
    scale[0].backward()
    expected = -0.5 * math.sqrt(BUDGET) * float(p[0].detach()) ** -1.5  # d sqrt(budget / p) / dp
    assert float(p.grad[0]) == pytest.approx(expected, rel=1e-6)


def test_deployed_writes_never_exceed_twice_the_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = V8.Args(exp_name="k", noise="power_spherical", num_agents=2, num_envs=4, num_steps=256, env_threads=2,
                   compile=False, checkpoint_interval=4, diagnostic_interval=2, critic_epochs=2,
                   lifetime_steps=12 * 4 * 256, total_timesteps=12 * 4 * 256, meta_learning_rate=1e-3)
    run = Path(V8.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert max(scalars["write/kl_max"]) <= 2.0 * args.write_kl
    assert scalars["write/safeguard_fired"] and max(scalars["write/isolated"]) == 0
