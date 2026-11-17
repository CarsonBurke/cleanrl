import importlib.util
import math
from pathlib import Path

import pytest
import torch

from cleanrl.shared.trust_region import MAX_SCALE

ROOT = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"ppo_continuous_action_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MW, BASE = load("mw_explore_v12_min"), load("mw_min_v5")

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
OBS, ACT, AGENTS, ENVS, STEPS = 17, 6, 2, 4, 64
GROUPS = ("narrow", "wide", "scalars")


def build(module=MW, **overrides):
    torch.manual_seed(0)
    args = module.Args(num_agents=AGENTS, num_envs=ENVS, num_steps=STEPS, writer_dim=64, adam_features=True,
                       **overrides)
    layout = module.Layout(OBS, 2 * ACT, 43)
    state = module.initial_state(layout, args, "cuda", list(range(AGENTS)))
    meta = module.MetaWriter(layout, args, torch.zeros(ACT, device="cuda")).cuda()
    return args, layout, state, meta


def perturb(parameters, scale=1e-2, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for parameter in parameters:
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


def inputs(module, layout, state, meta, seed=0):
    noise = meta.draw_noise(AGENTS, torch.Generator(device="cuda").manual_seed(seed))
    with torch.no_grad():
        weights = meta.sample(state, noise)
    data = rollout(meta, weights, seed)
    gradient, _ = module.policy_gradient(meta, weights, state, data, AGENTS)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    extra = {name: torch.randn(AGENTS, layout.weights, device="cuda", generator=gen)
             for name in ("adam_m", "adam_v", "adam_direction")}
    return noise, data, gradient, extra


def write(module, meta, state, noise, data, gradient, extra):
    return module.write_population(meta, state, gradient, data, noise, AGENTS, extra)


@pytest.mark.parametrize("explore_kl", [0.0, 1e-5])
def test_untrained_head_is_mw_min_v5_bitwise(explore_kl):
    """explore_kl = 0 builds no head; a zero head moves no noise scale. Either way: v5's sample and write."""
    _, layout, base_state, base = build(BASE)
    perturb(base.flat.parameters())
    _, _, state, meta = build(explore_kl=explore_kl)
    perturb(meta.flat.parameters())
    assert hasattr(meta, "explore") == (explore_kl > 0)
    for (name, p), q in zip(base.named_parameters(), meta.flat.parameters()):
        assert torch.equal(p, q), name
    noise, data, gradient, extra = inputs(BASE, layout, base_state, base)
    for key, value in base.sample(base_state, noise).items():
        assert torch.equal(value, meta.sample(state, noise)[key]), key
    with torch.no_grad():
        expected, _ = write(BASE, base, base_state, noise, data, gradient, extra)
        got, _ = write(MW, meta, state, noise, data, gradient, extra)
    for want, new in zip(expected, got):
        for key, value in want.items():
            assert torch.equal(value, new[key]), key
        assert torch.equal(new["noise_raw"], torch.zeros_like(new["noise_raw"]))


def test_noise_scales_each_rows_perturbation():
    _, layout, state, meta = build()
    noise = meta.draw_noise(AGENTS, torch.Generator(device="cuda").manual_seed(0))
    raw = torch.linspace(-1.0, 1.0, state["noise_raw"].shape[1], device="cuda").expand(AGENTS, -1)
    shift = MW.log_noise(raw)
    plain, scaled = meta.sample(state, noise), meta.sample({**state, "noise_raw": raw}, noise)
    rows = shift[:, layout.slices["scalars"]].exp().repeat_interleave(ENVS, 0)
    L = layout.logits
    for key, part in (("log_gain", slice(0, L)), ("bias", slice(L, 2 * L))):
        mu = state["scalars"][:, part, 0].repeat_interleave(ENVS, 0)
        torch.testing.assert_close(scaled[key] - mu, (plain[key] - mu) * rows[:, part])
    # sphere rows: the geodesic angle from the mean row scales by exp(log_noise) exactly
    h = layout.hidden
    mu = state["narrow"][:, None, :h]
    angle = lambda w: torch.arccos((w.unflatten(0, (AGENTS, ENVS)) * mu).sum(-1).clamp(-1, 1))
    ratio = angle(scaled["first_gate"]) / angle(plain["first_gate"])
    torch.testing.assert_close(ratio, shift[:, None, :h].exp().expand_as(ratio), rtol=2e-3, atol=0)


def test_explore_step_lands_on_its_own_budget_after_an_unchanged_write():
    args, layout, state, meta = build()
    perturb(meta.flat.parameters())
    noise, data, gradient, extra = inputs(MW, layout, state, meta)
    with torch.no_grad():
        without, _ = write(MW, meta, state, noise, data, gradient, extra)
        perturb(meta.explore.parameters(), scale=1e-1, seed=3)
        outputs, aux = write(MW, meta, state, noise, data, gradient, extra)
    kl = aux["explore_written_kl"]
    assert ((kl >= 0.5 * args.explore_kl) & (kl <= 2.0 * args.explore_kl)).all(), kl
    assert aux["explore_safeguard"].sum() == 0 and (aux["explore_trust_scale"] < MAX_SCALE).all()
    for k, (before, after) in enumerate(zip(without, outputs)):
        for name in (*GROUPS, "memory"):
            assert torch.equal(before[name], after[name]), name
        assert after["noise_raw"].abs().max() > 0
        # the measured KL is that of the noise-scale change alone, from the written policy at the old scales
        agent_noise, agent_data = MW.agent_rows(noise, k), MW.agent_data(data, k, ENVS)
        with torch.no_grad():
            reference = meta.policy(meta.actor(meta.sample(before, agent_noise), agent_data["obs"]),
                                    agent_data["native"])[:2]
            torch.testing.assert_close(meta.policy_kl(after, agent_noise, agent_data, reference), kl[k:k + 1])


def test_soft_bound_keeps_scales_in_range_with_a_live_gradient():
    bound = math.log(MW.NOISE_RANGE)
    raw = torch.tensor([-1e3, -10.0, 0.0, 10.0, 1e3], device="cuda", requires_grad=True)
    value = MW.log_noise(raw)
    assert (value.abs() <= bound).all() and value[2] == 0
    (grad,) = torch.autograd.grad(value.sum(), raw)
    assert (grad[1:4] > 0).all() and grad[2] == 1  # identity near zero, alive well past the bound
    assert MW.rule_component("explore.weight") == "explore" and MW.rule_component("flat.cell.weight_ih") == "cell"


def test_credit_reaches_the_head_pathwise():
    """rollout_logp (the exploration credit's node) and the K=1 meta-gradient both differentiate into the head
    through the reparameterized noise scale."""
    args, layout, state, meta = build()
    perturb(meta.flat.parameters())
    perturb(meta.explore.parameters(), seed=3)
    noise, data, gradient, extra = inputs(MW, layout, state, meta)
    graphs, _ = write(MW, meta, state, noise, data, gradient, extra)
    logp = meta.rollout_logp(graphs[0], MW.agent_rows(noise, 0), MW.agent_data(data, 0, ENVS))
    assert logp.shape == (ENVS,)
    with torch.no_grad():  # at the executed state it is the rollout's executed log-likelihood
        executed = meta.rollout_logp(MW.agent_rows(state, 0), MW.agent_rows(noise, 0), MW.agent_data(data, 0, ENVS))
    torch.testing.assert_close(executed, data["exec_logp"][:ENVS].sum(-1))
    grads = torch.autograd.grad(logp.sum(), list(meta.explore.parameters()), retain_graph=True)
    assert all(g.isfinite().all() and g.abs().max() > 0 for g in grads)
    parameters = dict(meta.named_parameters())
    mean, count, *_ = MW.meta_gradient(meta, parameters, graphs, noise, data)
    sizes = [p.numel() for p in parameters.values()]
    head = [g for name, g in zip(parameters, mean.split(sizes)) if name.startswith("explore.")]
    assert count == AGENTS and all(g.isfinite().all() and g.abs().max() > 0 for g in head)


def test_validation():
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(write_rule="gradient"))
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(explore_kl=-1.0))
    MW.validate_args(MW.Args(write_rule="gradient", explore_kl=0.0))


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [v.value for v in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_run_learns_noise_scales_with_an_exact_meta_gradient(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name="explore", num_agents=2, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=False, adam_features=True)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert len(scalars["explore/kl"]) == iterations
    assert max(scalars["meta/logp_error_max"]) < 1e-4
    # writes 2..: a trained head lands on its own trust region rather than the scale cap
    assert all(0.5 * args.explore_kl <= kl <= 2.0 * args.explore_kl for kl in scalars["explore/kl"][1:])
    assert all(scale < MAX_SCALE for scale in scalars["explore/trust_scale"][1:])
    # the first write's head is untrained (zero): the scales only move once the meta-gradient has stepped it
    assert scalars["explore/wide_log_noise_std"][0] == 0 and scalars["explore/wide_log_noise_std"][-1] > 0
