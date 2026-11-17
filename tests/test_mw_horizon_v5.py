"""MW horizon v5: mw_horizon_v4 plus the one-hop exploration credit (score-function term with per-env influence)."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dynamo resolves compiled functions' globals through their module
    spec.loader.exec_module(module)
    return module


MW = load("mw_horizon_v5", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v5.py")
V4 = load("mw_horizon_v4_for_v5", "cleanrl/meta_writer/ppo_continuous_action_mw_horizon_v4.py")

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def test_env_influence_is_the_leave_one_out_linearization_of_the_loss_through_g():
    gen = torch.Generator(device="cuda").manual_seed(0)
    envs, width = 8, 40
    per_env = torch.randn(envs, width, device="cuda", dtype=torch.float64, generator=gen)
    target = torch.randn(width, device="cuda", dtype=torch.float64, generator=gen)

    def loss_of(g):  # any smooth function of the writer's unit-rms input
        return (torch.tanh(g) * target).sum() + 0.1 * g.square().sum() * g[0]

    def unit(mean):
        return mean / mean.square().mean().sqrt()

    g = unit(per_env.mean(0)).requires_grad_()
    direction, = torch.autograd.grad(loss_of(g), g)
    credit = MW.env_influence(direction, g.detach(), per_env)
    # Reference: R_e = -d loss / d eps with env e's row moved by eps * (g^e - mean of the others in its half).
    rows = per_env.clone().requires_grad_()
    grad_rows, = torch.autograd.grad(loss_of(unit(rows.mean(0))), rows)
    for e in range(envs):
        others = [j for j in range(e % 2, envs, 2) if j != e]
        shift = per_env[e] - per_env[others].mean(0)
        torch.testing.assert_close(credit[e], -(grad_rows[e] * shift).sum())
    for parity in (0, 1):  # each half sums to zero: no common-mode term between the halves
        assert abs(credit[parity::2].sum().item()) < 1e-10


def test_adam_features_from_matches_hand_rules_values_bitwise():
    args = MW.Args(adam_features=True)
    gen = torch.Generator(device="cuda").manual_seed(1)
    hand = MW.HandRule(MW.dataclasses.replace(args, write_rule="adam"), (2, 30), "cuda")

    class Identity:
        def flatten(self, groups):
            return groups["scalars"]

        def unflatten(self, flat):
            return {"scalars": flat}

    for _ in range(3):
        g = torch.randn(2, 30, device="cuda", generator=gen)
        g[0, 3] = 0.0
        m_prior, v_prior = MW.transport(Identity(), {}, hand.m), hand.v
        direction = hand.direction(Identity(), {}, g)
        leaf = g.clone().requires_grad_()
        ours = MW.adam_features_from(leaf, m_prior, v_prior, hand.t, args)
        assert torch.equal(ours["adam_m"], MW.unit_rms(hand.m_hat))
        assert torch.equal(ours["adam_v"], MW.unit_rms(hand.v_hat))
        assert torch.equal(ours["adam_direction"], MW.unit_rms(direction))
        grad, = torch.autograd.grad(sum(value.square().sum() for value in ours.values()), leaf)
        assert grad.isfinite().all()


def test_validation_rejects_explore_without_its_preconditions():
    for bad in (dict(explore_coef=-1.0), dict(unroll=2), dict(gradient_spread=True),
                dict(num_envs=5, num_agents=2, env_groups=1), dict(num_envs=2), dict(write_rule="adam")):
        with pytest.raises(ValueError):
            MW.validate_args(MW.Args(**bad))
    MW.validate_args(MW.Args(explore_coef=0.0, unroll=2))


E, T, ITERATIONS = 4, 128, 6
COMMON = dict(num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
              total_timesteps=E * (1000 + ITERATIONS * T), adam_features=True, meta_learning_rate=1e-3)
SKIP = ("timing/", "charts/SPS", "charts/population_SPS", "perf/")


def test_zero_coefficient_is_v4_bitwise(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ours = read_scalars(Path(MW.main(MW.Args(exp_name="ours", explore_coef=0.0, compile=False, **COMMON))))
    theirs = read_scalars(Path(V4.main(V4.Args(exp_name="theirs", compile=False, **COMMON))))
    assert set(ours) == set(theirs)
    for tag, values in theirs.items():
        if not tag.startswith(SKIP):
            assert ours[tag] == values, tag


@pytest.mark.parametrize("compile", (False, True))
def test_exploration_credit_is_exact_and_scales_with_its_coefficient(tmp_path, monkeypatch, compile):
    monkeypatch.chdir(tmp_path)
    runs = {coef: read_scalars(Path(MW.main(MW.Args(exp_name=f"c{coef}", explore_coef=coef, compile=compile,
                                                    **COMMON)))) for coef in (1.0, 2.0)}
    one, two = runs[1.0], runs[2.0]
    # The credit needs two earlier writes: meta-steps at iterations 2..6, the credit from iteration 3 on.
    assert len(one["explore/share"]) == ITERATIONS - 2
    assert one["meta/meta_steps"][-1][1] == ITERATIONS - 1
    for tag in ("explore/share", "explore/ratio_log10", "explore/main_cosine", "explore/split_cosine", "explore/credit_rms_log10"):
        assert all(math.isfinite(v) for _, v in one[tag]), tag
    assert all(0.0 < v <= 1.0 for _, v in one["explore/share"])
    # Write i-2 recomputed under its snapshot reproduces the executed state; the main term stays exact.
    assert max(v for _, v in one["explore/recompute_error_max"]) < 1e-5
    assert max(v for _, v in one["meta/logp_error_max"]) < 1e-3
    # Iterations 1-2 do not depend on the coefficient, so the first credit step sees the same two terms:
    # doubling the coefficient doubles explore / main and leaves their cosine unchanged.
    ratio = two["explore/ratio_log10"][0][1] - one["explore/ratio_log10"][0][1]
    assert abs(ratio - math.log10(2.0)) < 1e-4
    assert abs(one["explore/main_cosine"][0][1] - two["explore/main_cosine"][0][1]) < 1e-4
    # It changes training from then on.
    assert one["meta/outer_loss"][-1] != two["meta/outer_loss"][-1]


def test_two_agents_credit_through_their_own_adam_features(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    common = dict(COMMON, num_agents=2, total_timesteps=E * (1000 + 4 * T))
    ours = read_scalars(Path(MW.main(MW.Args(exp_name="pair", explore_coef=1.0, compile=False, **common))))
    assert [v for _, v in ours["meta/contributing_agents"]][-1] == 2.0
    assert len(ours["explore/share"]) == 2
    assert max(v for _, v in ours["explore/recompute_error_max"]) < 1e-5
