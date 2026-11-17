import importlib.util
import math
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
ROOT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target"
OBS, DIMS = 5, 2


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"ppo_continuous_action_{name}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(scope="module")
def module():
    return load("meta_target_control_v7")


def make_population(module, students=3, envs=2, steps=4):
    args = module.validate_args(module.Args(num_students=students, num_envs=envs, num_steps=steps, prediction_dim=3,
                                            compile=False))
    return module.Population(args, OBS, DIMS, torch.zeros(DIMS, device="cuda"), torch.device("cuda"))


def test_coefficient_adapts_per_student_toward_the_kl_target(module):
    target = 0.002
    coef = torch.tensor([0.15, 0.15, 0.15, 0.15, 0.4], device="cuda")
    kl = torch.tensor([0.01, 1e-4, target, 1e-4, 0.0], device="cuda")
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0], device="cuda")
    adapted = module.adapt_coef(coef, kl, mask, target)
    expected = torch.tensor([0.15 / 1.5, 0.15 * 1.5, 0.15, 0.15, 0.4], device="cuda")
    torch.testing.assert_close(adapted, expected)  # too far, too short, in band, masked (no step: KL 0) x 2
    assert torch.equal(module.adapt_coef(coef, kl, mask, target, "fixed"), coef)


def test_lifetime_reset_reinitializes_only_the_expiring_students_coefficient(module):
    population = make_population(module)
    torch.testing.assert_close(population.coef, torch.full((3,), 0.15, device="cuda"))
    population.coef = torch.tensor([0.5, 0.02, 3.0], device="cuda")
    population.reset([1])
    torch.testing.assert_close(population.coef, torch.tensor([0.5, 0.15, 3.0], device="cuda"), rtol=0, atol=0)


def test_credit_is_c_times_advantage_on_every_dim_and_the_step_is_v13s_solve_at_yhat_zero(module):
    generator = torch.Generator(device="cuda").manual_seed(0)
    population = make_population(module)
    K, E, T = population.K, population.E, population.T
    coef = torch.tensor([0.1, 0.2, 0.3], device="cuda")
    mask = torch.tensor([1.0, 0.0, 1.0], device="cuda")
    adv = torch.randn(T, K, E, device="cuda", generator=generator)
    credit = module.rule_credit(coef, adv, mask, DIMS)
    assert credit.shape == (T, K, E, DIMS)
    for d in range(DIMS):
        torch.testing.assert_close(credit[..., d], (coef * mask)[None, :, None] * adv, rtol=0, atol=0)

    obs = torch.randn(K, T * E, OBS, device="cuda", generator=generator)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(population.policy(population.actor, obs)[0])
        native = torch.distributions.Beta(alpha, beta).sample() * 0.98 + 0.01
    batch = {"obs": obs, "native": native, "advantages": adv}
    new_params, step_credit, _ = module.inner_step(population, population.actor, coef, batch, mask)
    torch.testing.assert_close(step_credit, credit, rtol=0, atol=0)
    v13 = load("meta_target_v13")
    args = population.args
    with torch.no_grad():
        reference, _ = v13.realize(population.actor_template, population.actor, obs, native,
                                   module.to_student(credit), obs.new_zeros(K, T * E, args.prediction_dim), mask,
                                   args.student_cg_iterations, args.student_damping, population.prediction_scale,
                                   args.student_max_kl)
    for name, value in new_params.items():
        torch.testing.assert_close(value, reference[name], rtol=0, atol=0)
        assert torch.equal(value[1], population.actor[name][1])  # a masked student does not move
    assert any(not torch.equal(new_params[n][0], population.actor[n][0]) for n in new_params)


def test_compiled_graphed_run_across_resets_adapts_and_reinitializes_coefficients(module, tmp_path, monkeypatch):
    """End to end on the real env with the default compiled, CUDA-graphed path and several resets."""
    monkeypatch.chdir(tmp_path)
    population = module.main(["--num-students", "2", "--num-envs", "2", "--num-steps", "16", "--no-staggered-starts",
                              "--student-cg-iterations", "2", "--critic-epochs", "2", "--lifetime-window", "2",
                              "--lifetime-updates", "4", "--total-timesteps", str(2 * 2 * 16 * 12)])
    assert population.args.num_iterations == 12
    # every coefficient is the reset value times a whole power of 1.5
    powers = torch.log(population.coef / 0.15) / math.log(1.5)
    torch.testing.assert_close(powers, powers.round(), rtol=0, atol=1e-4)
    assert all(torch.isfinite(p).all() for p in population.actor.values())
