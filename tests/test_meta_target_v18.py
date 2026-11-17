import functools
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v18.py"
OBS, DIMS = 5, 2


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v18", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


V17 = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v17.py"


@pytest.fixture(scope="module")
def v17():
    spec = importlib.util.spec_from_file_location("meta_target_v17_reference", V17)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def make_population(module, students, envs, steps, prediction_dim=3, dtype=torch.float64, **overrides):
    args = module.validate_args(module.Args(num_students=students, num_envs=envs, num_steps=steps,
                                            prediction_dim=prediction_dim, compile=False, meta_hidden=8,
                                            lifetime_hidden=8, **overrides))
    population = module.Population(args, OBS, DIMS, torch.zeros(DIMS, device="cuda", dtype=dtype),
                                   torch.device("cuda"))
    population.actor_template.to(dtype)
    population.critic_template.to(dtype)
    population.actor = module.normalize_parameters({n: p.to(dtype) for n, p in population.actor.items()},
                                                   batched=True)  # exactly on the manifold in dtype
    population.memory = population.memory.to(dtype)
    return population


def make_meta(module, population, head_init_std=0.3, dtype=torch.float64):
    args = population.args
    return module.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, head_init_std, args.prediction_dim,
                             args.evidence_odd).cuda().to(dtype)


def make_batch(module, population, params, generator, dtype=torch.float64):
    """A rollout sampled from the students at params, in the layouts the trainer builds."""
    K, E, T = population.K, population.E, population.T
    B = T * E
    kw = {"device": "cuda", "dtype": dtype, "generator": generator}
    obs = torch.randn(K, B, OBS, **kw)
    tail = torch.randn(K, E, OBS, **kw)
    with torch.no_grad():
        logits, _ = population.policy(params, obs)
        alpha, beta = module.beta_parameters(logits)
        native = (torch.distributions.Beta(alpha, beta).sample() * 0.98 + 0.01)
        old_native = module.beta_log_prob(alpha, beta, native)
    adv = 3.0 * torch.randn(T, K, E, **kw)
    term = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    trunc = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    values = 2.0 + torch.randn(T, K, E, **kw)
    teacher = {"logits": module.to_time(logits, T, E), "native": module.to_time(native, T, E), "advantages": adv,
               "deltas": 0.3 + torch.randn(T, K, E, **kw), "values": values,
               "next_values": values + 0.1 * torch.randn(T, K, E, **kw), "rewards": 1.0 + torch.randn(T, K, E, **kw),
               "terminations": term, "truncations": trunc, "dim_logp": module.to_time(old_native, T, E)}
    return {"obs": obs, "tail": tail, "native": native, "done": torch.maximum(term, trunc), "teacher": teacher}


def make_validation(module, batch, generator):
    """The meta-loss's input: the rollout plus (raw, unnormalized) meta-critic advantages."""
    adv = 2.0 * torch.randn(batch["obs"].shape[:2], device="cuda", dtype=batch["obs"].dtype, generator=generator)
    return {"obs": batch["obs"], "native": batch["native"], "grade_advantages": adv}


def test_vmapped_solve_equals_per_student_solve(module):
    torch.manual_seed(0)
    population = make_population(module, 3, 2, 6)
    generator = torch.Generator(device="cuda").manual_seed(1)
    batch = make_batch(module, population, population.actor, generator)
    credit = 0.05 * torch.randn_like(batch["native"])
    yhat = torch.randn(3, 12, 3, device="cuda", dtype=torch.float64)
    mask = torch.tensor([1.0, 1.0, 0.0], device="cuda", dtype=torch.float64)
    stacked, residual = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                       credit, yhat, mask, 6, 0.1, 1.0, 1e-5)
    # every unmasked step's total predicted KL is the budget (random y targets may overspend it: then shrunk)
    total = predicted_total(residual)[:2]
    torch.testing.assert_close(total, torch.full_like(total, 1e-5))
    assert (residual["shrink"][:2] <= 1).all() and (residual["shrink"][:2] < 1).any()
    for k in range(3):
        single = {n: p[k:k + 1] for n, p in population.actor.items()}
        alone, alone_residual = module.realize(population.actor_template, single, batch["obs"][k:k + 1],
                                               batch["native"][k:k + 1], credit[k:k + 1], yhat[k:k + 1],
                                               mask[k:k + 1], 6, 0.1, 1.0, 1e-5)
        for name in alone:
            torch.testing.assert_close(stacked[name][k:k + 1], alone[name], rtol=1e-10, atol=1e-12)
        for key in residual:
            torch.testing.assert_close(residual[key][k:k + 1], alone_residual[key], rtol=1e-8, atol=1e-12)
    for name, value in population.actor.items():  # the masked student is untouched
        torch.testing.assert_close(stacked[name][2], value[2], rtol=0, atol=1e-15)


def predicted_total(info):
    s = info["step_scale"]
    return info["shrink"].square() * (info["kl_hat"] * s.square() + info["kl_cross"] * s + info["kl_y"])


def run_window(module, population, meta, batches, validation, masks, progress):
    """N inner steps from the window start, no grad; then the outer loss and regularizers (the FD objective)."""
    params, memory, regs = dict(population.actor), population.memory, 0.0
    valid = torch.ones(population.K, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        for batch, mask in zip(batches, masks):
            params, memory, reg, _ = module.inner_step(population, meta, params, memory, batch, mask, progress)
            regs = regs + (valid * reg).sum()
        loss, _ = module.meta_objective(population, params, population.actor, validation, valid)
    return loss + population.args.meta_output_reg / (valid.sum() * len(batches)) * regs, params, memory


@pytest.mark.parametrize("recompute,clip", [(True, False), (False, False), (True, True)])
def test_meta_gradient_through_n_steps_matches_finite_differences(module, recompute, clip):
    """Directional derivative of the window objective in the teacher's parameters, through 3 differentiable GN solves
    (each solve's Jacobian moves with the params), each KL-budget step scale s = sqrt(budget / kl_hat), the y
    read-back and the lifetime memory, vs central differences. One student's second update is masked (a warmup), as
    after a lifetime reset. Also with the meta clip on (the mask is piecewise constant)."""
    torch.manual_seed(2)
    population = make_population(module, 2, 2, 5, meta_recompute=recompute, meta_inner_steps=3,
                                 student_cg_iterations=4, meta_output_reg=0.1, meta_ent_coef=0.01, meta_clip=clip,
                                 meta_clip_low=0.02, meta_clip_high=0.02, student_kl=0.01)
    meta = make_meta(module, population)
    generator = torch.Generator(device="cuda").manual_seed(3)
    # Each train rollout sampled from the window-start policy (fixed data: the objective is a function of the rule)
    batches = [make_batch(module, population, population.actor, generator) for _ in range(3)]
    validation = make_validation(module, make_batch(module, population, population.actor, generator), generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    masks = [one, torch.tensor([1.0, 0.0], device="cuda", dtype=torch.float64), one]
    progress = torch.tensor([0.1, 0.6], device="cuda", dtype=torch.float64)

    window = {"start": dict(population.actor), "segments": [], "regularizers": [], "real_updates": None}
    params, memory = dict(population.actor), population.memory
    for batch, mask in zip(batches, masks):
        with torch.set_grad_enabled(not recompute):
            new_params, new_memory, reg, _ = module.inner_step(population, meta, params, memory, batch, mask,
                                                               progress)
        window["segments"].append((params, memory, batch, mask, progress))
        window["regularizers"].append(reg)
        params, memory = new_params, new_memory
    with torch.no_grad():
        solve_info = module.inner_step(population, meta, window["segments"][0][0], population.memory, batches[0],
                                       one, progress)[3]
    assert (solve_info["feasible"] > 0).all() and ((solve_info["step_scale"] - 1).abs() > 0.05).all()
    meta.zero_grad(set_to_none=True)
    _, info = module.window_meta_gradient(population, meta, window, params, validation, one)
    if clip:  # some samples on each side are masked, not all
        assert 0 < info["clip_high"].sum() and 0 < info["clip_low"].sum()
        assert (info["clip_high"] + info["clip_low"] < 0.9).all()
    direction = [torch.randn_like(p) for p in meta.parameters()]
    analytic = sum((p.grad * d).sum() for p, d in zip(meta.parameters(), direction))

    eps = 1e-5
    with torch.no_grad():
        for p, d in zip(meta.parameters(), direction):
            p.add_(eps * d)
        plus = run_window(module, population, meta, batches, validation, masks, progress)[0]
        for p, d in zip(meta.parameters(), direction):
            p.sub_(2 * eps * d)
        minus = run_window(module, population, meta, batches, validation, masks, progress)[0]
        for p, d in zip(meta.parameters(), direction):
            p.add_(eps * d)
    numeric = (plus - minus) / (2 * eps)
    assert analytic.abs() > 1e-6
    torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-9)


def test_a_zero_credit_update_is_the_identity_and_so_is_its_derivative(module):
    """With no credit and yhat = y the step is zero, and d(params_out)/d(params_in) is the identity on the manifold's
    tangent space: the meta-gradient carried by params passes through an update unchanged (a residual written as
    old + credit - f(params) would make it I - J^+ J and cancel it)."""
    torch.manual_seed(10)
    population = make_population(module, 2, 2, 6)
    generator = torch.Generator(device="cuda").manual_seed(11)
    batch = make_batch(module, population, population.actor, generator)
    leaves = {n: p.detach().requires_grad_() for n, p in population.actor.items()}
    _, y = population.policy(module.normalize_parameters(leaves, batched=True), batch["obs"])
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    new, _ = module.realize(population.actor_template, leaves, batch["obs"], batch["native"],
                            torch.zeros_like(batch["native"]), y, one, 6, 0.0, 1.0, 0.002)
    cotangent = {n: torch.randn_like(p) for n, p in leaves.items()}
    grads = torch.autograd.grad(list(new.values()), list(leaves.values()), list(cotangent.values()))
    # reference: the derivative of renormalization alone (the identity update's tangent map)
    reference = torch.autograd.grad(list(module.normalize_parameters(leaves, batched=True).values()),
                                    list(leaves.values()), list(cotangent.values()))
    for name, g, r in zip(leaves, grads, reference):
        torch.testing.assert_close(g, r, rtol=1e-8, atol=1e-10, msg=name)


def test_lifetime_reset_reinitializes_only_the_expiring_student(module):
    torch.manual_seed(4)
    with pytest.raises(ValueError, match=">= 3"):  # a reset student needs two masked iterations plus one update
        module.validate_args(module.Args(meta_inner_steps=1, lifetime_updates=(2,)))
    module.validate_args(module.Args(meta_inner_steps=4, lifetime_updates=(2,)))  # rounds up to 4
    population = make_population(module, 3, 2, 4, dtype=torch.float32)
    with torch.no_grad():
        population.actor = {n: p + 0.1 for n, p in population.actor.items()}
        population.critic = {n: p + 0.1 for n, p in population.critic.items()}
        population.critic_m = {n: p + 1.0 for n, p in population.critic_m.items()}
        population.critic_v = {n: p + 2.0 for n, p in population.critic_v.items()}
        population.critic_steps += 7
        population.memory += 0.5
    before = {key: {n: p.clone() for n, p in getattr(population, key).items()}
              for key in ("actor", "critic", "critic_m", "critic_v")}
    steps, memory = population.critic_steps.clone(), population.memory.clone()
    global_rng = torch.get_rng_state()
    population.reset([1])
    # rows of student 1: actor 1; critic 1 and meta-critic K + 1 = 4 (critics are stacked 2K deep)
    reset_rows = {"actor": [1], "critic": [1, 4], "critic_m": [1, 4], "critic_v": [1, 4]}
    for key, old in before.items():
        for name, value in getattr(population, key).items():
            kept = [r for r in range(value.shape[0]) if r not in reset_rows[key]]
            torch.testing.assert_close(value[kept], old[name][kept], rtol=0, atol=0)
            for row in reset_rows[key]:
                assert not torch.equal(value[row], old[name][row])
    for name in population.critic_m:
        assert population.critic_m[name][[1, 4]].abs().max() == 0 and population.critic_v[name][[1, 4]].abs().max() == 0
    for name, axis in module.NORMALIZED_AXES.items():  # fresh students and both fresh critics are on the manifold
        if name in population.actor:
            norms = torch.linalg.vector_norm(population.actor[name][1], dim=axis)
            torch.testing.assert_close(norms, torch.ones_like(norms))
        norms = torch.linalg.vector_norm(population.critic[name][[1, 4]], dim=axis + 1)
        torch.testing.assert_close(norms, torch.ones_like(norms))
    # the meta-critic is its own initialization, not a copy of the fresh student critic (random matrices differ;
    # biases and gains are constant-initialized), and the private stream advances: a second reset draws anew
    random_init = [n for n in population.critic if n.endswith("weight")]
    assert all(not torch.equal(population.critic[n][1], population.critic[n][4]) for n in random_init)
    expected_steps = steps.clone()
    expected_steps[[1, 4]] = 0.0
    assert population.critic_steps.tolist() == expected_steps.tolist()
    assert population.memory[1].abs().max() == 0 and torch.equal(population.memory[[0, 2]], memory[[0, 2]])
    # the meta-critics' stream is private: the global stream advanced only by the fresh actor and critic, so a
    # population without meta-critics would have drawn the same students
    torch.set_rng_state(global_rng)
    reference_actor, reference_critic = population.fresh_actor(), population.fresh_critic()
    for name, p in reference_actor.named_parameters():
        torch.testing.assert_close(population.actor[name][1], p.detach().to(population.actor[name].dtype),
                                   rtol=0, atol=0)
    for name, p in reference_critic.named_parameters():
        torch.testing.assert_close(population.critic[name][1], p.detach(), rtol=0, atol=0)
    first_meta = {n: population.critic[n][4].clone() for n in random_init}
    population.reset([1])
    assert all(not torch.equal(population.critic[n][4], first_meta[n]) for n in random_init)

    args = module.validate_args(module.Args(num_students=3, meta_inner_steps=4, lifetime_updates=(488, 244, 122, 61)))
    lifetimes = module.Lifetimes(args, 10_000, np.random.default_rng(0))
    assert (lifetimes.expire % 4 == 0).all() and (lifetimes.expire <= lifetimes.span).all()
    lifetimes.age[:] = [8, 12, 16]
    lifetimes.reset(1)
    span = lifetimes.span[1]
    assert (span + 2) % 4 == 0 and lifetimes.expire[1] == span  # expires on a window boundary
    assert lifetimes.age.tolist() == [8, -2, 16] and lifetimes.mask().tolist() == [1.0, 0.0, 1.0]
    lifetimes.advance()
    assert lifetimes.mask().tolist() == [1.0, 0.0, 1.0]
    lifetimes.advance()  # the first real update: age 0, progress 0, as for a fresh evaluation student
    assert lifetimes.mask().tolist() == [1.0, 1.0, 1.0] and lifetimes.age.tolist() == [10, 0, 18]
    assert lifetimes.progress()[1] == 0.0
    # Budgets drawn uniformly over the categories: equal lifetime counts, experience ~ budget.
    draws = np.array([lifetimes.sample() for _ in range(40_000)])
    counts = np.array([(draws == b).sum() for b in np.unique(draws)])
    assert len(counts) == 4 and counts.std() / counts.mean() < 0.05
    # The first, in-progress lifetimes start at the steady-state mix of uniform renewals: p ~ budget.
    first = np.concatenate([module.Lifetimes(args, 10_000, np.random.default_rng(seed)).span for seed in range(4000)])
    share = np.array([(first == b).mean() for b in np.unique(first)])
    budgets = np.unique(first).astype(float)
    np.testing.assert_allclose(share, budgets / budgets.sum(), atol=0.01)
    run_args = module.validate_args(module.Args(num_students=1, freeze_teacher=True))  # eval: one lifetime = the run
    run = module.Lifetimes(run_args, 487, np.random.default_rng(0))
    assert run.span.tolist() == [487] and run.expiring() == []


def test_y_regression_moves_y_toward_yhat(module):
    """Zero credit, a prediction target a GN step's linear model covers (residuals ~0.05, the scale of the rule's
    early targets): the stacked solve fits y toward yhat while the log-ratio rows hold the policy. The budget is set
    is irrelevant here: delta = s delta_c + delta_y and delta_c = 0, so the y fit is the plain GN fit."""
    torch.manual_seed(5)
    population = make_population(module, 2, 4, 16)
    generator = torch.Generator(device="cuda").manual_seed(6)
    batch = make_batch(module, population, population.actor, generator)
    _, y = population.policy(population.actor, batch["obs"])
    yhat = y + 0.05 * torch.randn(y.shape, device="cuda", dtype=torch.float64, generator=generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    zero = torch.zeros_like(batch["native"])
    new, _ = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], zero, yhat,
                            one, 10, 0.0, 1.0, 0.002)
    logits_new, y_new = population.policy(new, batch["obs"])
    before = (y - yhat).square().sum((1, 2))
    after = (y_new - yhat).square().sum((1, 2))
    assert (after < 0.5 * before).all()
    alpha, beta = module.beta_parameters(logits_new)
    old_native = module.beta_log_prob(*module.beta_parameters(population.policy(population.actor, batch["obs"])[0]),
                                      batch["native"])
    moved = module.beta_log_prob(alpha, beta, batch["native"]) - old_native
    assert moved.square().mean().sqrt() < 0.1 * (y_new - y).square().mean().sqrt()


def teacher_data(module, population, generator):
    data = dict(make_batch(module, population, population.actor, generator)["teacher"])
    data["y"] = torch.randn(8, 2, 2, 3, device="cuda", dtype=torch.float64, generator=generator)
    data["y_next"] = torch.randn(8, 2, 2, 3, device="cuda", dtype=torch.float64, generator=generator)
    return data


def test_credit_is_odd_in_the_raw_evidence_and_yhat_is_bounded(module):
    """Negating the raw advantages and TD errors (before the teacher standardizes them) negates the credit exactly:
    z(-A) = -z(A) and -delta / std(-delta) = -(delta / std(delta)), so the evidence-odd construction survives."""
    torch.manual_seed(7)
    population = make_population(module, 2, 2, 8)
    meta = make_meta(module, population, head_init_std=0.5)
    generator = torch.Generator(device="cuda").manual_seed(8)
    data = teacher_data(module, population, generator)
    memory = torch.zeros(2, 8, device="cuda", dtype=torch.float64)
    progress = torch.tensor([0.2, 0.9], device="cuda", dtype=torch.float64)
    credit, yhat, new_memory, _ = meta(data, memory, progress)
    assert credit.shape == (8, 2, 2, DIMS) and yhat.shape == (8, 2, 2, 3) and new_memory.shape == (2, 8)
    flipped = {**data, **{key: -data[key] for key in ("advantages", "deltas")}}
    torch.testing.assert_close(meta(flipped, memory, progress)[0], -credit, rtol=1e-12, atol=1e-15)
    assert yhat.abs().max() < 1 and credit.abs().max() > 0
    # the features themselves: evidence channels odd, the rest unchanged
    features, negated = module.teacher_features(data), module.teacher_features(flipped)
    torch.testing.assert_close(negated[..., :2], -features[..., :2], rtol=0, atol=0)
    torch.testing.assert_close(negated[..., 2:], features[..., 2:], rtol=0, atol=0)
    assert features.shape[-1] == module.STEP_FEATURES


@pytest.mark.parametrize("scale", [8.0, 0.125, 3.0])
def test_teacher_outputs_are_invariant_to_reward_scale(module, scale):
    """Rewards (hence advantages, TD errors, values) and the student's predictions y multiplied by c: identical credit,
    yhat and memory (bitwise for
    powers of two, where every moment scales exactly). Also each student's own scale: per-student standardization."""
    torch.manual_seed(19)
    population = make_population(module, 2, 2, 8)
    meta = make_meta(module, population, head_init_std=0.5)
    generator = torch.Generator(device="cuda").manual_seed(20)
    data = teacher_data(module, population, generator)
    memory = 0.1 * torch.randn(2, 8, device="cuda", dtype=torch.float64, generator=generator)
    progress = torch.tensor([0.2, 0.9], device="cuda", dtype=torch.float64)
    per_student = torch.tensor([scale, 1.0], device="cuda", dtype=torch.float64)[None, :, None]
    keys = ("advantages", "deltas", "values", "next_values", "rewards")
    exact = scale in (8.0, 0.125)
    for factor in (scale, per_student):
        y_factor = factor if isinstance(factor, float) else factor[..., None]
        scaled = {**data, **{key: factor * data[key] for key in keys},
                  **{key: y_factor * data[key] for key in ("y", "y_next")}}
        for a, b in zip(meta(data, memory, progress)[:3], meta(scaled, memory, progress)[:3]):
            if exact:
                assert torch.equal(a, b)
            else:
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)


def test_vmapped_critic_epoch_matches_torch_adam(module):
    """Over the 2K stacked critics (students' critics, then their meta-critics): per-critic clip, Adam (own lr) and
    renormalization equal torch's Adam + clip_grad_norm_ on each alone; a masked student's two critics are
    untouched."""
    torch.manual_seed(9)
    population = make_population(module, 3, 2, 8, dtype=torch.float32)
    obs = torch.randn(3, 16, OBS, device="cuda").repeat(2, 1, 1)
    returns, old = 3.0 * torch.randn(6, 16, device="cuda"), torch.randn(6, 16, device="cuda")
    lr = torch.tensor([1e-2, 5e-3, 1e-2], device="cuda").repeat(2)
    mask = torch.tensor([1.0, 1.0, 0.0], device="cuda").repeat(2)
    initial = {n: p.clone() for n, p in population.critic.items()}
    state = (population.critic, population.critic_m, population.critic_v, population.critic_steps)
    for _ in range(3):
        *state, _ = population._critic_epoch(*state, lr, mask, obs, returns, old)
    for name in initial:
        torch.testing.assert_close(state[0][name][[2, 5]], initial[name][[2, 5]], rtol=0, atol=0)
    assert state[3].tolist() == [3.0, 3.0, 0.0] * 2
    for k in (0, 1, 3, 4):
        critic = module.Critic(OBS).cuda()
        with torch.no_grad():
            for name, p in critic.named_parameters():
                p.copy_(initial[name][k])
        optimizer = torch.optim.Adam(critic.parameters(), lr=lr[k].item(), eps=1e-5)
        for _ in range(3):
            values = critic(obs[k])
            clipped = old[k] + (values - old[k]).clamp(-0.2, 0.2)
            loss = 0.25 * torch.maximum((values - returns[k]).square(), (clipped - returns[k]).square()).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            optimizer.step()
            module.normalize_module(critic)
        for name, p in critic.named_parameters():
            torch.testing.assert_close(state[0][name][k], p.detach(), rtol=1e-4, atol=1e-6)


TINY = ["--num-envs", "2", "--num-steps", "16", "--no-staggered-starts", "--no-compile", "--meta-hidden", "8",
        "--lifetime-hidden", "8", "--student-cg-iterations", "2", "--critic-epochs", "2", "--meta-inner-steps", "2"]


def test_meta_training_updates_the_teacher_across_resets_and_frozen_eval_never_does(module, tmp_path, monkeypatch):
    """End to end on the real env: a 2-student meta-train run with 4-iteration lifetimes (several resets) changes and
    saves the teacher; a frozen K = 1 run from that checkpoint leaves it bit-identical."""
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "teacher.pt"
    meta, population = module.main(TINY + ["--num-students", "2", "--total-timesteps", str(2 * 2 * 16 * 12),
                                           "--lifetime-updates", "4", "--save-every", "1",
                                           "--teacher-save", str(checkpoint)])
    saved = torch.load(checkpoint, map_location="cuda")
    assert saved["meta_steps"] >= 4
    # one versioned checkpoint per meta-step (--save-every 1), the latest equal to teacher.pt
    versions = sorted(int(path.stem.split("_")[1]) for path in tmp_path.glob("teacher_*.pt"))
    assert versions == list(range(1, saved["meta_steps"] + 1))
    last = torch.load(tmp_path / f"teacher_{saved['meta_steps']}.pt", map_location="cuda")
    assert all(torch.equal(last["meta"][n], v) for n, v in saved["meta"].items())
    assert not list(tmp_path.glob("*.tmp"))
    fresh = module.MetaTarget(8, 8, 1.0, 0.005, 8, True).cuda()
    assert any(not torch.equal(a, b) for a, b in zip(saved["meta"].values(), fresh.state_dict().values()))
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run_dir, = (tmp_path / "runs").iterdir()
    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    events.Reload()
    tags = set(events.Tags()["scalars"])
    for tag in ("critic/explained_variance", "meta_critic/explained_variance", "meta_critic/value_loss",
                "update/kl_predicted", "update/kl_old_new", "update/step_scale", "update/kl_requested"):
        assert tag in tags, tag
    assert any(t.startswith("meta_critic/explained_variance_age_") for t in tags)
    predicted = [e.value for e in events.Scalars("update/kl_predicted")]
    assert all(abs(v - 0.002) < 1e-6 for v in predicted if v > 0)  # every real update is at the budget
    frozen, _ = module.main(TINY + ["--num-students", "1", "--total-timesteps", str(2 * 16 * 6), "--freeze-teacher",
                                    "--teacher-checkpoint", str(checkpoint), "--lifetime-updates", "0"])
    for name, value in frozen.state_dict().items():
        assert torch.equal(value, saved["meta"][name]), name


def test_compiled_graphed_meta_training_runs_and_frozen_eval_never_changes(module, tmp_path, monkeypatch):
    """The default path (--compile: compiled statistics and critic epoch, CUDA-graphed inner step and recompute
    segment) meta-trains to a finite, changed teacher across resets, and its frozen eval leaves it bit-identical."""
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "teacher.pt"
    compiled = [a for a in TINY if a != "--no-compile"] + ["--compile"]
    meta, _ = module.main(compiled + ["--num-students", "2", "--total-timesteps", str(2 * 2 * 16 * 12),
                                      "--lifetime-updates", "4", "--save-every", "1", "--teacher-save",
                                      str(checkpoint)])
    saved = torch.load(checkpoint, map_location="cuda")
    assert saved["meta_steps"] >= 4
    assert all(torch.isfinite(v).all() for v in saved["meta"].values())
    fresh = module.MetaTarget(8, 8, 1.0, 0.005, 8, True).cuda()
    assert any(not torch.equal(a, b) for a, b in zip(saved["meta"].values(), fresh.state_dict().values()))
    frozen, _ = module.main(compiled + ["--num-students", "1", "--total-timesteps", str(2 * 16 * 6),
                                        "--freeze-teacher", "--teacher-checkpoint", str(checkpoint)])
    for name, value in frozen.state_dict().items():
        assert torch.equal(value, saved["meta"][name]), name


def test_cuda_graphed_step_and_segment_equal_eager(module):
    """The trainer replays the no-grad inner step and the recompute segment (checkpointed solve, autograd.grad) as
    CUDA graphs; replays on fresh inputs, after in-place teacher updates (as Adam makes), must equal eager calls."""
    torch.manual_seed(12)
    population = make_population(module, 2, 2, 8, dtype=torch.float32)
    meta = make_meta(module, population, dtype=torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(13)
    batches = [make_batch(module, population, population.actor, generator, dtype=torch.float32) for _ in range(2)]
    mask = torch.tensor([1.0, 0.0], device="cuda")
    progress = torch.tensor([0.2, 0.7], device="cuda")
    valid = torch.ones(2, device="cuda")

    def step(*args):
        with torch.no_grad():
            return module.inner_step(population, meta, *args)

    def segment(*args):
        return module.segment_vjp(population, meta, *args)

    cotangent = {n: torch.randn_like(p) for n, p in population.actor.items()}
    weight = torch.tensor(0.1, device="cuda")
    step_args = (population.actor, population.memory, batches[0], mask, progress)
    step_graph = module.CapturedCall(step, *step_args)
    segment_graph = module.CapturedCall(segment, *step_args, cotangent, torch.zeros_like(population.memory), weight,
                                        valid)
    for batch in batches[::-1]:
        with torch.no_grad():  # the graphs read the teacher's weights in place
            for p in meta.parameters():
                p.add_(0.05 * torch.randn_like(p))
        args = (population.actor, population.memory + 0.1, batch, torch.ones(2, device="cuda"), progress)
        torch.testing.assert_close(step_graph(*args), step(*args), rtol=1e-5, atol=1e-6)
        seg_args = (*args, cotangent, torch.randn_like(population.memory), weight, valid)
        torch.testing.assert_close(segment_graph(*seg_args), segment(*seg_args), rtol=1e-4, atol=1e-6)


def test_meta_clip_mask_is_the_ppo_clip_gradient_on_pi_n_samples(module):
    """On samples from pi_N, -mean(keep * log pi_N * A) has the gradient of DAPO's clipped surrogate
    -mean(min(rho A, clip(rho, 1 - low, 1 + high) A) / stopgrad(rho)): E_{pi_0}[f] = E_{pi_N}[f / rho]."""
    torch.manual_seed(14)
    population = make_population(module, 2, 4, 32, meta_clip=True, meta_ent_coef=0.0)
    generator = torch.Generator(device="cuda").manual_seed(15)
    start = population.actor
    final = {n: (p + 0.3 * torch.randn(p.shape, device="cuda", dtype=p.dtype, generator=generator))
             for n, p in start.items()}
    final = module.normalize_parameters(final, batched=True)
    batch = make_validation(module, make_batch(module, population, final, generator), generator)  # pi_N's samples
    valid = torch.ones(2, device="cuda", dtype=torch.float64)
    leaves = {n: p.detach().requires_grad_() for n, p in final.items()}
    loss, info = module.meta_objective(population, leaves, start, batch, valid)
    ours = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)  # y's head is unused
    assert (info["clip_high"] > 0.02).all() and (info["clip_low"] > 0.02).all()

    args, adv = population.args, batch["grade_advantages"]
    logits, _ = population.policy(leaves, batch["obs"])
    logp = module.beta_log_prob(*module.beta_parameters(logits), batch["native"]).sum(-1)
    with torch.no_grad():
        logp_0 = module.beta_log_prob(*module.beta_parameters(population.policy(start, batch["obs"])[0]),
                                      batch["native"]).sum(-1)
    rho = (logp - logp_0).exp()
    surrogate = torch.minimum(rho * adv, rho.clamp(1 - args.meta_clip_low, 1 + args.meta_clip_high) * adv)
    reference = -(surrogate / rho.detach()).mean(-1).mean()
    expected = torch.autograd.grad(reference, list(leaves.values()), allow_unused=True)
    assert sum(a is not None for a in ours) > 0
    for a, b in zip(ours, expected):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


def test_every_step_is_scaled_to_the_kl_budget_whatever_the_credit_magnitude(module):
    """kl_hat * s^2 = budget exactly; the measured KL(pi_old || pi_new) of the realized step matches it (within 2x:
    kl_hat is the in-sample empirical-Fisher quadratic, and ~10% at a small budget); and with yhat = y the policy step
    is the same whether the rule asks for a tiny or a huge step (the rule sets only the direction)."""
    torch.manual_seed(16)
    population = make_population(module, 2, 16, 64)
    generator = torch.Generator(device="cuda").manual_seed(17)
    batch = make_batch(module, population, population.actor, generator)
    _, y = population.policy(population.actor, batch["obs"])
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    alpha_old, beta_old = module.beta_parameters(population.policy(population.actor, batch["obs"])[0])

    def measured(params):
        alpha, beta = module.beta_parameters(population.policy(params, batch["obs"])[0])
        return module.beta_kl(alpha_old, beta_old, alpha, beta).sum(-1).mean(-1)

    credit = 0.02 * torch.randn(batch["native"].shape, device="cuda", dtype=torch.float64, generator=generator)
    budget = 0.002
    reference = None
    for magnitude in (1e-3, 1.0, 50.0):
        moved, info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                     magnitude * credit, y, one, 10, 0.0, 1.0, budget)
        torch.testing.assert_close(predicted_total(info), torch.full_like(one, budget))
        kl = measured(moved)
        assert ((kl / budget > 0.5) & (kl / budget < 2.0)).all(), kl
        if reference is None:
            reference = (moved, kl)
            continue
        for name in moved:  # the solve is linear in the residual, so only roundoff separates the magnitudes
            torch.testing.assert_close(moved[name], reference[0][name], rtol=1e-7, atol=1e-10, msg=name)
    # quadratic regime: a 10x smaller budget gives ~10x smaller measured KL, within 10% of the prediction
    small, _ = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], credit, y,
                              one, 10, 0.0, 1.0, budget / 10)
    torch.testing.assert_close(measured(small), reference[1] / 10, rtol=0.1, atol=0)


@pytest.mark.parametrize("dtype,magnitude", [(torch.float64, 1e-100), (torch.float64, 1e-7),
                                             (torch.float32, 1e-20), (torch.float32, 1e-4)])
def test_step_scale_gradient_is_finite_at_a_vanishing_requested_step(module, dtype, magnitude):
    """Below the floor (kl_hat ~ magnitude^2 << 1e-12 budget) and just above it, the scaled step and its derivative
    in the credit are finite (v13's cap divided by the raw kl_hat and produced NaN here)."""
    torch.manual_seed(21)
    population = make_population(module, 2, 4, 16, dtype=dtype)
    generator = torch.Generator(device="cuda").manual_seed(22)
    batch = make_batch(module, population, population.actor, generator, dtype=dtype)
    _, y = population.policy(population.actor, batch["obs"])
    one = torch.ones(2, device="cuda", dtype=dtype)
    leaf = (magnitude * torch.randn(batch["native"].shape, device="cuda", dtype=dtype, generator=generator)
            ).requires_grad_()
    moved, info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], leaf,
                                 y.detach(), one, 10, 0.0, 1.0, 0.002)
    assert (info["step_scale"] <= 1e6 * (1 + 1e-6)).all()
    grad, = torch.autograd.grad(sum((p * torch.randn_like(p)).sum() for p in moved.values()), leaf)
    assert all(torch.isfinite(p).all() for p in moved.values()) and torch.isfinite(grad).all()


def test_meta_critic_never_reaches_the_student_or_the_teacher(module):
    """Two populations equal but for their meta-critics: the inner step's batch (all the teacher reads) and the
    student critics' training are bit-identical, so is the student's update; only the meta-loss's advantages differ.
    Built by the trainer's own rollout_batches, truncation bootstraps included."""
    torch.manual_seed(23)
    K, E, T = 2, 2, 8
    population = make_population(module, K, E, T, dtype=torch.float32)
    meta = make_meta(module, population, dtype=torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(24)
    kw = {"device": "cuda", "generator": generator}
    obs, tail = torch.randn(K, T * E, OBS, **kw), torch.randn(K, E, OBS, **kw)
    with torch.no_grad():
        alpha, beta = module.beta_parameters(population.policy(population.actor, obs)[0])
        native = torch.distributions.Beta(alpha, beta).sample() * 0.98 + 0.01
    rewards = torch.randn(T, K * E, **kw)
    terms = (torch.rand(T, K * E, **kw) < 0.1).float()
    truncs = (torch.rand(T, K * E, **kw) < 0.1).float() * (1 - terms)
    slots = truncs.flatten().nonzero()[:, 0]
    assert slots.numel() > 0  # the truncation-bootstrap scatter is exercised
    final_obs = torch.randn(1, slots.numel(), OBS, **kw)
    gae_fn = module.get_gae_fn(compiled=False)
    mask = torch.ones(K, device="cuda")
    progress = torch.tensor([0.1, 0.5], device="cuda")

    def run(critic):
        population.critic = critic
        with torch.no_grad():
            batch, validation, targets = module.rollout_batches(population, gae_fn, obs, native, tail, rewards,
                                                                terms, truncs, final_obs, slots)
            state = (critic, population.critic_m, population.critic_v, population.critic_steps)
            for _ in range(3):
                *state, _ = population._critic_epoch(*state, torch.full((2 * K,), 1e-2, device="cuda"),
                                                     mask.repeat(2), obs.repeat(2, 1, 1), targets["returns"],
                                                     targets["values"].reshape(2 * K, -1))
            step = module.inner_step(population, meta, population.actor, population.memory, batch, mask, progress)
        return batch, validation, state[0], step

    original = {n: p.clone() for n, p in population.critic.items()}
    meta_rows = module.normalize_parameters({n: p[K:] + 0.3 * torch.randn_like(p[K:]) for n, p in original.items()},
                                            batched=True)
    perturbed = {n: torch.cat((p[:K], meta_rows[n])) for n, p in original.items()}  # student rows untouched
    first, second = run(original), run(perturbed)
    flat_a, spec_a = module.tree_flatten(first[0])
    flat_b, spec_b = module.tree_flatten(second[0])
    assert spec_a == spec_b and all(torch.equal(a, b) for a, b in zip(flat_a, flat_b))
    for name in original:  # the student critics trained identically; the meta-critics differ
        assert torch.equal(first[2][name][:K], second[2][name][:K]), name
    for a, b in zip(module.tree_flatten(first[3][:3])[0], module.tree_flatten(second[3][:3])[0]):
        assert torch.equal(a, b)
    assert not torch.equal(first[1]["grade_advantages"], second[1]["grade_advantages"])
    assert torch.equal(first[1]["obs"], second[1]["obs"])
    assert not torch.allclose(first[1]["grade_advantages"], module.to_student(first[0]["teacher"]["advantages"]))
    # layout: meta-critics equal to the student critics give bitwise-equal advantages and returns in both halves, and
    # the student half equals a single-critic GAE built the v13 way (no 2K column interleaving)
    mirrored = {n: torch.cat((p[:K], p[:K])) for n, p in original.items()}
    population.critic = mirrored
    with torch.no_grad():
        batch, validation, targets = module.rollout_batches(population, gae_fn, obs, native, tail, rewards, terms,
                                                            truncs, final_obs, slots)
        assert torch.equal(validation["grade_advantages"], module.to_student(batch["teacher"]["advantages"]))
        assert torch.equal(targets["returns"][K:], targets["returns"][:K])
        student = {n: p[:K] for n, p in original.items()}
        values = population.values(student, obs)
        tail_value = population.values(student, tail).reshape(K * E)
        every = population.values(student, final_obs.expand(K, -1, -1))
        truncation_values = torch.zeros(T * K * E, device="cuda")
        truncation_values.index_copy_(0, slots, every[(slots % (K * E)) // E, torch.arange(slots.numel(),
                                                                                           device="cuda")])
        adv, returns = gae_fn(rewards, module.to_time(values, T, E).reshape(T, K * E), terms, truncs,
                              truncation_values.view(T, K * E), tail_value, 0.99, 0.95)
        torch.testing.assert_close(batch["teacher"]["advantages"], module.split_envs(adv, K, E), rtol=1e-6,
                                   atol=1e-6)
        torch.testing.assert_close(targets["returns"][:K], module.to_student(module.split_envs(returns, K, E)),
                                   rtol=1e-6, atol=1e-6)


def test_with_a_credit_and_a_y_target_the_budget_binds_the_total_and_y_is_fit_unscaled(module):
    """A small credit (s > 2, where v16's shared scale made the y fit overshoot by 1 - s) and a y target: the total
    step's predicted KL is the budget, its measured KL matches (within 2x), fit_ratio = |y_new - yhat|^2 /
    |y - yhat|^2 < 1, and the y part alone (no credit) is the plain GN fit (fit_ratio < 0.5)."""
    torch.manual_seed(25)
    population = make_population(module, 2, 16, 64)
    generator = torch.Generator(device="cuda").manual_seed(26)
    batch = make_batch(module, population, population.actor, generator)
    alpha_old, beta_old = module.beta_parameters(population.policy(population.actor, batch["obs"])[0])
    _, y = population.policy(population.actor, batch["obs"])
    # a target the y head can represent: the predictions of a perturbed head on the same features
    shifted = dict(population.actor)
    weight = shifted["prediction.weight"]
    shifted["prediction.weight"] = weight + 0.05 * torch.randn(weight.shape, device="cuda", dtype=weight.dtype,
                                                               generator=generator)
    yhat = population.policy(shifted, batch["obs"])[1]
    credit = 0.005 * torch.randn(batch["native"].shape, device="cuda", dtype=torch.float64, generator=generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    budget = 0.002
    moved, info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], credit,
                                 yhat, one, 10, 0.0, 1.0, budget)
    assert (info["feasible"] > 0).all() and (info["step_scale"] > 2).all(), info["step_scale"]
    torch.testing.assert_close(predicted_total(info), torch.full_like(one, budget))
    logits_new, y_new = population.policy(moved, batch["obs"])
    kl = module.beta_kl(alpha_old, beta_old, *module.beta_parameters(logits_new)).sum(-1).mean(-1)
    assert ((kl / budget > 0.5) & (kl / budget < 2.0)).all(), kl
    assert (info["shrink"] == 1).all()
    error = (y - yhat).square().sum((1, 2))
    fit_ratio = (y_new - yhat).square().sum((1, 2)) / error
    assert (fit_ratio < 1).all(), fit_ratio  # v16's shared s > 2 overshot: fit_ratio 1.4 in its run
    # the y part itself is the unscaled fit (the remaining error is the s-scaled credit step's imperfect hold on y)
    y_only, y_info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                    torch.zeros_like(credit), yhat, one, 10, 0.0, 1.0, budget)
    assert (y_info["shrink"] == 1).all()
    assert ((population.policy(y_only, batch["obs"])[1] - yhat).square().sum((1, 2)) < 0.5 * error).all()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_credit_scale_hits_the_budget_with_finite_derivatives(module, dtype):
    """g^2 kl(s) = budget for b of either sign; the larger root when c0 >= budget but b < 0 reaches it; the minimizer
    and a shrink g < 1 when nothing does; s ~ sqrt(budget / floor) when a vanishes. Value and derivatives finite
    everywhere, gradient matches central differences (float64), s continuous across the reachable boundary."""
    budget = 0.002
    rows = [  # a, b, c0
        (1e-3, 1e-3, 1e-4), (1e-3, -1.5e-3, 6e-4), (4e-4, 0.0, 0.0), (0.0, 0.0, 0.0), (1e-30, 0.0, 0.0),
        (2e-3, 1e-4, 3e-3),  # b >= 0, c0 > budget: unreachable, s = 0, shrink
        (1e-3, -3e-3, 2.5e-3),  # b < 0, c0 > budget, disc > 0: reachable
        (1e-3, -1e-3, 3e-3),  # b < 0, disc < 0: unreachable, s = s* = 0.5
        (1e-3, 0.0, budget),  # c0 == budget exactly
    ]
    a, b, c0 = (torch.tensor(col, device="cuda", dtype=dtype, requires_grad=True) for col in zip(*rows))
    s, g, reachable = module.credit_scale(a, b, c0, budget)
    assert reachable.tolist() == [True, True, True, True, True, False, True, False, False]
    assert (s >= 0).all() and s[5] == 0 and abs(s[7].item() - 0.5) < 1e-6 and s[8] == 0
    assert (g[reachable] == 1).all() and (g[~reachable] <= 1 + 1e-6).all()
    regular = [0, 1, 2, 5, 6, 7, 8]
    total = g.square() * (a * s.square() + b * s + c0)
    rtol = 1e-10 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(total[regular], torch.full((len(regular),), budget, device="cuda", dtype=dtype),
                               rtol=rtol, atol=0)
    assert 0.9e6 < s[3] < 1.1e6 and 0.9e6 < s[4] < 1.1e6
    grads = torch.autograd.grad(s.sum() + g.sum(), (a, b, c0))
    assert all(torch.isfinite(gr).all() for gr in grads)
    if dtype == torch.float64:
        for x, gr in zip((a, b, c0), grads):
            for i in [0, 1, 2, 5, 6, 7]:
                e = torch.zeros_like(x)
                e[i] = 1e-10
                with torch.no_grad():
                    plus = sum(module.credit_scale(*[v + e if v is x else v for v in (a, b, c0)], budget)[:2])[i]
                    minus = sum(module.credit_scale(*[v - e if v is x else v for v in (a, b, c0)], budget)[:2])[i]
                torch.testing.assert_close(gr[i], (plus - minus) / 2e-10, rtol=1e-4, atol=1e-6)
    # continuity across the reachable boundary (b < 0, disc -> 0 from both sides)
    with torch.no_grad():
        a0, b0 = torch.tensor(1e-3, dtype=dtype, device="cuda"), torch.tensor(-1e-3, dtype=dtype, device="cuda")
        edge = budget + b0.square() / (4 * a0)  # disc = 0 at c0 = edge
        near = [module.credit_scale(a0, b0, edge + d, budget) for d in (-1e-9, 1e-9)]
        assert abs(near[0][0].item() - near[1][0].item()) < 1e-2 and abs(near[0][1].item() - near[1][1].item()) < 1e-4


@pytest.mark.parametrize("recompute", [True, False])
def test_meta_gradient_and_updates_equal_v17s(module, v17, recompute):
    """v18 changes only the budget sampling and how the solve shares Jacobian products: on identical students,
    teacher and rollouts, its inner steps (params, memory, diagnostics) and its window meta-gradient equal v17's."""
    populations, metas = [], []
    for mod in (module, v17):
        torch.manual_seed(27)
        population = make_population(mod, 2, 2, 6, meta_recompute=recompute, meta_inner_steps=3,
                                     student_cg_iterations=4, meta_output_reg=0.1, meta_ent_coef=0.01)
        populations.append(population)
        metas.append(make_meta(mod, population))
    for name, value in populations[0].actor.items():
        assert torch.equal(value, populations[1].actor[name])
    for a, b in zip(metas[0].parameters(), metas[1].parameters()):
        assert torch.equal(a, b)
    generator = torch.Generator(device="cuda").manual_seed(28)
    batches = [make_batch(module, populations[0], populations[0].actor, generator) for _ in range(3)]
    validation = make_validation(module, make_batch(module, populations[0], populations[0].actor, generator),
                                 generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    masks = [one, torch.tensor([1.0, 0.0], device="cuda", dtype=torch.float64), one]
    progress = torch.tensor([0.1, 0.6], device="cuda", dtype=torch.float64)
    grads = []
    for mod, population, meta in zip((module, v17), populations, metas):
        window = {"start": dict(population.actor), "segments": [], "regularizers": [], "real_updates": None}
        params, memory, infos = dict(population.actor), population.memory, []
        for batch, mask in zip(batches, masks):
            with torch.set_grad_enabled(not recompute):
                new_params, new_memory, reg, info = mod.inner_step(population, meta, params, memory, batch, mask,
                                                                   progress)
            window["segments"].append((params, memory, batch, mask, progress))
            window["regularizers"].append(reg)
            infos.append(info)
            params, memory = new_params, new_memory
        meta.zero_grad(set_to_none=True)
        loss, _ = mod.window_meta_gradient(population, meta, window, params, validation, one)
        grads.append(([p.grad.clone() for p in meta.parameters()], params, memory, infos, loss.detach()))
    ours, theirs = grads
    for a, b in zip(ours[0], theirs[0]):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)
    for name in ours[1]:
        torch.testing.assert_close(ours[1][name].detach(), theirs[1][name].detach(), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(ours[2].detach(), theirs[2].detach(), rtol=1e-10, atol=1e-12)
    for a, b in zip(ours[3], theirs[3]):
        for key in ("kl_hat", "kl_cross", "kl_y", "step_scale", "shrink", "cg_residual", "cg_residual_y"):
            torch.testing.assert_close(a[key], b[key], rtol=1e-8, atol=1e-14, msg=key)
    torch.testing.assert_close(ours[4], theirs[4], rtol=1e-12, atol=0)


def compile_counted(module):
    """cg_iteration through Inductor, counting compiled frames: a recompile-limit fallback to eager must not pass."""
    counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    return counter, torch.compile(module.cg_iteration, fullgraph=True, dynamic=False, backend=counter)


def cast(tree, dtype):
    return torch.utils._pytree.tree_map(lambda x: x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x,
                                        tree)


def solve_case(module, dtype, seed=29):
    """Identical (float64-drawn, then cast) students, teacher and two rollouts, plus the segment's other inputs."""
    torch.manual_seed(seed)
    populations = [make_population(module, 2, 2, 8, dtype=torch.float64) for _ in range(2)]
    meta = make_meta(module, populations[0])
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    batches = [make_batch(module, populations[0], populations[0].actor, generator) for _ in range(2)]
    cotangent = {n: torch.randn_like(p) for n, p in populations[0].actor.items()}
    grad_memory = torch.randn_like(populations[0].memory)
    for population in populations:
        population.actor = cast(dict(populations[0].actor), dtype)
        population.memory = populations[0].memory.to(dtype)
        population.actor_template.to(dtype)
        population.critic_template.to(dtype)
    meta = meta.to(dtype)
    one = lambda *v: torch.tensor(v, device="cuda", dtype=dtype)
    seg_args = (populations[0].actor, populations[0].memory, cast(batches[0], dtype), one(1.0, 0.0), one(0.2, 0.7),
                cast(cotangent, dtype), grad_memory.to(dtype), one(0.1)[0], one(1.0, 1.0))
    fresh = (populations[0].actor, populations[0].memory + 0.1, cast(batches[1], dtype), one(1.0, 1.0),
             one(0.5, 0.3)) + seg_args[5:]
    return populations, meta, seg_args, fresh


def relative_error(ours, theirs):
    """Per output group (each top-level output: a step's params / memory, a segment's teacher grads / adjoints),
    |ours - theirs| / |theirs| over the group's concatenated leaves: a leaf whose entries nearly cancel (a small
    teacher bias gradient) would otherwise make plain roundoff look relative-large."""
    assert len(ours) == len(theirs)
    errors = []
    for group_ours, group_theirs in zip(ours, theirs):
        flat_ours, flat_theirs = module_flatten(group_ours), module_flatten(group_theirs)
        assert len(flat_ours) == len(flat_theirs)
        a = torch.cat([x.double().flatten() for x in flat_ours])
        b = torch.cat([x.double().flatten() for x in flat_theirs])
        errors.append(((a - b).norm() / b.norm().clamp_min(1e-30)).item())
    return max(errors)


def module_flatten(tree):
    return [x.detach() for x in torch.utils._pytree.tree_leaves(tree) if torch.is_tensor(x)]


def test_compiled_solve_equals_eager_in_the_step_and_the_segment(module):
    """--compile fuses each CG iteration (Inductor) and differentiates it through RecomputedIterations. In float64
    the no-grad step and the recompute segment's VJP equal the eager solve's, also as CUDA graphs replayed on fresh
    inputs after an in-place teacher update; in float32 (training) the compiled solve is no further from the
    float64 truth than the eager one is."""
    torch._dynamo.reset()  # earlier tests' populations (each a new template, dtype, shape) filled the recompile cache
    old_fail = torch._dynamo.config.fail_on_recompile_limit_hit
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    try:
        (eager, compiled), meta, seg_args, fresh = solve_case(module, torch.float64)
        counter, compiled.cg_iteration = compile_counted(module)

        def step(population, *a):
            return step_with(module, population, meta, a)

        def segment(population, *a):
            return module.segment_vjp(population, meta, *a)

        for name, fn, args in (("step", step, seg_args[:5]), ("segment", segment, seg_args)):
            reference = fn(eager, *args)
            assert relative_error(fn(compiled, *args), reference) < 1e-9, name
            graphed = module.CapturedCall(functools.partial(fn, compiled), *args)
            assert relative_error(graphed(*args), reference) < 1e-9, name
            with torch.no_grad():  # the graph reads the teacher in place and copies in fresh inputs
                for parameter in meta.parameters():
                    parameter.mul_(1.01)
            fresh_args = fresh if name == "segment" else fresh[:5]
            assert relative_error(graphed(*fresh_args), fn(eager, *fresh_args)) < 1e-9, name
        assert counter.frame_count >= 2  # the no-grad solve and the recompute's grad variant, both Inductor
        # float32: both eager and compiled vs the float64 eager truth on the same (cast) inputs
        (truth_pop, _), truth_meta, truth_args, _ = solve_case(module, torch.float64)
        truth = {"step": step_with(module, truth_pop, truth_meta, truth_args[:5]),
                 "segment": module.segment_vjp(truth_pop, truth_meta, *truth_args)}
        (eager, compiled), meta, seg_args, _ = solve_case(module, torch.float32)
        _, compiled.cg_iteration = compile_counted(module)
        for name in ("step", "segment"):
            run = (lambda p: step_with(module, p, meta, seg_args[:5])) if name == "step" else (
                lambda p: module.segment_vjp(p, meta, *seg_args))
            eager_error = relative_error(run(eager), truth[name])
            compiled_error = relative_error(run(compiled), truth[name])
            assert compiled_error < 3 * eager_error + 1e-5, (name, eager_error, compiled_error)
    finally:
        torch._dynamo.config.fail_on_recompile_limit_hit = old_fail


def step_with(module, population, meta, args):
    with torch.no_grad():
        return module.inner_step(population, meta, *args)[:3]


def test_compiled_solve_equals_eager_in_keep_graph_mode(module):
    """--meta-recompute False --compile: the inner steps run with grad (non-leaf params after the first), and the
    window's backward runs through RecomputedIterations' compiled grad variant; float64, equal to eager."""
    torch._dynamo.reset()
    grads = []
    for compile_solve in (False, True):
        torch.manual_seed(31)
        population = make_population(module, 2, 2, 6, meta_recompute=False, meta_inner_steps=2,
                                     student_cg_iterations=4, meta_output_reg=0.1)
        meta = make_meta(module, population)
        if compile_solve:
            counter, population.cg_iteration = compile_counted(module)
        generator = torch.Generator(device="cuda").manual_seed(32)
        batches = [make_batch(module, population, population.actor, generator) for _ in range(2)]
        validation = make_validation(module, make_batch(module, population, population.actor, generator),
                                     generator)
        one = torch.ones(2, device="cuda", dtype=torch.float64)
        progress = torch.tensor([0.1, 0.6], device="cuda", dtype=torch.float64)
        window = {"start": dict(population.actor), "segments": [], "regularizers": [], "real_updates": None}
        params, memory = dict(population.actor), population.memory
        for batch in batches:
            with torch.enable_grad():
                params, memory, reg, _ = module.inner_step(population, meta, params, memory, batch, one, progress)
            window["segments"].append((None, None, batch, one, progress))
            window["regularizers"].append(reg)
        meta.zero_grad(set_to_none=True)
        module.window_meta_gradient(population, meta, window, params, validation, one)
        grads.append([p.grad.clone() for p in meta.parameters()])
    assert counter.frame_count >= 2
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)


def test_population_host_mirror_matches_the_device_policy(module):
    torch.manual_seed(18)
    population = make_population(module, 3, 4, 8, dtype=torch.float32)
    with torch.no_grad():  # distinct students, gains included
        population.actor = module.normalize_parameters(
            {n: p + 0.2 * torch.randn_like(p) for n, p in population.actor.items()}, batched=True)
    population.refresh_hosts()
    obs = torch.randn(12, OBS, device="cuda")
    host = population.host(np.ascontiguousarray(obs.cpu().numpy()))
    device, _ = population.policy(population.actor, obs.view(3, 4, OBS))
    torch.testing.assert_close(torch.from_numpy(host.copy()), device.reshape(12, -1).cpu(), rtol=1e-4, atol=1e-5)


def test_default_budgets_are_8m_4m_2m_1m_env_steps_and_eval_uses_the_training_rollout_shape(module):
    args = module.Args()
    per_update = args.num_envs * args.num_steps
    budgets = np.asarray(args.lifetime_updates) * per_update
    np.testing.assert_allclose(budgets, [8e6, 4e6, 2e6, 1e6], rtol=2e-3)
    evaluation = module.validate_args(module.Args(num_students=1, freeze_teacher=True))
    assert (evaluation.num_envs, evaluation.num_steps) == (args.num_envs, args.num_steps)
    assert evaluation.batch_size == per_update
