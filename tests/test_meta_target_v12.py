import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v12.py"
OBS, DIMS = 5, 2


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v12", SCRIPT)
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
    population.kl_coef = population.kl_coef.to(dtype)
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
    adv = torch.randn(T, K, E, **kw)
    term = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    trunc = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    signal = torch.randn(T, K, E, **kw)
    teacher = {"logits": module.to_time(logits, T, E), "native": module.to_time(native, T, E), "advantages": adv,
               "raw_advantages": 3.0 * adv, "deltas": signal, "values": signal, "next_values": signal,
               "rewards": signal, "terminations": term, "truncations": trunc,
               "dim_logp": module.to_time(old_native, T, E)}
    return {"obs": obs, "tail": tail, "native": native, "old_native": old_native,
            "advantages": module.to_student(adv), "done": torch.maximum(term, trunc), "teacher": teacher}


def test_vmapped_solve_equals_per_student_solve(module):
    torch.manual_seed(0)
    population = make_population(module, 3, 2, 6)
    generator = torch.Generator(device="cuda").manual_seed(1)
    batch = make_batch(module, population, population.actor, generator)
    credit = 0.05 * torch.randn_like(batch["old_native"])
    yhat = torch.randn(3, 12, 3, device="cuda", dtype=torch.float64)
    mask = torch.tensor([1.0, 1.0, 0.0], device="cuda", dtype=torch.float64)
    stacked, residual = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                       credit, yhat, mask, 6, 0.1, 1.0)
    for k in range(3):
        single = {n: p[k:k + 1] for n, p in population.actor.items()}
        alone, alone_residual = module.realize(population.actor_template, single, batch["obs"][k:k + 1],
                                               batch["native"][k:k + 1], credit[k:k + 1], yhat[k:k + 1],
                                               mask[k:k + 1], 6, 0.1, 1.0)
        for name in alone:
            torch.testing.assert_close(stacked[name][k:k + 1], alone[name], rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(residual[k:k + 1], alone_residual, rtol=1e-8, atol=1e-12)
    for name, value in population.actor.items():  # the masked student is untouched
        torch.testing.assert_close(stacked[name][2], value[2], rtol=0, atol=1e-15)


def run_window(module, population, meta, batches, validation, masks, progress):
    """N inner steps from the window start, no grad; then the outer loss and regularizers (the FD objective)."""
    params, memory, regs = dict(population.actor), population.memory, 0.0
    valid = torch.ones(population.K, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        for batch, mask in zip(batches, masks):
            params, memory, reg, _ = module.inner_step(population, meta, params, memory, batch, mask, progress)
            regs = regs + (valid * reg).sum()
        loss, _, _ = module.meta_objective(population, params, population.actor, validation, population.kl_coef,
                                           valid)
    return loss + population.args.meta_output_reg / (valid.sum() * len(batches)) * regs, params, memory


@pytest.mark.parametrize("recompute", [True, False])
def test_meta_gradient_through_n_steps_matches_finite_differences(module, recompute):
    """Directional derivative of the window objective in the teacher's parameters, through 3 differentiable GN solves
    (each solve's Jacobian moves with the params), the y read-back and the lifetime memory, vs central differences.
    One student's second update is masked (a warmup), as after a lifetime reset."""
    torch.manual_seed(2)
    population = make_population(module, 2, 2, 5, meta_recompute=recompute, meta_inner_steps=3,
                                 student_cg_iterations=4, meta_output_reg=0.1, meta_ent_coef=0.01)
    meta = make_meta(module, population)
    generator = torch.Generator(device="cuda").manual_seed(3)
    # Each train rollout sampled from the window-start policy (fixed data: the objective is a function of the rule)
    batches = [make_batch(module, population, population.actor, generator) for _ in range(3)]
    validation = make_batch(module, population, population.actor, generator)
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
    meta.zero_grad(set_to_none=True)
    module.window_meta_gradient(population, meta, window, params, validation, one)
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
                            torch.zeros_like(batch["old_native"]), y, one, 6, 0.0, 1.0)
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
        population.kl_coef *= 4
    before = {key: {n: p.clone() for n, p in getattr(population, key).items()}
              for key in ("actor", "critic", "critic_m", "critic_v")}
    steps, memory, coef = population.critic_steps.clone(), population.memory.clone(), population.kl_coef.clone()
    population.reset([1])
    for key, old in before.items():
        for name, value in getattr(population, key).items():
            torch.testing.assert_close(value[[0, 2]], old[name][[0, 2]], rtol=0, atol=0)
            assert not torch.equal(value[1], old[name][1])
    for name in population.critic_m:
        assert population.critic_m[name][1].abs().max() == 0 and population.critic_v[name][1].abs().max() == 0
    for name, axis in module.NORMALIZED_AXES.items():  # fresh students are on the nGPT manifold
        norms = torch.linalg.vector_norm(population.actor[name][1], dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms))
    assert population.critic_steps.tolist() == [steps[0].item(), 0.0, steps[2].item()]
    assert population.memory[1].abs().max() == 0 and torch.equal(population.memory[[0, 2]], memory[[0, 2]])
    assert population.kl_coef[1] == population.args.meta_kl_coef and torch.equal(population.kl_coef[[0, 2]],
                                                                                  coef[[0, 2]])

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
    # Budgets drawn with p ~ 1 / budget: equal experience per category.
    draws = np.array([lifetimes.sample() for _ in range(40_000)])
    experience = np.array([draws[draws == b].sum() for b in np.unique(draws)])
    assert experience.std() / experience.mean() < 0.05
    run_args = module.validate_args(module.Args(num_students=1, freeze_teacher=True))  # eval: one lifetime = the run
    run = module.Lifetimes(run_args, 487, np.random.default_rng(0))
    assert run.span.tolist() == [487] and run.expiring() == []


def test_y_regression_moves_y_toward_yhat(module):
    """Zero credit, a prediction target a GN step's linear model covers (residuals ~0.05, the scale of the rule's
    early targets): the stacked solve fits y toward yhat while the log-ratio rows hold the policy."""
    torch.manual_seed(5)
    population = make_population(module, 2, 4, 16)
    generator = torch.Generator(device="cuda").manual_seed(6)
    batch = make_batch(module, population, population.actor, generator)
    _, y = population.policy(population.actor, batch["obs"])
    yhat = y + 0.05 * torch.randn(y.shape, device="cuda", dtype=torch.float64, generator=generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    new, _ = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                            torch.zeros_like(batch["old_native"]), yhat, one, 10, 0.0, 1.0)
    logits_new, y_new = population.policy(new, batch["obs"])
    before = (y - yhat).square().sum((1, 2))
    after = (y_new - yhat).square().sum((1, 2))
    assert (after < 0.5 * before).all()
    alpha, beta = module.beta_parameters(logits_new)
    moved = module.beta_log_prob(alpha, beta, batch["native"]) - batch["old_native"]
    assert moved.square().mean().sqrt() < 0.1 * (y_new - y).square().mean().sqrt()


def test_credit_is_odd_in_the_evidence_and_yhat_is_bounded(module):
    torch.manual_seed(7)
    population = make_population(module, 2, 2, 8)
    meta = make_meta(module, population, head_init_std=0.5)
    generator = torch.Generator(device="cuda").manual_seed(8)
    data = dict(make_batch(module, population, population.actor, generator)["teacher"])
    data["y"] = data["y_next"] = torch.randn(8, 2, 2, 3, device="cuda", dtype=torch.float64, generator=generator)
    memory = torch.zeros(2, 8, device="cuda", dtype=torch.float64)
    progress = torch.tensor([0.2, 0.9], device="cuda", dtype=torch.float64)
    credit, yhat, new_memory, _ = meta(data, memory, progress)
    assert credit.shape == (8, 2, 2, DIMS) and yhat.shape == (8, 2, 2, 3) and new_memory.shape == (2, 8)
    flipped = {**data, **{key: -data[key] for key in ("advantages", "raw_advantages", "deltas")}}
    torch.testing.assert_close(meta(flipped, memory, progress)[0], -credit)
    assert yhat.abs().max() < 1 and credit.abs().max() > 0


def test_vmapped_critic_epoch_matches_torch_adam(module):
    """Per-student clip, Adam (own lr) and renormalization equal torch's Adam + clip_grad_norm_ on each alone; a
    masked student is untouched."""
    torch.manual_seed(9)
    population = make_population(module, 3, 2, 8, dtype=torch.float32)
    obs = torch.randn(3, 16, OBS, device="cuda")
    returns, old = 3.0 * torch.randn(3, 16, device="cuda"), torch.randn(3, 16, device="cuda")
    lr = torch.tensor([1e-2, 5e-3, 1e-2], device="cuda")
    mask = torch.tensor([1.0, 1.0, 0.0], device="cuda")
    initial = {n: p.clone() for n, p in population.critic.items()}
    state = (population.critic, population.critic_m, population.critic_v, population.critic_steps)
    for _ in range(3):
        *state, _ = population._critic_epoch(*state, lr, mask, obs, returns, old)
    for name in initial:
        torch.testing.assert_close(state[0][name][2], initial[name][2], rtol=0, atol=0)
    assert state[3].tolist() == [3.0, 3.0, 0.0]
    for k in range(2):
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
    fresh = module.MetaTarget(8, 8, 1.0, 0.005, 8, True).cuda()
    assert any(not torch.equal(a, b) for a, b in zip(saved["meta"].values(), fresh.state_dict().values()))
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
