import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SCRIPT = Path(__file__).resolve().parents[1] / "cleanrl/meta_target/ppo_continuous_action_meta_target_v14.py"
OBS, DIMS = 5, 2


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("meta_target_v14", SCRIPT)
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
    adv = torch.randn(T, K, E, **kw)
    term = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    trunc = (torch.rand(T, K, E, **kw) < 0.05).to(dtype)
    signal = torch.randn(T, K, E, **kw)
    teacher = {"logits": module.to_time(logits, T, E), "native": module.to_time(native, T, E), "advantages": adv,
               "raw_advantages": 3.0 * adv, "deltas": signal, "values": signal, "next_values": signal,
               "rewards": signal, "terminations": term, "truncations": trunc,
               "dim_logp": module.to_time(old_native, T, E)}
    return {"obs": obs, "tail": tail, "native": native, "old_native": old_native,
            "grade_advantages": module.to_student(adv), "done": torch.maximum(term, trunc), "teacher": teacher}


def test_vmapped_solve_equals_per_student_solve(module):
    torch.manual_seed(0)
    population = make_population(module, 3, 2, 6)
    generator = torch.Generator(device="cuda").manual_seed(1)
    batch = make_batch(module, population, population.actor, generator)
    credit = 0.05 * torch.randn_like(batch["old_native"])
    yhat = torch.randn(3, 12, 3, device="cuda", dtype=torch.float64)
    mask = torch.tensor([1.0, 1.0, 0.0], device="cuda", dtype=torch.float64)
    stacked, residual = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                       credit, yhat, mask, 6, 0.1, 1.0, 1e-5)
    assert (residual["step_scale"][:2] < 1).all()  # the cap binds, per student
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


@pytest.mark.parametrize("recompute,clip,max_kl", [(True, False, 10.0), (False, False, 10.0), (True, True, 10.0),
                                                   (True, False, 1e-6)])
def test_meta_gradient_through_n_steps_matches_finite_differences(module, recompute, clip, max_kl):
    """Directional derivative of the window objective in the teacher's parameters, through 3 differentiable GN solves
    (each solve's Jacobian moves with the params), the y read-back and the lifetime memory, vs central differences.
    One student's second update is masked (a warmup), as after a lifetime reset. Also with the meta clip on (the mask
    is piecewise constant) and with a binding per-update KL cap (the scaled step stays differentiable)."""
    torch.manual_seed(2)
    population = make_population(module, 2, 2, 5, meta_recompute=recompute, meta_inner_steps=3,
                                 student_cg_iterations=4, meta_output_reg=0.1, meta_ent_coef=0.01, meta_clip=clip,
                                 meta_clip_low=0.02, meta_clip_high=0.02, student_max_kl=max_kl)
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
    with torch.no_grad():
        solve_info = module.inner_step(population, meta, window["segments"][0][0], population.memory, batches[0],
                                       one, progress)[3]
    assert (solve_info["step_scale"] < 1).all() == (max_kl < 1)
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
                            torch.zeros_like(batch["old_native"]), y, one, 6, 0.0, 1.0, 0.03)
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
                            torch.zeros_like(batch["old_native"]), yhat, one, 10, 0.0, 1.0, float("inf"))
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
    # one versioned checkpoint per meta-step (--save-every 1), the latest equal to teacher.pt
    versions = sorted(int(path.stem.split("_")[1]) for path in tmp_path.glob("teacher_*.pt"))
    assert versions == list(range(1, saved["meta_steps"] + 1))
    last = torch.load(tmp_path / f"teacher_{saved['meta_steps']}.pt", map_location="cuda")
    assert all(torch.equal(last["meta"][n], v) for n, v in saved["meta"].items())
    assert not list(tmp_path.glob("*.tmp"))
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
    batch = make_batch(module, population, final, generator)  # validation samples come from pi_N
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


def test_predicted_kl_tracks_the_measured_kl_and_the_cap_binds_to_it(module):
    """kl_hat from the CG's residual bookkeeping tracks KL(pi_old || pi_new) of the realized step (within 2x: it is the
    in-sample empirical-Fisher quadratic), and a binding cap scales the step by s, so the realized KL scales by s^2
    (the quadratic regime) and its prediction lands exactly at max_kl."""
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

    credit = 0.02 * torch.randn(batch["old_native"].shape, device="cuda", dtype=torch.float64, generator=generator)
    free, info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], credit, y,
                                one, 10, 0.0, 1.0, float("inf"))
    assert (info["step_scale"] == 1).all()
    free_kl = measured(free)
    assert ((info["kl_hat"] / free_kl > 0.5) & (info["kl_hat"] / free_kl < 2.0)).all(), (info["kl_hat"], free_kl)
    cap = 0.25 * info["kl_hat"].min().item()
    capped, capped_info = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"],
                                         credit, y, one, 10, 0.0, 1.0, cap)
    torch.testing.assert_close(capped_info["step_scale"], (cap / info["kl_hat"]).sqrt())
    torch.testing.assert_close(capped_info["kl_hat"] * capped_info["step_scale"].square(),
                               torch.full_like(info["kl_hat"], cap))
    torch.testing.assert_close(measured(capped), capped_info["step_scale"].square() * free_kl, rtol=0.1, atol=0)
    # a vanishing (but nonzero) requested step has a finite derivative through the cap
    leaf = (1e-100 * credit).requires_grad_()  # kl_hat ~ 1e-204: 1 / kl_hat^2 overflows
    moved, _ = module.realize(population.actor_template, population.actor, batch["obs"], batch["native"], leaf, y,
                              one, 10, 0.0, 1.0, 0.03)
    grad, = torch.autograd.grad(sum(p.sum() for p in moved.values()), leaf)
    assert torch.isfinite(grad).all()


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


def test_meta_value_epoch_matches_torch_adam_and_fits(module):
    """V_m's compiled-shape full-batch step equals torch's Adam + clip_grad_norm_ + nGPT renormalization."""
    torch.manual_seed(20)
    args = module.validate_args(module.Args(compile=False, meta_value_hidden=32, meta_value_learning_rate=3e-3))
    meta_value = module.MetaValue(args, OBS, DIMS, torch.device("cuda"))
    inputs, targets = torch.randn(64, OBS + 2 * DIMS + 1, device="cuda"), torch.randn(64, device="cuda")
    reference = module.Critic(OBS + 2 * DIMS + 1, 32).cuda()
    with torch.no_grad():
        for name, p in reference.named_parameters():
            p.copy_(meta_value.params[name])
    optimizer = torch.optim.Adam(reference.parameters(), lr=3e-3, eps=1e-5)
    first = None
    for _ in range(3):
        loss = meta_value.train(inputs, targets)
        first = loss if first is None else first
    for _ in range(3 * args.meta_value_epochs):
        optimizer.zero_grad()
        (0.5 * (reference(inputs) - targets).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), args.max_grad_norm)
        optimizer.step()
        module.normalize_module(reference)
    for name, p in reference.named_parameters():
        torch.testing.assert_close(meta_value.params[name], p.detach(), rtol=1e-4, atol=1e-5, msg=name)
    assert loss < first
    assert meta_value.steps.item() == 3 * args.meta_value_epochs


def test_meta_value_inputs_are_detached_policy_descriptors(module):
    logits = torch.randn(3, 5, 2 * DIMS, device="cuda", requires_grad=True)
    with torch.no_grad():
        x = module.MetaValue.inputs(torch.randn(3, 5, OBS, device="cuda"), logits, torch.rand(3, 5, device="cuda"))
    assert x.shape == (3, 5, OBS + 2 * DIMS + 1) and not x.requires_grad
    alpha, beta = module.beta_parameters(logits.detach())
    torch.testing.assert_close(x[..., OBS:OBS + DIMS], 2 * alpha / (alpha + beta) - 1)


def test_explained_variance_per_student(module):
    targets = torch.randn(2, 1000, device="cuda", dtype=torch.float64)
    predictions = torch.stack((targets[0], torch.zeros_like(targets[1])))
    ev = module.explained_variance_per_student(predictions, targets)
    torch.testing.assert_close(ev, torch.tensor([1.0, 0.0], device="cuda", dtype=torch.float64))


def test_meta_value_is_trained_and_checkpointed(module, tmp_path, monkeypatch):
    """V_m trains and is checkpointed during meta-training (test_inner_step_ignores_the_grade covers the data path)."""
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "teacher.pt"
    module.main(TINY + ["--num-students", "2", "--total-timesteps", str(2 * 2 * 16 * 8), "--lifetime-updates", "4",
                        "--teacher-save", str(checkpoint), "--meta-value-hidden", "16"])
    saved = torch.load(checkpoint, map_location="cuda")
    assert saved["meta_value"]["steps"].item() > 0
    assert all(torch.isfinite(v).all() for v in saved["meta_value"]["params"].values())


def test_inner_step_ignores_the_grade(module):
    """Data path, not just source text: the student's update (credit, yhat, new params, memory) is bit-identical
    whatever the grade advantages are."""
    torch.manual_seed(22)
    population = make_population(module, 2, 2, 6)
    meta = make_meta(module, population)
    generator = torch.Generator(device="cuda").manual_seed(23)
    batch = make_batch(module, population, population.actor, generator)
    one = torch.ones(2, device="cuda", dtype=torch.float64)
    progress = torch.tensor([0.1, 0.5], device="cuda", dtype=torch.float64)
    with torch.no_grad():
        first = module.inner_step(population, meta, population.actor, population.memory, batch, one, progress)
        other = {**batch, "grade_advantages": 100.0 * torch.randn_like(batch["grade_advantages"])}
        second = module.inner_step(population, meta, population.actor, population.memory, other, one, progress)
    for a, b in zip(torch.utils._pytree.tree_leaves(first), torch.utils._pytree.tree_leaves(second)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("compiled", [False, True])
def test_joint_gae_columns_equal_separate_calls_and_lambda_one_is_the_bootstrapped_return(module, compiled):
    from types import SimpleNamespace

    from cleanrl.shared.ppo_loop import get_gae_fn

    torch.manual_seed(24)
    T, KE, gamma = 7, 3, 0.9
    rand = lambda *shape: torch.randn(*shape, device="cuda")  # noqa: E731
    upload = SimpleNamespace(rewards=rand(T, KE), terminations=(torch.rand(T, KE, device="cuda") < 0.2).float(),
                             truncations=(torch.rand(T, KE, device="cuda") < 0.2).float())
    upload.truncations *= 1.0 - upload.terminations
    critic, vm = (rand(T, KE), rand(T, KE), rand(KE)), (rand(T, KE), rand(T, KE), rand(KE))
    lambdas = torch.cat([torch.full((T, KE), lam, device="cuda") for lam in (0.95, 1.0, 0.8)], 1)
    gae_fn = get_gae_fn(compiled=compiled)
    (adv, ret), (grade_adv, grade_ret), targets = module.joint_gae(gae_fn, upload, critic, vm, lambdas, gamma)
    reference = get_gae_fn(compiled=False)
    args = (upload.rewards, critic[0], upload.terminations, upload.truncations, critic[1], critic[2], gamma)
    torch.testing.assert_close(adv, reference(*args, 0.95)[0])
    torch.testing.assert_close(targets, reference(upload.rewards, vm[0], upload.terminations, upload.truncations,
                                                  vm[1], vm[2], gamma, 0.8)[1])
    # lambda = 1: the discounted return, cut at terminations, bootstrapped by V_m at truncations and the end
    expected = torch.empty(T, KE, device="cuda")
    following = vm[2]
    for t in reversed(range(T)):
        following = torch.where(upload.truncations[t].bool(), vm[1][t], following)
        following = upload.rewards[t] + gamma * (1.0 - upload.terminations[t]) * following
        expected[t] = following
    torch.testing.assert_close(grade_ret, expected)
    torch.testing.assert_close(grade_adv, expected - vm[0])
