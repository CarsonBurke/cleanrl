"""v9's plain CG against v10's Jacobi-preconditioned CG at the trainer's shape (16 envs x 1000 steps, HalfCheetah
obs 17 / act 6, fp32, the real ResidualMLP actor), at init and sharpened (head bias and readout gain raised until
the mean Beta concentration alpha + beta reaches ~20 and ~50, mimicking late training).

Credit: c * (standardized random advantage broadcast over dims + 0.5 noise), c setting credit rms to 0.18 (the
trained teacher's). Reported per solver and iteration count: cg_residual (Euclidean normal-equation residual, v9's
tag), pcg_residual (M^-1 norm), the linear fraction <J delta, y> / |y|^2, the trainer's nonlinear realized_fraction
and residual_ratio, KL(old || new), and wall ms per graph-free solve (100 iterations: near the least-squares ceiling) and per meta trial (12 envs, with backward).

.venv/bin/python benchmarks/meta_target_v10/compare_solve.py   (through mlq)
"""
import importlib.util
import time

import torch
from torch.distributions import Beta


def load(version):
    path = f"cleanrl/meta_target/ppo_continuous_action_meta_target_{version}.py"
    spec = importlib.util.spec_from_file_location(f"meta_target_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v9, v10 = load("v9"), load("v10")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
T, E, O, D = 1000, 16, 17, 6
CREDIT_RMS = 0.18


def logp_at(actor, params, obs, native):
    alpha, beta = v10.beta_parameters(torch.func.functional_call(actor, params, (obs,)))
    return Beta(alpha, beta, validate_args=False).log_prob(native)


def sharpened(actor, params, obs, level):
    """params with head bias = level and readout gain = 1 + level / 2 (and the mean concentration there)."""
    moved = dict(params)
    moved["head.0.bias"] = torch.full_like(params["head.0.bias"], level)
    moved["readout_gain"] = torch.full_like(params["readout_gain"], 1.0 + 0.5 * level)
    with torch.no_grad():
        alpha, beta = v10.beta_parameters(torch.func.functional_call(actor, moved, (obs,)))
    return moved, (alpha + beta).mean().item()


def at_concentration(actor, params, obs, target):
    low, high = 0.0, 100.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        if sharpened(actor, params, obs, middle)[1] < target:
            low = middle
        else:
            high = middle
    return sharpened(actor, params, obs, 0.5 * (low + high))


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / repeats


torch.manual_seed(1)
actor = v10.ResidualMLP(O, 2 * D, output_std=0.01).cuda()
v10.normalize_module(actor)
init = {name: p.detach().clone() for name, p in actor.named_parameters()}
obs = torch.randn(T, E, O, device="cuda")
states = {"init": (init, None)}
for target in (20.0, 50.0):
    moved, concentration = at_concentration(actor, init, obs, target)
    states[f"sharp{int(target)}"] = (moved, concentration)

solvers = {"v9 cg": lambda *a, iterations: v9.realize(*a, iterations),
           "v10 pcg": lambda *a, iterations: v10.realize(*a, iterations, 0.0, 8)}
print(f"{'state':>8} {'conc':>6} {'solver':>8} {'it':>3} {'cg_res':>7} {'pcg_res':>7} {'lin_frac':>8} "
      f"{'realized':>8} {'res_ratio':>9} {'kl':>9} {'ms':>6} {'trial_ms':>8}")
for state, (params, _) in states.items():
    with torch.no_grad():
        alpha, beta = v10.beta_parameters(torch.func.functional_call(actor, params, (obs,)))
        concentration = (alpha + beta).mean().item()
        native = Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        old = logp_at(actor, params, obs, native)
    adv = torch.randn(T, E, device="cuda")
    adv = (adv - adv.mean()) / adv.std()
    shape = adv[..., None].expand(-1, -1, D) + 0.5 * torch.randn(T, E, D, device="cuda")
    credit = CREDIT_RMS * shape / shape.square().mean().sqrt()
    names, sizes = list(params), [value.numel() for value in params.values()]

    def linear(vector):
        moved = {n: params[n] + c.view_as(params[n]) for n, c in zip(names, vector.split(sizes))}
        return logp_at(actor, v10.normalize_parameters(moved), obs, native)

    zero = torch.zeros(sum(sizes), device="cuda")
    energy = credit.square().sum()
    trial_credit = credit[:, :12].clone().requires_grad_()
    held = (obs[:, 12:], native[:, 12:])
    for label, solve in solvers.items():
        for iterations in (10, 20, 100):
            with torch.no_grad():
                delta, residual = (v9.tangent_step(actor, params, obs, native, old, credit, iterations)
                                   if label == "v9 cg" else
                                   v10.tangent_step(actor, params, obs, native, old, credit, iterations, 0.0, 8))
                if label == "v9 cg":
                    residual = {"cg_residual": residual, "pcg_residual": residual}
                image = torch.func.jvp(linear, (zero,), (torch.cat([v.flatten() for v in delta.values()]),))[1]
                new = v10.normalize_parameters({n: v + delta[n] for n, v in params.items()})
                alpha_new, beta_new = v10.beta_parameters(torch.func.functional_call(actor, new, (obs,)))
                realized = Beta(alpha_new, beta_new, validate_args=False).log_prob(native) - old
                kl = v10.beta_kl(alpha, beta, alpha_new, beta_new).sum(-1).mean().item()
                ms = timed(lambda: solve(actor, params, obs, native, old, credit, iterations=iterations))

            def trial():
                new, _ = solve(actor, params, obs[:, :12], native[:, :12], old[:, :12], trial_credit,
                               iterations=iterations)
                logp_at(actor, new, *held).mean().backward()

            trial_ms = timed(trial) if iterations <= 20 else float("nan")
            print(f"{state:>8} {concentration:6.1f} {label:>8} {iterations:3d} "
                  f"{residual['cg_residual'].item():7.3f} {residual['pcg_residual'].item():7.3f} "
                  f"{((image * credit).sum() / energy).item():8.3f} {((realized * credit).sum() / energy).item():8.3f} "
                  f"{((realized - credit).square().sum() / energy).item():9.3f} {kl:9.2e} {ms:6.0f} {trial_ms:8.0f}",
                  flush=True)
print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
