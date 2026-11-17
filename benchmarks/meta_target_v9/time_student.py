"""Student wall time per rollout at the trainer's shape (16 x 1024, HalfCheetah dims): v7's probe + 10 Adam steps
against v9's 10-iteration CG solve, for the real (graph-free) update and one meta trial (12 envs, with backward).
Per rollout = 4 trials + 1 real update (+ v7's probe). Also reports v9's realized fraction on an achievable target."""
import importlib.util
import time

import torch


def load(version):
    path = f"cleanrl/meta_target/ppo_continuous_action_meta_target_{version}.py"
    spec = importlib.util.spec_from_file_location(f"meta_target_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        out = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats, out


v7, v9 = load("v7"), load("v9")
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(1)
T, E, O, D = 1024, 16, 17, 6
actor = v9.ResidualMLP(O, 2 * D, output_std=0.01).cuda()
v9.normalize_module(actor)
params = {n: p.detach().clone() for n, p in actor.named_parameters()}
obs = torch.randn(T, E, O, device="cuda")
Beta = torch.distributions.Beta


def logp_at(p, o, a):
    alpha, beta = v9.beta_parameters(torch.func.functional_call(actor, p, (o,)))
    return Beta(alpha, beta, validate_args=False).log_prob(a)


with torch.no_grad():
    alpha, beta = v9.beta_parameters(actor(obs))
    native = Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    old = logp_at(params, obs, native)
credit = 0.05 * torch.randn_like(old)
c = credit[:, :12].clone().requires_grad_()
held = (obs[:, 12:], native[:, 12:])

optimizer = v7.StudentAdam(params, 0.0024)
probe, _ = timed(lambda: v7.StudentAdam(params, 0.0024).probe(actor, params, obs, native, 10))
optimizer.probe(actor, params, obs, native, 10)
v7_real, _ = timed(lambda: v7.distil(actor, optimizer, params, obs, native, old, credit, 10, create_graph=False))


def v7_trial():
    leaves = {n: v.detach().requires_grad_() for n, v in params.items()}
    new, _, _ = v7.distil(actor, optimizer, leaves, obs[:, :12], native[:, :12], old[:, :12], c, 10)
    logp_at(new, *held).mean().backward()


def v9_trial():
    new, _ = v9.realize(actor, params, obs[:, :12], native[:, :12], old[:, :12], c, 10)
    logp_at(new, *held).mean().backward()


v7_meta, _ = timed(v7_trial)
with torch.no_grad():
    v9_real, _ = timed(lambda: v9.realize(actor, params, obs, native, old, credit, 10))
v9_meta, _ = timed(v9_trial)
print(f"v7: probe {probe * 1e3:.0f} ms, real {v7_real * 1e3:.0f} ms, trial {v7_meta * 1e3:.0f} ms, "
      f"per rollout {(probe + v7_real + 4 * v7_meta) * 1e3:.0f} ms")
print(f"v9: real {v9_real * 1e3:.0f} ms, trial {v9_meta * 1e3:.0f} ms, per rollout {(v9_real + 4 * v9_meta) * 1e3:.0f} ms")
print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

with torch.no_grad():
    for size in (0.003, 0.01, 0.03):
        perturbed = v9.normalize_parameters({n: v + size * torch.randn_like(v) for n, v in params.items()})
        target = logp_at(perturbed, obs, native) - old
        for iterations in (5, 10, 20, 40):
            new, residual = v9.realize(actor, params, obs, native, old, target, iterations)
            moved = logp_at(new, obs, native) - old
            energy = target.square().sum()
            print(f"perturbation {size} target rms {target.square().mean().sqrt().item():.4f} cg {iterations:2d}: "
                  f"realized {((moved * target).sum() / energy).item():.3f} "
                  f"residual_ratio {((moved - target).square().sum() / energy).item():.4f} "
                  f"cg_residual {residual.item():.3g}")
