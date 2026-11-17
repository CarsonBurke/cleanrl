"""How well do v8's 10 student steps solve the likelihood regression for an achievable target, per preconditioner
calibration and lr? Target: y = the per-dim log-ratio of a small random parameter perturbation (achievable), plus
optional unachievable noise. Reports loss_end / loss_start and the fraction of the target achieved."""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("v8", "cleanrl/meta_target/ppo_continuous_action_meta_target_v8.py")
m = importlib.util.module_from_spec(spec)
sys.modules["v8"] = m
spec.loader.exec_module(m)
Beta = torch.distributions.Beta

torch.manual_seed(1)
T, E, O, D = 1000, 12, 17, 6
actor = m.ResidualMLP(O, 2 * D, output_std=0.01).cuda()
m.normalize_module(actor)
params = {n: p.detach().clone() for n, p in actor.named_parameters()}
obs = torch.randn(T, E, O, device="cuda")


def logp_at(p, native):
    a, b = m.beta_parameters(torch.func.functional_call(actor, p, (obs,)))
    return Beta(a, b, validate_args=False).log_prob(native)


with torch.no_grad():
    a, b = m.beta_parameters(actor(obs))
    native = Beta(a, b).sample().clamp(1e-6, 1 - 1e-6)
    old = Beta(a, b).log_prob(native)
    for size in (0.003, 0.01, 0.03):
        perturbed = m.normalize_parameters({n: v + size * torch.randn_like(v) for n, v in params.items()})
        target = logp_at(perturbed, native) - old
        print(f"perturbation {size}: target rms {target.square().mean().sqrt().item():.4f}")
for size in (0.01,):
    with torch.no_grad():
        perturbed = m.normalize_parameters({n: v + size * torch.randn_like(v) for n, v in params.items()})
        target = logp_at(perturbed, native) - old
    rms = target.square().mean().sqrt()
    for noise in (0.0, 1.0):
        credit = target + noise * rms * torch.randn_like(target)
        for scale_name, factor in (("probe(v7/v8)", 1.0), ("fisher=probe*N/4", T * E / 4.0)):
            for lr in (0.0024, 0.0006, 0.024, 0.24):
                opt = m.StudentAdam(params, lr)
                opt.probe(actor, params, obs, native, 10)
                opt.v = {n: v * factor for n, v in opt.v.items()}
                new, losses, norms = m.distil(actor, opt, params, obs, native, old, credit, 10, create_graph=False)
                with torch.no_grad():
                    moved = logp_at(new, native) - old
                    achieved = (moved * target).sum() / target.square().sum()
                    end = (moved - credit).square().sum(-1).mean()
                print(f"noise {noise} {scale_name:17s} lr {lr:<7} loss end/start {(end / losses[0]).item():8.3f}"
                      f"  achieved {achieved.item():7.3f}  max grad_norm {norms.max().item():.3g}")
