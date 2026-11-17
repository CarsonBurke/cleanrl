"""Why is v7's first student step not linear in the credit? Compare one probe draw against many, with and without
the nGPT renormalization, and report the spread of the preconditioner."""
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("v7", "cleanrl/meta_target/ppo_continuous_action_meta_target_v7.py")
m = importlib.util.module_from_spec(spec)
sys.modules["v7"] = m
spec.loader.exec_module(m)

torch.manual_seed(8)
actor = m.ResidualMLP(17, 12, output_std=0.01).cuda().double()
m.normalize_module(actor)
params = {n: p.detach().clone() for n, p in actor.named_parameters()}
obs = torch.randn(24, 2, 17, device="cuda", dtype=torch.float64)
with torch.no_grad():
    a, b = m.beta_parameters(actor(obs))
    native = torch.distributions.Beta(a, b).sample().clamp(1e-6, 1 - 1e-6)
    old = torch.distributions.Beta(a, b).log_prob(native)
credit = 1e-3 * torch.randn(24, 2, 6, device="cuda", dtype=torch.float64)
real_norm = m.normalize_parameters


def single_draw_probe(opt, steps):
    """The original v7 probe: one sign draw, its square folded `steps` times."""
    leaves = {n: v.detach().requires_grad_() for n, v in params.items()}
    alpha, beta = m.beta_parameters(torch.func.functional_call(actor, leaves, (obs,)))
    signs = torch.randint(0, 2, native.shape, device="cuda").mul(2).sub(1).double()
    loss = 2.0 * (signs * torch.distributions.Beta(alpha, beta).log_prob(native)).sum(-1).mean()
    grads = torch.autograd.grad(loss, list(leaves.values()))
    opt.refresh([{n: g.square() for n, g in zip(leaves, grads)}] * steps)


def run(draws, normalize):
    opt = m.StudentAdam(params, 0.0024, max_norm=1e9)
    if draws == 1:
        single_draw_probe(opt, 10)
    else:
        opt.probe(actor, params, obs, native, draws)
    p = opt.preconditioner()
    flat = torch.cat([v.flatten() for v in p.values()])
    m.normalize_parameters = real_norm if normalize else (lambda x: x)
    moves = []
    for s in (1.0, 10.0):
        new, _, _ = m.distil(actor, opt, params, obs, native, old, s * credit, 1, create_graph=False)
        moves.append(torch.cat([(params[n] - new[n].detach()).flatten() for n in params]))
    m.normalize_parameters = real_norm
    cos = torch.nn.functional.cosine_similarity(moves[0], moves[1], dim=0).item()
    q = torch.quantile(flat.float(), torch.tensor([0.5, 0.99, 1.0], device="cuda")).tolist()
    print(f"draws={draws:3d} normalize={normalize!s:5s} cos={cos:.5f} ratio={(moves[1].norm() / moves[0].norm()).item():.3f}"
          f" P median/p99/max={q[0]:.3g}/{q[1]:.3g}/{q[2]:.3g} max|step|={moves[1].abs().max().item():.3g}")


for draws in (1, 10, 100):
    for normalize in (True, False):
        torch.manual_seed(100)
        run(draws, normalize)
