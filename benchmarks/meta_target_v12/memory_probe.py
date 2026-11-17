"""Attribute the retained autograd memory of one v12 inner step (the recompute sweep's live segment).

Random HalfCheetah-shaped data at the trainer's sizes; reports, per component, the memory a graph holds after the
forward (torch.cuda.memory_allocated deltas, attribution only; whole-process peaks come from benchmark.py) and the
peak during the segment's backward, plus wall time of forward and backward.

    .venv/bin/python benchmarks/meta_target_v12/memory_probe.py --students 4 --cg 10
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "cleanrl/meta_target/ppo_continuous_action_meta_target_v12.py"


def load():
    spec = importlib.util.spec_from_file_location("meta_target_v12", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_batch(module, population, generator, obs_dim=17):
    K, E, T = population.K, population.E, population.T
    obs = torch.randn(K, T * E, obs_dim, device="cuda", generator=generator)
    tail = torch.randn(K, E, obs_dim, device="cuda", generator=generator)
    with torch.no_grad():
        logits, _ = population.policy(population.actor, obs)
        alpha, beta = module.beta_parameters(logits)
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-4, 1 - 1e-4)
        old_native = module.beta_log_prob(alpha, beta, native)
    adv = torch.randn(T, K, E, device="cuda", generator=generator)
    flags = (torch.rand(T, K, E, device="cuda", generator=generator) < 0.001).float()
    teacher = {"logits": module.to_time(logits, T, E), "native": module.to_time(native, T, E), "advantages": adv,
               "raw_advantages": adv, "deltas": adv, "values": adv, "next_values": adv, "rewards": adv,
               "terminations": torch.zeros_like(flags), "truncations": flags,
               "dim_logp": module.to_time(old_native, T, E)}
    return {"obs": obs, "tail": tail, "native": native, "old_native": old_native,
            "advantages": module.to_student(adv), "done": flags, "teacher": teacher}


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (torch.cuda.memory_allocated() - base) / 2**20, (torch.cuda.max_memory_allocated() - base) / 2**20, \
        time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--students", type=int, default=4)
    parser.add_argument("--cg", type=int, default=10)
    parser.add_argument("--prediction-dim", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    module = load()
    torch.backends.cuda.matmul.allow_tf32 = False
    args = module.validate_args(module.Args(num_students=options.students, student_cg_iterations=options.cg,
                                            prediction_dim=options.prediction_dim, compile=False))
    population = module.Population(args, 17, 6, torch.zeros(6, device="cuda"), torch.device("cuda"))
    meta = module.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std, args.prediction_dim,
                             args.evidence_odd).cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    batch = make_batch(module, population, generator)
    mask = torch.ones(options.students, device="cuda")
    progress = torch.full((options.students,), 0.3, device="cuda")
    results = {}
    for repeat in range(options.repeats):
        data = dict(batch["teacher"])
        data["y"] = data["y_next"] = torch.zeros(args.num_steps, options.students, args.num_envs,
                                                 args.prediction_dim, device="cuda")
        out, held, peak, seconds = measure(lambda: meta(data, population.memory, progress))
        results["teacher_forward"] = {"held_mib": held, "peak_mib": peak, "s": seconds}
        del out
        target = torch.cat((batch["old_native"], torch.zeros(options.students, args.num_steps * args.num_envs,
                                                             args.prediction_dim, device="cuda")), -1)
        target.requires_grad_()
        out, held, peak, seconds = measure(lambda: module.realize(
            population.actor_template, population.actor, batch["obs"], batch["native"], target, mask, options.cg,
            0.0, 1.0))
        results["solve_constant_jacobian"] = {"held_mib": held, "peak_mib": peak, "s": seconds}
        del out
        leaves = {n: p.detach().requires_grad_() for n, p in population.actor.items()}
        out, held, peak, seconds = measure(lambda: module.realize(
            population.actor_template, leaves, batch["obs"], batch["native"], target, mask, options.cg, 0.0, 1.0))
        results["solve_moving_jacobian"] = {"held_mib": held, "peak_mib": peak, "s": seconds}
        del out
        memory_in = population.memory.detach().requires_grad_()

        def segment():
            with torch.enable_grad():
                params, memory, reg, _ = module.inner_step(population, meta, leaves, memory_in, batch, mask, progress)
            outputs = list(params.values()) + [memory, reg.sum()]
            cotangents = [torch.randn_like(p) for p in params.values()] + [torch.zeros_like(memory),
                                                                          torch.ones((), device="cuda")]
            return torch.autograd.grad(outputs, list(meta.parameters()) + list(leaves.values()) + [memory_in],
                                       cotangents, allow_unused=True)

        out, held, peak, seconds = measure(segment)
        results["segment_forward_backward"] = {"peak_mib": peak, "s": seconds}
        del out
        with torch.no_grad():
            _, held, peak, seconds = measure(lambda: module.inner_step(population, meta, population.actor,
                                                                       population.memory, batch, mask, progress))
        results["segment_no_grad"] = {"peak_mib": peak, "s": seconds}
    print(json.dumps({"options": vars(options), **results}, indent=1))


if __name__ == "__main__":
    main()
