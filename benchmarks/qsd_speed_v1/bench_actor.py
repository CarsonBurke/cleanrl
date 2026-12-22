"""Actor-phase microbenchmark for qsd_fast_ens_{v7,speed_v1} at the utd4 config (actor width 256, N=8192).

usage: bench_actor.py <module> [--autotune] [--profile]
Times (CUDA events, median) the CG block graph (20 steps), the probe graph, _compute_actor_gradient,
_kl_descent, _load_basis, _current_kl, expected_q_gain and a full train_rollout round."""
import argparse
import copy
import importlib
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("module")
p.add_argument("--autotune", action="store_true")
p.add_argument("--profile", action="store_true")
p.add_argument("--rounds", type=int, default=6)
ns = p.parse_args()
mod = importlib.import_module(f"cleanrl.{ns.module}")
def autotune_compile(fn):
    return torch.compile(fn, fullgraph=True, dynamic=False,
                         options={"triton.cudagraphs": False, "max_autotune": True})
configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
dev = torch.device("cuda")
args = mod._base_validate_args(mod.Args(
    env_id="HalfCheetah-v4", num_envs=16, num_steps=512, exp_name="bench", total_timesteps=8000000, seed=1,
    env_threads=2, compile=True, actor_width=256, history_span=8, history_decay=0.7071, critic_updates_per_rollout=2048,
))
envs = make_training_env(args, "bench")
torch.manual_seed(1)
agent = mod.FastEnsAgent(envs, args).to(dev)
envs.close()
gen = torch.Generator().manual_seed(7)
with torch.no_grad():
    for prm in agent.actor.parameters():
        prm.add_(0.3 * torch.randn(prm.shape, generator=gen).to(prm) * (prm.std() if prm.numel() > 1 and prm.std() > 0 else 0.3))
    for prm in agent.fixed_encoder.parameters():
        prm.add_(0.02 * torch.randn(prm.shape, generator=gen).to(prm) * (prm.std() if prm.numel() > 1 and prm.std() > 0 else 0.1))
    agent.critic.td_ms.fill_(2.0)
n0 = args.batch_size
obs = torch.randn(n0, agent.state_dim, device=dev)
with torch.no_grad():
    native = torch.distributions.Beta(*agent.policy(obs)).sample().clamp(1e-4, 1 - 1e-4)
base_state = copy.deepcopy(agent.state_dict())
actor = mod.FastEnsActorV1(agent, args, dev)
actor.c_cal = 1.3
if ns.autotune:  # only the K-head critic evaluations (max_autotune fails to lower the Fisher products)
    for name in ("q_grad_fn", "q_val_fn", "q_head_fn"):
        setattr(actor, name, autotune_compile(getattr(actor, name)._torchdynamo_orig_callable))


def ev(fn, reps=20):
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def wall(fn, reps):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    return statistics.median(ts)


t0 = time.perf_counter()
reports = []
for r in range(ns.rounds):  # warm up compile + capture, then time whole rounds
    agent.load_state_dict(base_state)
    torch.manual_seed(11 + r)
    torch.cuda.synchronize()
    t = time.perf_counter()
    actor.train_rollout(obs, native, torch.zeros(n0, device=dev), critic_observations=obs, encoder_version=1)
    torch.cuda.synchronize()
    reports.append(1000 * (time.perf_counter() - t))
print(f"first round (compile) {reports[0]:.0f} ms; total warmup {time.perf_counter()-t0:.0f} s")
print(f"train_rollout round   median {statistics.median(reports[2:]):.1f} ms  all={[round(x) for x in reports]}")
print("last_report", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in actor.last_report.items()})
print("zs_report", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in actor.zs_report.items()})

grad = actor.gradient_sum.clone() * 1e-3
print(f"CG block graph (20 steps)  {ev(lambda: actor.graphs[0].replay()):.3f} ms")
print(f"probe graph                {ev(lambda: actor.graphs[1].replay()):.3f} ms")
print(f"bisect graph (8 KL)        {ev(lambda: actor.graphs[2].replay()):.3f} ms")
print(f"kl probe graph             {ev(lambda: actor.graphs[3].replay()):.3f} ms")
print(f"solve(120)                 {wall(lambda: actor.solve(grad), 10):.2f} ms wall")
print(f"_compute_actor_gradient    {wall(actor._compute_actor_gradient, 10):.2f} ms wall")
print(f"_load_basis                {wall(lambda: actor._load_basis(need_fp32_basis=True), 10):.2f} ms wall")
oa, ob = (x.clone() for x in actor._policy())
print(f"_kl_descent                {wall(lambda: actor._kl_descent(oa, ob), 10):.2f} ms wall")
print(f"_current_kl                {wall(actor._current_kl, 20):.2f} ms wall")
print(f"_set_candidate             {wall(lambda: actor._set_candidate(actor.cg_x, 0.1), 20):.2f} ms wall")
a2, b2 = actor._policy()
print(f"expected_q_gain            {wall(lambda: actor.expected_q_gain(oa, ob, a2, b2, 5), 10):.2f} ms wall")

if ns.profile:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        actor.graphs[0].replay()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        actor._compute_actor_gradient()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20, max_name_column_width=70))
