"""Interleaved A/B (same process, same contention) of v7 vs speed_v1 actor phases at the utd4 config."""
import copy
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 as fast  # noqa: E402
import cleanrl.ppo_continuous_action_qsd_fast_ens_v7 as v7  # noqa: E402
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
dev = torch.device("cuda")


def make_args(mod):
    return mod._base_validate_args(mod.Args(
        env_id="HalfCheetah-v4", num_envs=16, num_steps=512, exp_name="bench", total_timesteps=8000000, seed=1,
        env_threads=2, compile=True, actor_width=256, history_span=8, history_decay=0.7071,
        critic_updates_per_rollout=2048,
    ))


args = make_args(v7)
envs = make_training_env(args, "bench")
torch.manual_seed(1)
agent0 = v7.FastEnsAgent(envs, args).to(dev)
envs.close()
gen = torch.Generator().manual_seed(7)
with torch.no_grad():
    for prm in agent0.actor.parameters():
        prm.add_(0.3 * torch.randn(prm.shape, generator=gen).to(prm) * (prm.std() if prm.numel() > 1 and prm.std() > 0 else 0.3))
    for prm in agent0.fixed_encoder.parameters():
        prm.add_(0.02 * torch.randn(prm.shape, generator=gen).to(prm) * (prm.std() if prm.numel() > 1 and prm.std() > 0 else 0.1))
    agent0.critic.td_ms.fill_(2.0)
n0 = args.batch_size
obs = torch.randn(n0, agent0.state_dim, device=dev)
with torch.no_grad():
    native = torch.distributions.Beta(*agent0.policy(obs)).sample().clamp(1e-4, 1 - 1e-4)
state0 = copy.deepcopy(agent0.state_dict())

setups = {}
for name, mod in (("v7", v7), ("fast", fast)):
    agent = copy.deepcopy(agent0)
    actor = mod.FastEnsActorV1(agent, make_args(mod), dev)
    actor.c_cal = 1.3
    if name == "fast" and os.environ.get("AB_AUTOTUNE_CG"):
        actor.compiled_cg_step = torch.compile(
            actor.compiled_cg_step._torchdynamo_orig_callable, fullgraph=True, dynamic=False,
            options={"triton.cudagraphs": False, "max_autotune": True},
        )
    setups[name] = (agent, actor)


def round_fn(name, seed):
    agent, actor = setups[name]
    agent.load_state_dict(state0)
    torch.manual_seed(seed)
    actor.train_rollout(obs, native, torch.zeros(n0, device=dev), critic_observations=obs, encoder_version=1)


def wall(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t)


for name in setups:  # compile + capture
    for s in range(3):
        round_fn(name, 11 + s)
results = {}
for name in setups:
    _, actor = setups[name]
    print(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in actor.last_report.items()})
    print(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in actor.zs_report.items()})
grad = {n: setups[n][1].gradient_sum.clone() * 1e-3 for n in setups}
phases = {
    "train_rollout": lambda n: round_fn(n, 21),
    "cg_block_graph": lambda n: setups[n][1].graphs[0].replay(),
    "solve120": lambda n: setups[n][1].solve(grad[n]),
    "actor_gradient": lambda n: setups[n][1]._compute_actor_gradient(),
    "current_kl": lambda n: setups[n][1]._current_kl(),
}
for _ in range(15):
    for phase, fn in phases.items():
        for name in setups:
            results.setdefault((phase, name), []).append(wall(lambda: fn(name)))
for phase in phases:
    a, b = statistics.median(results[(phase, "v7")]), statistics.median(results[(phase, "fast")])
    print(f"{phase:16s} v7 {a:8.2f} ms   fast {b:8.2f} ms   saving {a - b:7.2f} ms ({100 * (1 - b / a):5.1f}%)")
