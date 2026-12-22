"""Cost/quality of math-changing cuts on speed_v1 (utd4 config): CG iteration caps and gradient passes."""
import copy
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 as fast  # noqa: E402
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
dev = torch.device("cuda")


def make_args(**kw):
    return fast._base_validate_args(fast.Args(
        env_id="HalfCheetah-v4", num_envs=16, num_steps=512, exp_name="bench", total_timesteps=8000000, seed=1,
        env_threads=2, compile=True, actor_width=256, history_span=8, history_decay=0.7071,
        critic_updates_per_rollout=2048, **kw,
    ))


args = make_args()
envs = make_training_env(args, "bench")
torch.manual_seed(1)
agent = fast.FastEnsAgent(envs, args).to(dev)
envs.close()
gen = torch.Generator().manual_seed(7)
with torch.no_grad():
    for prm in agent.actor.parameters():
        prm.add_(0.3 * torch.randn(prm.shape, generator=gen).to(prm) * (prm.std() if prm.numel() > 1 and prm.std() > 0 else 0.3))
    agent.critic.td_ms.fill_(2.0)
n0 = args.batch_size
obs = torch.randn(n0, agent.state_dim, device=dev)
with torch.no_grad():
    native = torch.distributions.Beta(*agent.policy(obs)).sample().clamp(1e-4, 1 - 1e-4)
state0 = copy.deepcopy(agent.state_dict())


def wall(fn, reps=10):
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    return statistics.median(ts)


actors = {p: fast.FastEnsActorV1(agent, make_args(actor_gradient_passes=p), dev) for p in (10, 4)}
for p, actor in actors.items():
    actor.c_cal = 1.3
    for s in range(3):
        agent.load_state_dict(state0)
        torch.manual_seed(11 + s)
        actor.train_rollout(obs, native, torch.zeros(n0, device=dev), critic_observations=obs, encoder_version=1)
    print(p, "passes:", {k: round(v, 5) if isinstance(v, float) else v for k, v in actor.last_report.items()})
a = actors[10]
grad = a.gradient_sum.clone() * (0.5 / a.gradient_sum.norm())
ref = a.solve(grad, 120, compute_probe=True)
x120, fx120, r120 = (t.clone() for t in ref)
for iters in (20, 40, 60, 120):
    x, fx, rel = a.solve(grad, iters, compute_probe=True)
    cos = torch.nn.functional.cosine_similarity(x, x120, dim=0).item()
    # quadratic-model value of the step direction at its own KL-optimal scale: g'x / sqrt(x'Fx) (higher = better)
    merit = (grad @ x / (x @ fx).sqrt()).item()
    t = wall(lambda: a.solve(grad, iters, compute_probe=False))
    print(f"CG {iters:3d} iters: {t:6.2f} ms  rel_residual={rel.item():.4f} cos_vs_120={cos:.5f} natural_merit={merit:.6f}")
for p, actor in actors.items():
    t = wall(actor._compute_actor_gradient)
    print(f"gradient passes={p:2d}: {t:6.2f} ms")
g10 = []
g4 = []
for s in range(6):  # gradient noise: cosine between independent gradient draws
    torch.manual_seed(100 + s)
    actors[10]._compute_actor_gradient()
    g10.append(actors[10].gradient_sum.clone())
    torch.manual_seed(200 + s)
    actors[4]._compute_actor_gradient()
    g4.append(actors[4].gradient_sum.clone())
cs = lambda g: statistics.mean(torch.nn.functional.cosine_similarity(g[i], g[j], dim=0).item() for i in range(6) for j in range(i + 1, 6))
print(f"mean pairwise gradient cosine: passes=10 {cs(g10):.4f}  passes=4 {cs(g4):.4f}")
