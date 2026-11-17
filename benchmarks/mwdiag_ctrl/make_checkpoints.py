"""Untrained meta-writer v9 rules, one per control arm, written through v9's own save_checkpoint.

The untrained rule is row-wise Riemannian Adam with fixed controls (step_init, noise_init, momentum_init):
its control head is zero-initialized, so deploying it with --meta-learning-rate 0 measures the lifetime
effect of each control's bias. Construction mirrors main(): seed, MetaWriter, MetaCritic, both Adams, then
the save_rule payload schema at iteration 0.
"""
import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    "meta_writer_v9", ROOT / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v9.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

ARMS = {
    "center": {},
    "step005": {"step_init": 0.005}, "step02": {"step_init": 0.02},
    "noise005": {"noise_init": 0.005}, "noise02": {"noise_init": 0.02},
    "mom08": {"momentum_init": 0.8}, "mom095": {"momentum_init": 0.95},
}
COMMON = dict(env_id="HalfCheetah-v4", num_agents=4, num_envs=16, seed=1, env_threads=4, meta_learning_rate=0.0)


def build(name, overrides, out_dir):
    args = MW.validate_args(MW.Args(exp_name=f"mwdiag_ctrl_{name}", **COMMON, **overrides))
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    space = gym.make(args.env_id)
    obs_dim = int(np.prod(space.observation_space.shape))
    act_dim = int(np.prod(space.action_space.shape))
    low, high = space.action_space.low.astype(np.float32), space.action_space.high.astype(np.float32)
    space.close()
    layout = MW.Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (MW.WIDTH + 1) / 3.0)))
    meta = MW.MetaWriter(layout, args, torch.as_tensor(np.log(high - low), device=device)).to(device)
    meta_optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, betas=(0.9, 0.99), fused=True)
    critic = MW.MetaCritic(obs_dim).to(device)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
    assert meta.rows.log_step == math.log(args.step_init) and meta.rows.log_noise == math.log(args.noise_init)
    assert not meta.rows.controls.weight.any() and not meta.rows.controls.bias.any()
    path = out_dir / f"rule_{name}.pt"
    MW.save_checkpoint(str(path), {
        "rule": MW.rule_state_dict(meta), "meta_optimizer": meta_optimizer.state_dict(),
        "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
        "lifetime_steps": args.lifetime_steps, "meta_steps": 0,
        "iteration": 0, "global_step": 0, "completed_lifetimes": 0,
        "env_id": args.env_id, "args": dict(vars(args)),
    })
    # Round-trip through v9's own loader with the deployment args: RULE_CONFIG must match.
    probe = MW.MetaWriter(layout, args, torch.zeros(act_dim, device=device)).to(device)
    probe_critic = MW.MetaCritic(obs_dim).to(device)
    saved = MW.load_checkpoint(str(path), probe, torch.optim.Adam(probe.parameters()), probe_critic,
                               torch.optim.Adam(probe_critic.parameters()), args, device)
    assert saved["meta_steps"] == 0
    print(name, path, {k: saved["args"][k] for k in ("step_init", "noise_init", "momentum_init")})


if __name__ == "__main__":
    out = ROOT / "benchmarks/mwdiag_ctrl/checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    for arm, overrides in ARMS.items():
        build(arm, overrides, out)
