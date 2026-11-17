"""Untrained mw_writer rules for online deployment, written through each version's own save_checkpoint.

Modeled on benchmarks/mwdiag_v13/make_checkpoints.py: seed, MetaWriter, MetaCritic, both Adams, then the
save_rule payload at iteration 0, round-tripped through the version's own loader with the deployment args.

usage: python make_checkpoints.py <version> <name> [key=value ...]   (values parsed as Python literals)
writes benchmarks/mw_research/writer/checkpoints/<version>_<name>.pt
"""
import ast
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
COMMON = dict(env_id="HalfCheetah-v4", num_agents=4, num_envs=16, seed=1, env_threads=4, meta_learning_rate=5e-5,
              write_kl=0.01, noise="power_spherical")


def load(version):
    path = ROOT / f"cleanrl/meta_writer/ppo_continuous_action_mw_writer_{version}.py"
    spec = importlib.util.spec_from_file_location(f"mw_writer_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(version, name, overrides):
    MW = load(version)
    args = MW.validate_args(MW.Args(exp_name=f"mw_writer_{version}_{name}", **{**COMMON, **overrides}))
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
    out = ROOT / "benchmarks/mw_research/writer/checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{version}_{name}.pt"
    MW.save_checkpoint(str(path), {
        "rule": MW.rule_state_dict(meta), "meta_optimizer": meta_optimizer.state_dict(),
        "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
        "lifetime_steps": args.lifetime_steps, "meta_steps": 0,
        "iteration": 0, "global_step": 0, "completed_lifetimes": 0,
        "env_id": args.env_id, "args": dict(vars(args)),
    })
    probe = MW.MetaWriter(layout, args, torch.zeros(act_dim, device=device)).to(device)
    probe_critic = MW.MetaCritic(obs_dim).to(device)
    saved = MW.load_checkpoint(str(path), probe, torch.optim.Adam(probe.parameters()), probe_critic,
                               torch.optim.Adam(probe_critic.parameters()), args, device)
    assert saved["meta_steps"] == 0
    parameters = sum(p.numel() for p in meta.parameters())
    print(path, f"{parameters / 1e6:.1f}M rule parameters")


if __name__ == "__main__":
    version, name, *pairs = sys.argv[1:]
    overrides = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    build(version, name, overrides)
