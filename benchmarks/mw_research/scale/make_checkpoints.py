"""Untrained rules for the scale tree, built exactly as benchmarks/mwdiag_v13/make_checkpoints.py builds them.

usage: make_checkpoints.py <script.py> <name> [key=value ...]
Loads the meta-writer module at <script.py>, builds its MetaWriter/MetaCritic and both Adams under seed 1 with
the baseline config (power_spherical, write_kl 0.01, meta lr 5e-5) plus overrides, and writes
benchmarks/mw_research/scale/checkpoints/rule_<name>.pt through the module's own save_checkpoint, then
round-trips it through the module's load_checkpoint. The untrained flat writer is the identity write.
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


def load_module(script):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def build(MW, name, overrides, out_dir):
    args = MW.validate_args(MW.Args(exp_name=f"mw_scale_{name}", **{**COMMON, **overrides}))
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
    context = 1 + args.num_agents * getattr(args, "critic_slots", False)
    critic = (MW.MetaCritic(obs_dim, context) if context > 1 else MW.MetaCritic(obs_dim)).to(device)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
    for head in (meta.flat.delta, meta.flat.exploration):
        assert not head.weight.any() and not head.bias.any()
    path = out_dir / f"rule_{name}.pt"
    MW.save_checkpoint(str(path), {
        "rule": MW.rule_state_dict(meta), "meta_optimizer": meta_optimizer.state_dict(),
        "critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
        "lifetime_steps": args.lifetime_steps, "meta_steps": 0,
        "iteration": 0, "global_step": 0, "completed_lifetimes": 0,
        "env_id": args.env_id, "args": dict(vars(args)),
    })
    probe = MW.MetaWriter(layout, args, torch.zeros(act_dim, device=device)).to(device)
    probe_critic = (MW.MetaCritic(obs_dim, context) if context > 1 else MW.MetaCritic(obs_dim)).to(device)
    saved = MW.load_checkpoint(str(path), probe, torch.optim.Adam(probe.parameters()), probe_critic,
                               torch.optim.Adam(probe_critic.parameters()), args, device)
    assert saved["meta_steps"] == 0
    print(name, path, f"{sum(p.numel() for p in meta.parameters()) / 1e6:.1f}M rule parameters")


if __name__ == "__main__":
    out = ROOT / "benchmarks/mw_research/scale/checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    overrides = dict(item.split("=", 1) for item in sys.argv[3:])
    build(load_module(sys.argv[1]), sys.argv[2], {k: parse(v) for k, v in overrides.items()}, out)
