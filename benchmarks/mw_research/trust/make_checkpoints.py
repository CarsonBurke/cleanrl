"""Untrained rules for the trust tree: python make_checkpoints.py <module_stem> <name> [key=value ...].

Same construction as benchmarks/mwdiag_v13/make_checkpoints.py (seed, MetaWriter, MetaCritic, both Adams, the
save_rule payload at iteration 0), so with v13-shaped writers the rule init is the baseline's, bitwise. key=value
pairs override Args (floats/ints/strings parsed by the Args field type); the deployment must pass the same
RULE_CONFIG values or load_checkpoint refuses. Writes benchmarks/mw_research/trust/checkpoints/rule_<name>.pt.
"""
import dataclasses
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


def load(stem):
    spec = importlib.util.spec_from_file_location(stem, ROOT / f"cleanrl/meta_writer/{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse(MW, pairs):
    types = {f.name: f.type for f in dataclasses.fields(MW.Args)}
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        kind = types[key]
        out[key] = (value == "True") if kind is bool else int(value) if kind is int else \
            float(value) if kind is float else value
    return out


def build(MW, name, overrides, out_dir):
    args = MW.validate_args(MW.Args(exp_name=name, **{**COMMON, **overrides}))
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
    path = out_dir / f"rule_{name}.pt"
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
    print(name, path, {k: saved["args"][k] for k in MW.RULE_CONFIG if k in overrides or k == "write_kl"})


if __name__ == "__main__":
    MW = load(sys.argv[1])
    out = ROOT / "benchmarks/mw_research/trust/checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    build(MW, sys.argv[2], parse(MW, sys.argv[3:]), out)
