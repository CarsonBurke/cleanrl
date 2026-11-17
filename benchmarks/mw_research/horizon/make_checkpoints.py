"""Untrained MW-horizon rules (power_spherical), one per version given on the command line, written through v13's own save_checkpoint.

The untrained flat writer is the identity write: its displacement and exploration heads are zero-initialized,
so the actor stays at its init and explores at noise_init until meta-learning moves the heads. Deploying these
with --meta-learning-rate > 0 is therefore pure online meta-learning from scratch, through the write_kl trust
region. Construction mirrors main(): seed, MetaWriter, MetaCritic, both Adams, then the save_rule payload schema
at iteration 0. The deployment must pass the same RULE_CONFIG (write_kl, noise, ...) or load_checkpoint refuses.
"""
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
SPEC = importlib.util.spec_from_file_location(
    f"mw_horizon_{VERSION}", ROOT / f"cleanrl/meta_writer/ppo_continuous_action_mw_horizon_{VERSION}.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)

ARMS = {"ps": {"noise": "power_spherical"}}
COMMON = dict(env_id="HalfCheetah-v4", num_agents=4, num_envs=16, seed=1, env_threads=4, meta_learning_rate=5e-5,
              write_kl=0.01)


def build(name, overrides, out_dir):
    args = MW.validate_args(MW.Args(exp_name=f"mw_horizon_{VERSION}_{name}", **COMMON, **overrides))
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
    # Round-trip through v13's own loader with the deployment args: RULE_CONFIG must match.
    probe = MW.MetaWriter(layout, args, torch.zeros(act_dim, device=device)).to(device)
    probe_critic = MW.MetaCritic(obs_dim).to(device)
    saved = MW.load_checkpoint(str(path), probe, torch.optim.Adam(probe.parameters()), probe_critic,
                               torch.optim.Adam(probe_critic.parameters()), args, device)
    assert saved["meta_steps"] == 0
    parameters = sum(p.numel() for p in meta.parameters())
    print(name, path, {k: saved["args"][k] for k in ("noise", "noise_init", "write_kl", "writer_dim")},
          f"{parameters / 1e6:.1f}M rule parameters")


if __name__ == "__main__":
    out = ROOT / f"benchmarks/mw_research/horizon/checkpoints/{VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    for arm, overrides in ARMS.items():
        build(arm, overrides, out)
