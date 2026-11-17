"""Direct check of mw_min_v7+ at M=1: the importance ratio pi / pi_exec at the executed weights in a real compiled
run. Wraps policy_gradient to record max |ratio - 1| for 30 iterations at the standard P=1 config."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("mw", ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_min_v9.py")
MW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MW)
errors = []
original = MW.policy_gradient


def recording(meta, weights, state, data, num_agents):
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():  # exactly as policy_gradient evaluates it (grad mode, compiled actor)
        ratio = (meta.logp(leaves, data) - data["exec_logp"]).exp()
    errors.append((ratio.detach() - 1).abs().max().item())
    return original(meta, weights, state, data, num_agents)


MW.policy_gradient = recording
iterations = 30
args = MW.Args(exp_name="ratio_check", num_agents=1, num_envs=16, num_steps=1024, env_threads=4, compile=True,
               adam_features=True, total_timesteps=16 * (1000 + iterations * 1024))
MW.main(args)
print(f"iterations {len(errors)} max|ratio-1| {max(errors):.3e} median {sorted(errors)[len(errors) // 2]:.3e}")
sys.stdout.flush()
