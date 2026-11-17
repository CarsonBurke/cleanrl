"""Replay a crash.pt dump: which inputs are nonfinite, and does the device actor reproduce the nonfinite output."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("mw", ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_scale_v1.py")
MW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MW)
dump = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
print("iteration", dump["iteration"], "step", dump["step"])
for group in ("state", "weights", "noise"):
    for name, value in dump[group].items():
        if torch.is_tensor(value) and value.is_floating_point():
            bad = ~torch.isfinite(value)
            info = f"absmax {value.abs().max().item():.4g}"
            if bad.any():
                rows = bad.flatten(1).any(1).nonzero().flatten().tolist() if value.dim() > 1 else []
                info += f" NONFINITE {int(bad.sum())} rows {rows[:20]}"
            print(f"{group}.{name} {tuple(value.shape)} {info}")
obs = dump["observations"].cuda()
print("obs finite", bool(torch.isfinite(obs).all()), "absmax", obs.abs().max().item())
act = MW.actor_forward(dump["weights"], obs[:, None])
for key, value in act.items():
    bad = ~torch.isfinite(value)
    print("actor", key, tuple(value.shape), "nonfinite envs", bad.flatten(1).any(1).nonzero().flatten().tolist()[:20],
          "absmax", value[torch.isfinite(value)].abs().max().item() if torch.isfinite(value).any() else None)
alpha, beta = (torch.nn.functional.softplus(act["y"]) + 1.0).chunk(2, dim=-1)
print("alpha max", alpha.max().item(), "beta max", beta.max().item(), "min", min(alpha.min().item(), beta.min().item()))
