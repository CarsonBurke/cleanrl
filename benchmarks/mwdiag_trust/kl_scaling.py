"""How the v12 write's policy KL scales with the step: the KL of identical policies (the measurement floor),
then KL(scale) / scale^2 over the step scales, on the unit tests' synthetic rollout. Quadratic means flat."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_meta_writer_v12 as T  # noqa: E402

MW = T.MW
_, layout, state, meta, generator = T.build(write_kl=0.0)
noise, data = meta.draw_noise(T.AGENTS, generator), T.rollout()
with torch.no_grad():
    weights = meta.sample(state, noise)
    alpha, beta = T.old_policy(meta, weights, data)
    print("floor KL(identical):", meta.policy_kl(alpha, beta, state, noise, data).tolist())
    act = meta.actor(weights, data["obs"])
    print("act y dtype", act["y"].dtype)
    for source in ("random", "rule"):
      if source == "random":
        deltas = {name: torch.randn_like(state[name]) for name in MW.GROUPS}
      else:
        deltas = meta.step(state, weights, data, noise)[1]["deltas"]
      print(source, {name: d.abs().mean().item() for name, d in deltas.items()})
      proposal, steps, momenta, _ = meta.rows(state, deltas, data["lifetime_age"])
      for s in (1e-2, 3e-2, 0.1, 0.3, 1.0):
          scale = torch.full((T.AGENTS,), s, device="cuda")
          new = {**proposal, **MW.RowOptimizer.retract(state, steps, momenta, scale)}
          kl = meta.policy_kl(alpha, beta, new, noise, data)
          print(f"scale {s:7.3f}  KL {kl.tolist()}  KL/s^2 {(kl / s ** 2).tolist()}")
