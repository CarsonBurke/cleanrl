"""Batched deterministic policies, stream loading and shared helpers for the prior gate."""
import glob, pathlib
import numpy as np, torch
from cleanrl.shared.host_actor import situ_glu
import torch.nn.functional as F
HERE = pathlib.Path(__file__).parent
RUNS = ["base", "lr6e4", "g97", "g995", "steps256", "ent01", "ep4", "lam85"]
GAMMA = 0.99

def run_dir(name): return sorted(glob.glob(f"runs/HalfCheetah-v4__prior_gate_log_v1_{name}__1__*"))[-1]
def load_actors(name): return torch.load(f"{run_dir(name)}/actors.pt", weights_only=False)

class Actors:
    """Stack of checkpointed actors. forward(obs, idx): obs (C,B,17) raw, one actor per row."""
    def __init__(self, checkpoints, device="cuda"):
        t = lambda z: torch.as_tensor(np.stack(z), dtype=torch.float32, device=device)
        self.w = {k: torch.stack([c["actor"][k] for c in checkpoints]).to(device) for k in checkpoints[0]["actor"]}
        self.mean = t([c["mean"].mean(0) for c in checkpoints]); self.std = t([np.sqrt(c["variance"].mean(0) + 1e-8) for c in checkpoints])
    def __call__(self, s, idx):
        W = lambda k: self.w[k][idx].mT
        x = ((s - self.mean[idx, None]) / self.std[idx, None]).clamp(-10, 10)
        stage = lambda x, n: F.normalize(situ_glu(x @ W(f"{n}.0.gate.weight"), x @ W(f"{n}.0.up.weight")) @ W(f"{n}.0.down.weight"), dim=-1)
        h = stage(x, "first"); b = stage(8 * h, "second")
        o = self.w["readout_gain"][idx, None] * (8 * F.normalize(h + b, dim=-1) @ W("head.0.weight") + self.w["head.0.bias"][idx, None])
        al, be = (F.softplus(o) + 1).chunk(2, -1)
        return 2 * al / (al + be) - 1

class Policies:
    """Composite policies: scale * (lam * A(s) + (1 - lam) * B(s)), with lam and scale per joint."""
    def __init__(self, actors, specs, device="cuda"):
        t = lambda k, d: torch.as_tensor(np.array([s[k] for s in specs]), dtype=d, device=device)
        self.actors, self.a, self.b = actors, t("a", torch.long), t("b", torch.long)
        self.lam, self.scale = t("lam", torch.float32)[:, None], t("scale", torch.float32)[:, None]
        self.mixed = bool((self.lam != 1).any())
    def __call__(self, s):
        x = self.actors(s, self.a)
        if self.mixed: x = self.lam * x + (1 - self.lam) * self.actors(s, self.b)
        return (self.scale * x).clamp(-1, 1)

def bank(names=RUNS):
    """All checkpoints of all runs in one stack, plus (run, step, row) for each."""
    cks, meta = [], []
    for n in names:
        for c in load_actors(n)["checkpoints"]: cks.append(c); meta.append((n, c["step"], c["row"]))
    return Actors(cks), meta
