"""Prints v10-vs-v9 agreement of executed writes and per-agent meta-gradients (fp32-exact and real bf16)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import pytest  # noqa: E402
import torch  # noqa: E402

import test_meta_writer_v10 as T  # noqa: E402


def report(tag):
    meta, old, entries, old_entries, noise_now, now, old_now = T.meta_gradient_case()
    agents, losses, errors, flats = T.MW.population_meta_gradient(meta, entries, noise_now, now)
    keeps = [entry.keep for entry in old_entries]
    scale = (now["outer_adv"] * now["exec_logp"]).abs().mean().item()
    for row, agent in enumerate(agents.tolist()):
        start = T.V9.chain_start(keeps, agent)
        loss, error, flat = T.V9.agent_meta_gradient(old, old_entries[start:], agent, noise_now, old_now, T.ENVS)
        print(f"{tag} agent {agent} (chain {start}..2): 1-cos={1 - torch.cosine_similarity(flats[row], flat, dim=0).item():.1e}"
              f" norm ratio-1={flats[row].norm().item() / flat.norm().item() - 1:.1e}"
              f" dloss/scale={abs(losses[row].item() - loss.item()) / scale:.1e}"
              f" recompute err v10={errors[row].item():.1e} v9={error.item():.1e}")


report("bf16")
monkeypatch = pytest.MonkeyPatch()
T.use_exact_arithmetic(monkeypatch)
report("fp32")
monkeypatch.undo()
