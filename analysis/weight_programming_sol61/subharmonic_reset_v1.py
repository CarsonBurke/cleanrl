"""Measure the autonomous orbit program on ordinary full-reset episodes."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_space import core


class AutonomousOrbit(torch.nn.Module):
    def __init__(self, bank, n):
        super().__init__()
        for name, value in bank.items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("phase", torch.full((n,), -1, device=core.DEVICE, dtype=torch.long))
        self.register_buffer("stage", torch.zeros(n, device=core.DEVICE))
        self.register_buffer("age", torch.zeros(n, device=core.DEVICE))

    def reset(self):
        self.phase.fill_(-1)
        self.stage.zero_()
        self.age.zero_()

    def forward(self, inputs):
        raw = inputs[:, 17:]
        distance = ((raw[:, None] - self.path[0]) / self.scale).square().mean(-1)
        initial = distance.argmin(1)
        phase = torch.where(self.phase < 0, initial, self.phase)
        index = self.stage.floor().long().clamp_max(len(self.path) - 2)
        fraction = self.stage - index

        def interpolate(bank):
            first, last = bank[index, phase], bank[index + 1, phase]
            shape = (-1,) + (1,) * (first.ndim - 1)
            return torch.lerp(first, last, fraction.reshape(shape))

        path, tape, gain, matrix, gradient = [interpolate(bank) for bank in
                                             (self.path, self.tape, self.gain, self.transition, self.gradient)]
        error = ((raw - path) / self.scale)[..., None]
        lower, upper = -1 - tape, 1 - tape
        delta = (-(gain @ error).squeeze(-1)).clamp(lower, upper)
        g = (gradient @ error).squeeze(-1)
        for _ in range(5):
            delta = ((matrix @ delta[..., None]).squeeze(-1) - g).clamp(lower, upper)
        rms = error.square().mean(1).sqrt().squeeze(-1)
        self.stage.copy_((self.stage + 0.028 * ((rms < 0.085) & (self.age >= 30))).clamp_max(len(self.path) - 1))
        self.phase.copy_((phase + 1) % self.path.shape[1])
        self.age.add_(1)
        return torch.cat((tape + delta, torch.ones_like(rms[:, None]),
                          (self.age == 1)[:, None], rms[:, None]), dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("descent", type=Path)
    p.add_argument("lower", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    c, d, low, bridge = [json.loads(path.read_text()) for path in
                         (args.continuation, args.descent, args.lower, args.bridge)]
    if (low["previous_sha256"] != core.sha256(args.descent)
            or d["continuation_sha256"] != core.sha256(args.continuation)
            or c["bridge_sha256"] != core.sha256(args.bridge)):
        raise ValueError("Autonomous controller lineage mismatch")
    stages = [t["realized"] for t in reversed(low["trials"]) if t["accepted"]]
    stages += [t["realized"] for t in reversed(d["trials"]) if t["accepted"]]
    stages += [t["realized"] for t in reversed(c["directions"]["down"]) if t["accepted"]]
    stages += [bridge["realized"]]
    stages += [t["realized"] for t in c["directions"]["up"] if t["accepted"]]
    core.configure()
    torch.set_num_threads(1)
    bank = {"scale": stages[0]["scale"], **{key: [] for key in BANK_KEYS}}
    for orbit in stages:
        bank = append(bank, orbit)
    n, seed = 32, 616256
    # The checkpoint provides a matched comparator and frozen evaluation rows.
    # The autonomous actor reads only raw simulator observations.
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    actor = AutonomousOrbit(bank, n)
    report = dict(seed=seed, episodes=n, code_sha256=core.sha256(__file__),
                  lower_sha256=core.sha256(args.lower), bank=bank, arms={})
    for name, mode, policy in (("source_c8_mode", "mode", Reference(source, core.beta_mode)),
                               ("source_c8_mean", "mean", Reference(source, core.beta_mean)),
                               ("autonomous_orbit", "mean", actor)):
        start = time.perf_counter()
        result = evaluate(policy, ckpt, n, seed)
        returns = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=returns.tolist(),
                     fails=int((returns < 5000).sum()))
        if name == "autonomous_orbit":
            entry["final_stage"] = actor.stage.cpu().tolist()
            for reference, arm in report["arms"].items():
                entry[f"paired_vs_{reference}"] = core.paired(returns, next(iter(arm["modes"].values()))["returns"])
        weights = sum(np.asarray(value).size for value in bank.values()) if name == "autonomous_orbit" else 13263
        report["arms"][name] = {"manifest": {"actor_scalars": weights}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("final_stage"), flush=True)


if __name__ == "__main__":
    main()
