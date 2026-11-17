"""Every-step parity and replay cost of scheduled tPC against BP on one fixed real rollout.

Same real batch and applied-update path as update_parity. Frozen-energy PC must match BP at round-off on the
same parameters; nudge-1 PC may differ only in the first stage. Also reports median replay seconds per rule.
"""
import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import update_parity as base
from cleanrl import ppo_continuous_action_sepclip_rglru_tpc_v2 as trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

base.trial = trial


class Arm(base.Arm):
    def __init__(self, agent, batch, args, pc):
        self.pc = pc
        super().__init__(agent, batch, None, args)

    def gradients(self):
        self.optimizer.zero_grad(set_to_none=False)
        if self.pc:
            trial.pc_gradients_into(self.agent, *self.batch, self.args)
        else:
            trial.ppo_loss(self.agent, *self.batch, self.args)[0].backward()

    def eager_reverse(self):
        grads = torch.autograd.grad(trial.ppo_loss(self.agent, *self.batch, self.args)[0], self.trainable, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for p, g in zip(self.trainable, grads)]

    def eager_rule(self):
        saved = [p.grad.clone() for p in self.trainable]
        self.gradients()
        result = [p.grad.clone() for p in self.trainable]
        for p, g in zip(self.trainable, saved):
            p.grad.copy_(g)
        return result


def timed_replay(arm):
    torch.cuda.synchronize()
    start = time.perf_counter()
    arm.graph.replay()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def run(template, rollout, args, pc_args, dtype, steps, device):
    agent, batch = base.prepare(template, rollout, args, dtype, device)
    bp = Arm(agent, batch, args, False)
    pc = Arm(copy.deepcopy(agent), batch, pc_args, True)
    names = [name for name, p in pc.agent.named_parameters() if p.requires_grad]
    rows, seconds = [], {"bp": [], "pc": []}
    for step in range(steps):
        seconds["bp"].append(timed_replay(bp))
        seconds["pc"].append(timed_replay(pc))
        replay_bp, replay_pc = [p.grad.clone() for p in bp.trainable], [p.grad.clone() for p in pc.trainable]
        reverse = pc.eager_reverse()
        per_parameter = {n: base.relative([a], [b]) for n, a, b in zip(names, replay_pc, reverse) if b.norm() > 0 or a.norm() > 0}
        worst = max((n for n in per_parameter if ".first." not in n), key=per_parameter.get)
        rows.append({
            "step": step, "same_params_all": base.relative(replay_pc, reverse),
            "same_params_worst_nonfirst": per_parameter[worst], "worst_name": worst,
            "same_params_first": max(v for n, v in per_parameter.items() if ".first." in n),
            "replay_vs_eager_bp": base.relative(replay_bp, bp.eager_reverse()),
            "replay_vs_eager_pc": base.relative(replay_pc, pc.eager_rule()),
        })
        bp.step()
        pc.step()
        rows[-1]["traj_params"] = base.relative(pc.trainable, bp.trainable)
        if step % 50 == 0 or step == steps - 1:
            print(json.dumps({"dtype": str(dtype), "frozen": pc_args.pc_frozen_energy, **rows[-1]}), flush=True)
    return {"rows": rows, "median_replay_s": {k: float(np.median(v[5:])) for k, v in seconds.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    options = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    np.random.seed(1)
    args = trial.validate_args(trial.Args(history="rtrl", norm_adv=False, clip_vloss=False, clip_coef_upper=0.2,
                                          compile=False, credit="bp"))
    device = torch.device("cuda")
    envs = make_mujoco_vector_env(args.env_id, args.num_envs, backend="native", num_threads=2)
    template = trial.Agent(envs, args).to(device)
    template.normalize_matrices()
    rollout = base.collect_rollout(template, envs, args, device)
    envs.close()
    results = {}
    for frozen in (True, False):
        pc_args = trial.validate_args(replace(args, credit="pc", pc_nudge=1.0, pc_frozen_energy=frozen))
        for dtype in (torch.float64, torch.float32):
            outcome = run(template, rollout, args, pc_args, dtype, options.steps, device)
            results[f"frozen={frozen},{dtype}"] = outcome
            rows = outcome["rows"]
            print(json.dumps({"summary": f"frozen={frozen},{dtype}", **outcome["median_replay_s"],
                              **{key: max(row[key] for row in rows) for key in
                                 ("same_params_all", "same_params_worst_nonfirst", "same_params_first",
                                  "replay_vs_eager_bp", "replay_vs_eager_pc")}}), flush=True)
    Path("benchmarks/tpc_rtrl_v1/update_parity_v2.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
