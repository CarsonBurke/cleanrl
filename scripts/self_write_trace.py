"""Capture the original failure trajectory for fixed-experience interventions."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl import ppo_continuous_action_self_write_v4 as v4
from cleanrl import ppo_continuous_action_self_write_innovation_v5 as v5


class TraceComplete(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["v4", "v5"])
    opts = parser.parse_args()
    trainer, limit = (v4, 107) if opts.version == "v4" else (v5, 29)
    args = trainer.Args(exp_name=f"self_write_probe_{opts.version}", env_threads=8)
    trainer.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    root = Path("runs") / name

    class Trace(trainer.HostWeights):
        steps = 0

        def transition(self, action, reward, final_obs, writes):
            if self.steps == 0:
                self.events = np.empty((args.num_steps, args.num_envs, 2, trainer.D), np.float32)
            if self.steps % args.num_steps == 0:
                self.start = self.w.copy()
            pair = super().transition(action, reward, final_obs, writes)
            i = self.steps % args.num_steps
            self.events[i, :, 0], self.events[i, :, 1] = pair
            self.steps += 1
            if self.steps % args.num_steps == 0:
                index = self.steps // args.num_steps
                np.savez(root / f"trace_{index:03d}.npz", start=self.start, end=self.w, base=self.base,
                         events=self.events)
                if index == limit:
                    raise TraceComplete
            return pair

    trainer.HostWeights = Trace
    with ExitStack() as resources:
        writer = resources.enter_context(SummaryWriter(str(root)))
        env = trainer.make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=args.env_threads, run_name=name)
        resources.callback(env.close)
        try:
            trainer.train(args, env, writer, root, resources)
        except TraceComplete:
            print(f"Captured {limit} rollouts in {root}")


if __name__ == "__main__":
    main()
