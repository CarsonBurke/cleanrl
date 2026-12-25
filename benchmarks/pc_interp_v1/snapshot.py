"""Run the frozen pc_v1 trainer and save what its actor update sees at chosen iterations.

usage: snapshot.py OUT_DIR ITER,ITER,... [pc_v1 trainer args]
The hook consumes no RNG, so a run reproduces the trainer's own trajectory.
"""
import sys
from pathlib import Path

import torch

from cleanrl.perceptron_critic import ppo_continuous_action_perceptron_critic_v1 as pc

out = Path(sys.argv[1])
wanted = {int(i) for i in sys.argv[2].split(",")}
sys.argv = [pc.__file__, *sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
update, iteration = pc.detached_actor_update, 0
train, replay = pc.CriticLearner.train_iteration, None


def remember_replay(self, buffer, *args, **kwargs):
    global replay
    replay = buffer
    return train(self, buffer, *args, **kwargs)




def hooked(actor, critic, raw_obs, obs_mean, obs_std, sigma_td, args):
    global iteration
    iteration += 1
    if iteration in wanted:
        cpu = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}  # noqa: E731
        torch.save(
            {"iteration": iteration, "actor": cpu(actor), "critic": cpu(critic), "raw_obs": raw_obs.cpu().clone(),
             "obs_mean": obs_mean.cpu().clone(), "obs_std": obs_std.cpu().clone(), "sigma_td": float(sigma_td), "args": vars(args),
             "replay": {k: getattr(replay, k)[: replay.size].cpu().clone() for k in ("raw_obs", "raw_next", "u_exec", "u_next", "rew", "term")}},
            out / f"iter{iteration:04d}.pt",
        )
    return update(actor, critic, raw_obs, obs_mean, obs_std, sigma_td, args)


pc.detached_actor_update = hooked
pc.CriticLearner.train_iteration = remember_replay
pc.main()
