"""Do the coarse latent-Q TD7 policies roll? Relatives of dgrl_mahalanobis_v2_dbu, which saved no weights. 10 episodes of the mean act: pay and turns at step / 1, / 8, / 32."""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.td7.dgrl.td7_latentq_dgrl_v1 import Actor, Encoder  # noqa: E402

NAMES = ["dgrl_v1_dbu", "delight_reference_v10_modal_mean", "delight_reference_v10_latent_all"]


@torch.no_grad()
def live(job):
    models, divide, seeds = job
    torch.set_num_threads(1)
    actor, encoder = Actor(17, 6), Encoder(17, 6)
    actor.load_state_dict(models["actor"]), encoder.load_state_dict(models["fixed_encoder"])
    envs = [gym.make("HalfCheetah-v4") for _ in seeds]
    for env in envs:
        env.unwrapped.model.opt.timestep /= divide
        env.unwrapped.frame_skip *= divide
    obs = np.array([env.reset(seed=s)[0] for env, s in zip(envs, seeds)])
    begin, pay = obs[:, 1].copy(), np.zeros(len(envs))
    for _ in range(1000):
        state = torch.from_numpy(obs.astype(np.float32))
        acts = actor(state, encoder.zs(state))[0].numpy()
        out = [env.step(a) for env, a in zip(envs, acts)]
        obs, pay = np.array([x[0] for x in out]), pay + [x[1] for x in out]
    return pay, (obs[:, 1] - begin) / (2 * np.pi)


if __name__ == "__main__":
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        waiting = []
        for name in NAMES:
            path = sorted(glob.glob(f"runs/HalfCheetah-v4__td7_latentq_{name}__1__*/checkpoint.pt"))[-1]
            saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            models = {k: {n: x.clone() for n, x in saved["agent"]["models"][k].items()} for k in ("actor", "fixed_encoder")}
            for divide in (1, 8, 32):
                parts = [pool.submit(live, (models, divide, range(90000 + i, 90005 + i))) for i in (0, 5)]
                waiting.append((name, saved["global_step"], divide, parts))
        for name, step, divide, parts in waiting:
            pay, turns = (np.concatenate(x) for x in zip(*[p.result() for p in parts]))
            print(f"{name} @{step} /{divide:<2} pay {pay.mean():8,.0f} (sd {pay.std():5,.0f})  turns mean {turns.mean():6.1f} min {turns.min():6.1f} max {turns.max():6.1f}", flush=True)
