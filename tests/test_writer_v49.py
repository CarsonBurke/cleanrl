from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes,TASKS


def test_native_terminal_writes_and_matched_resets():
    configure_runtime(matmul_precision="highest",allow_tf32=False)
    torch.manual_seed(1)
    runner = Lifetimes(32,1,native=True)
    g = torch.randn(16,160,device="cuda").repeat(2,1)*.15
    seeds = np.random.default_rng(1).integers(10**9,size=(5,16))
    seeds = np.tile(seeds,(1,2))
    runner.pop.reset(g)
    before = runner.pop.counter.clone()
    for task in TASKS:
        with closing(make_mujoco_vector_env(task,32,num_threads=2,max_episode_steps=1001,copy=False)) as env:
            scores,ages = runner.run(env,g,seeds,[128]*5)
        np.testing.assert_array_equal(scores[:,:16],scores[:,16:])
        np.testing.assert_array_equal(ages[:,:16],ages[:,16:])
        np.testing.assert_array_equal((runner.pop.counter-before).cpu().numpy(),(ages.sum(0)+5)*2**24)
        if task=="HalfCheetah-v4":
            assert (ages==128).all()
        else:
            assert (ages<128).any()
