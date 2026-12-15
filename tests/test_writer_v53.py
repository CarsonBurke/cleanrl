from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import evaluate_centers, prepare_evaluator
from cleanrl.weight_belief.evolved_writer_mixed_v49 import Lifetimes, TASKS
from cleanrl.weight_belief.evolved_writer_mixed_v53 import AdaptivePopulation
from functools import partial


def test_mixed_uses_live_alpha_and_preserves_native_hc():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = Lifetimes(16, 1, native=True, population=AdaptivePopulation)
    assert p.pop.genes == 164 and not p.pop.birth_rule and not p.pop.clocks
    g = torch.randn(1, 164, device="cuda")*.15
    args = dict(seed=1, hidden=4, width=32)
    evaluator = prepare_evaluator(args, 1, partial(AdaptivePopulation, native=True))
    seeds, expected = evaluate_centers(args, g, evaluator)
    for task in TASKS:
        with closing(make_mujoco_vector_env(task,16,num_threads=2,max_episode_steps=1001,copy=False)) as env:
            p.pop.reset(g.expand(16,-1))
            before = p.pop.counter.clone()
            scores, ages = p.run(env, g.expand(16,-1), seeds, [1000]*5)
            assert p.pop.stats[:,0].std()>0
            np.testing.assert_array_equal((p.pop.counter-before).cpu().numpy(), (ages.sum(0)+5)*2**24)
            if task==TASKS[0]:
                np.testing.assert_allclose(scores,expected[:,0],atol=.001)
            else:
                assert (ages<1000).any()


def test_resume_reproduces_next_adam_update_and_random_streams(tmp_path):
    from types import SimpleNamespace

    from cleanrl.weight_belief.evolved_writer_mixed_v49 import _restore, _save_state
    from cleanrl.weight_belief.evolved_writer_mixed_v53 import Args

    args = Args()
    torch.manual_seed(args.seed)
    rng, schedule, policy = [np.random.default_rng([1, k]) for k in (49, 34, 42)]
    pop = SimpleNamespace(rng=policy)

    def initialize():
        p = torch.randn(164, device="cuda")
        return p, torch.optim.Adam([p], lr=args.lr, maximize=True, fused=True)

    def advance(p, optimizer):
        draws = [int(g.bit_generator.random_raw()) for g in (rng, schedule, policy)]
        p.grad = torch.randn_like(p)
        optimizer.step()
        return draws

    params, opt = initialize()
    advance(params, opt)
    _save_state(tmp_path, args, 53, 1, 123, params, opt, rng, schedule, pop, np.array([2, 0]))
    expected = advance(params, opt)
    restored, new_opt = initialize()
    assert _restore(tmp_path, args, 53, restored, new_opt, rng, schedule, pop) == (1, 123, 0, [2, 0])
    assert advance(restored, new_opt) == expected
    torch.testing.assert_close(restored, params, atol=0, rtol=0)
