"""Overlap independent HalfCheetah physics and self-writing GPU policies.

The seed sequence, environment order and population layout match StandardRollouts.
Deterministic v10 controllers can be compared bitwise. Stochastic controllers
draw from the same per-row distribution, but the two smaller launches allocate
Philox draws differently, so trajectories and subsequent mutation draws can
differ from the single-graph version even with the same seed.
"""

from contextlib import ExitStack
from copy import copy

import numpy as np
import torch

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.standard_writer_rollouts import EPISODES, HORIZON
from cleanrl.shared.timing import PhaseTimer


class _Group:
    """A contiguous view of a row-independent model and its private pinned buffers."""

    def __init__(self, model, n, rows):
        self.rows = rows
        # v10-v13 store all lane state in plain tensor attributes. Keep shared
        # constants (e.g. units) intact. reset/boundary mutate the original model.
        self.model = copy(model)
        for name, value in vars(model).items():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == n:
                setattr(self.model, name, value[rows])
        size = rows.stop - rows.start
        self.host = torch.zeros((size, 18), pin_memory=True)
        self.inputs = torch.zeros_like(self.host, device="cuda")
        self.output = torch.empty((size, 6), pin_memory=True)
        self.x = self.host.numpy()
        self.actions = self.output.numpy()
        self.ready = torch.cuda.Event()

    @torch.no_grad()
    def control(self):
        self.inputs.copy_(self.host, non_blocking=True)
        self.output.copy_(self.model.step(self.inputs)["action"], non_blocking=True)

    def launch(self):
        self.graph.replay()
        self.ready.record()


class OverlapRollouts:
    """Two GPU graphs in lane order, one native physics call active at a time.

    Use CLEANRL_ENV_SPIN=0 so the inactive native pool parks immediately.
    Rollout timing counts exposed host launch and wait time. GPU work hidden
    under physics already contributes to the env span.
    """

    def __init__(self, model, candidates, eval_pairs, env_threads, seed):
        if min(candidates, eval_pairs, env_threads) < 1:
            raise ValueError("Candidate, evaluation pair and thread counts must be positive")
        self.model = model
        self.candidates = candidates
        self.eval_pairs = eval_pairs
        self.n = 2 * (candidates + eval_pairs)
        self.rng = np.random.default_rng(seed)
        self.timer = PhaseTimer()
        half = self.n // 2
        self.groups = (_Group(model, self.n, slice(0, half)), _Group(model, self.n, slice(half, self.n)))
        graphs = capture_steps(
            [g.control for g in self.groups], optimizers=[], state_tensors=[g.inputs for g in self.groups]
        )
        with ExitStack() as resources:
            for group, graph in zip(self.groups, graphs, strict=True):
                group.graph = graph
                group.env = make_mujoco_vector_env(
                    "HalfCheetah-v4", half, num_threads=env_threads, max_episode_steps=HORIZON + 1, copy=False
                )
                resources.callback(group.env.close)
                group.advance = make_rollout_step(group.env)
            self._resources = resources.pop_all()

    @torch.no_grad()
    def run(self, bank, incumbent):
        if len(bank) != self.candidates:
            raise ValueError("Bank size must match the captured candidate count")
        self.model.reset(torch.cat((bank, bank, incumbent.expand(2 * self.eval_pairs, -1))))
        scores = np.zeros((EPISODES, self.n), dtype=np.float64)
        self.costs = np.zeros_like(scores)
        for episode in range(EPISODES):
            shared = self.rng.integers(0, 1_000_000_000, size=2).repeat(self.candidates).tolist()
            held = self.rng.integers(1_000_000_000, 2_000_000_000, size=2 * self.eval_pairs).tolist()
            seeds = shared + held
            self.model.boundary()
            with self.timer.span("env", use_cuda=False):
                for g in self.groups:
                    obs, _ = g.env.reset(seed=seeds[g.rows])
                    g.x[:, :17] = obs
                    g.x[:, 17] = 0
            with self.timer.span("rollout", use_cuda=False):
                for g in self.groups:
                    g.launch()

            for _ in range(HORIZON):
                for g in self.groups:
                    # Only wait for this group's action. Its peer can execute
                    # during advance(), which consumes a distinct host buffer.
                    with self.timer.span("rollout", use_cuda=False):
                        g.ready.synchronize()
                        if not np.isfinite(g.actions).all():
                            raise FloatingPointError("Nonfinite control")
                    with self.timer.span("env", use_cuda=False):
                        obs, raw, term, trunc, _ = g.advance(g.actions)
                        if term.any() or trunc.any():
                            raise RuntimeError("Unexpected reset inside a writer lifetime")
                        self.costs[episode, g.rows] += 0.1 * np.square(g.actions).sum(1).astype(np.float64)
                        scores[episode, g.rows] += raw
                        g.x[:, :17] = obs
                        g.x[:, 17] = raw
                    # At the final step consume the terminal reward without
                    # advancing physics. Both graphs share one ordered stream.
                    with self.timer.span("rollout", use_cuda=False):
                        g.launch()
            with self.timer.span("rollout", use_cuda=False):
                self.groups[-1].ready.synchronize()
        return scores

    def close(self):
        self._resources.close()
