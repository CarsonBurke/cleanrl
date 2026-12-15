"""Batched five-episode writer lifetimes with paired HalfCheetah directions."""

import numpy as np
import torch

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.timing import PhaseTimer


EPISODES = 5
HORIZON = 1000


class WriterRollouts:
    """Keep one synchronous control batch on the GPU and one native physics pool.

    The model owns graph-stable recurrent buffers. reset(genomes) initializes
    them all, and boundary() clears only episode-local state. The first reset
    discards all state touched by graph warmup before any score is collected.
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
        self.signs = np.concatenate((np.repeat([1., -1.], candidates), np.repeat([1., -1.], eval_pairs)))

        # Stage observations and rewards directly into the pinned graph input.
        # The pinned output doubles as the native float32 action buffer.
        self._host = torch.zeros((self.n, 18), pin_memory=True)
        self._input = torch.zeros_like(self._host, device="cuda")
        self._output = torch.empty((self.n, 6), pin_memory=True)
        self._x = self._host.numpy()
        self._actions = self._output.numpy()
        self._ready = torch.cuda.Event()
        self.graph, = capture_steps([self._control], optimizers=[], state_tensors=[self._input])

        # Exactly 1,000 physics steps. Postpone Gym's automatic reset so the
        # final observation comes directly from the native step. The next
        # explicit seeded reset supplies the new episode's initial conditions.
        self.env = make_mujoco_vector_env(
            "HalfCheetah-v4", self.n, num_threads=env_threads, max_episode_steps=HORIZON + 1, copy=False,
        )
        self.advance = make_rollout_step(self.env)

    @torch.no_grad()
    def _control(self):
        self._input.copy_(self._host, non_blocking=True)
        action = self.model.step(self._input)["action"]
        self._output.copy_(action, non_blocking=True)

    def _act(self):
        self.graph.replay()
        self._ready.record()
        self._ready.synchronize()
        return self._actions

    @torch.no_grad()
    def run(self, bank, incumbent):
        """Return raw signed scores in [episode, +bank, -bank, +held, -held] order."""
        if len(bank) != self.candidates:
            raise ValueError("Bank size must match the captured candidate count")
        self.model.reset(torch.cat((bank, bank, incumbent.expand(2 * self.eval_pairs, -1))))
        scores = np.zeros((EPISODES, self.n), dtype=np.float64)
        x = self._x
        for score in scores:
            shared = int(self.rng.integers(0, 1_000_000_000))
            held = self.rng.integers(1_000_000_000, 2_000_000_000, size=self.eval_pairs).tolist()
            with self.timer.span("env", use_cuda=False):
                obs, _ = self.env.reset(seed=[shared] * (2 * self.candidates) + held * 2)
                x[:, :17] = obs
                x[:, 17] = 0
            self.model.boundary()
            for _ in range(HORIZON):
                with self.timer.span("rollout", use_cuda=False):
                    action = self._act()
                    if not np.isfinite(action).all():
                        raise FloatingPointError("Nonfinite control")
                with self.timer.span("env", use_cuda=False):
                    obs, raw, term, trunc, _ = self.advance(action)
                    if term.any() or trunc.any():
                        raise RuntimeError("Unexpected reset inside a writer lifetime")
                    # Preserve v10's float32 control sum and float64 signed score.
                    cost = 0.1 * np.square(action).sum(1).astype(np.float64)
                    reward = self.signs * (raw + cost) - cost
                    score += reward
                    x[:, :17] = obs
                    x[:, 17] = reward
            with self.timer.span("rollout", use_cuda=False):
                self._act()  # Consume the final transition, including on episode five.
        return scores

    def close(self):
        self.env.close()
