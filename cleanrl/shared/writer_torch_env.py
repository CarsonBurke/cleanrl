"""GPU-resident writer rollout using hc_newton_v1 with native initial conditions.

Only reset states and final scores cross the host boundary. The fused physics
solver is approximate, so use native MuJoCo for validation of learned policies.
"""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.standard_writer_rollouts import EPISODES, HORIZON
from cleanrl.shared.timing import PhaseTimer


class TorchRollouts:
    engine = HalfCheetahVector

    def __init__(self, model, candidates, eval_pairs, seed, dtype=torch.float32, chunk=10):
        if chunk < 1 or HORIZON % chunk:
            raise ValueError("The graph must tile the episode")
        self.model = model
        self.candidates = candidates
        self.eval_pairs = eval_pairs
        self.n = 2 * (candidates + eval_pairs)
        self.chunk = chunk
        self.rng = np.random.default_rng(seed)
        self.timer = PhaseTimer()
        self.reference = gym.make("HalfCheetah-v4")
        self.env = self.engine(self.reference.unwrapped.model, self.n, dtype=dtype, seed=seed)
        self.x = torch.zeros(self.n, 18, device="cuda")
        self.total = torch.zeros(2, self.n, device="cuda", dtype=torch.float64)
        self.rows = torch.cat((torch.arange(2).repeat_interleave(candidates),
                               torch.arange(2, 2 + 2*eval_pairs))).cuda()
        self.window = ReplayWindow()
        self.graph, = capture_steps([self._steps], optimizers=[], state_tensors=[self.x, self.total])

    def _steps(self):
        for _ in range(self.chunk):
            action = self.model.step(self.x)["action"]
            obs, reward, _, _ = self.env.step(action)
            self.total[0].add_(reward)
            self.total[1].add_(action.square().sum(1), alpha=.1)
            self.x[:, :17].copy_(obs)
            self.x[:, 17].copy_(reward)

    def _starts(self):
        shared = self.rng.integers(0, 1_000_000_000, size=2).tolist()
        held = self.rng.integers(1_000_000_000, 2_000_000_000, size=2*self.eval_pairs).tolist()
        states = []
        for seed in shared + held:
            self.reference.reset(seed=seed)
            d = self.reference.unwrapped.data
            states.append(np.concatenate((d.qpos, d.qvel, d.qacc_warmstart)))
        compact = torch.as_tensor(np.stack(states), device="cuda", dtype=self.env.state.dtype)
        self.env.state.copy_(compact.index_select(0, self.rows))
        self.env.ages.zero_()
        self.x[:, :17].copy_(self.env.state[:, 1:18])
        self.x[:, 17].zero_()

    @torch.no_grad()
    def run(self, bank, incumbent):
        self.model.reset(torch.cat((bank, bank, incumbent.expand(2*self.eval_pairs, -1))))
        results = []
        truncated = []
        for _ in range(EPISODES):
            with self.timer.span("reset", use_cuda=False):
                self._starts()
                self.model.boundary()
                self.total.zero_()
            with self.timer.span("physics_and_policy"):
                for _ in range(HORIZON // self.chunk):
                    self.window.replay(self.graph)
                # Same-step autoreset returned obs of the next body. Consume
                # the terminal observation with the preceding action/reward.
                self.x[:, :17].copy_(self.env.terminal)
                self.model.step(self.x)
                results.append(self.total.clone())
                truncated.append(self.env.truncated.clone())
        scores, self.costs = torch.stack(results, dim=1).cpu().numpy()
        if not torch.stack(truncated).all() or not np.isfinite(scores).all():
            raise RuntimeError("Invalid GPU lifetime")
        return scores

    def close(self):
        self.reference.close()
