"""Short GPU lifetimes. An explicit boundary precedes the simulator time limit."""
import numpy as np
import torch

from cleanrl.shared.writer_torch_env import EPISODES, TorchRollouts

HORIZON = 64


class ShortRollouts(TorchRollouts):
    graph_steps = 8

    def __init__(self, model, candidates, eval_pairs, seed, dtype=torch.float32):
        super().__init__(model, candidates, eval_pairs, seed, dtype, chunk=self.graph_steps)
        self.starts = torch.empty(EPISODES, 2 + 2 * eval_pairs, 27, dtype=dtype, pin_memory=True)

    def _initial_states(self):
        # Stage all independent native resets once. Preserve the v14 seed
        # schedule and broadcast the two training starts across candidates.
        states = self.starts.numpy()
        d = self.reference.unwrapped.data
        for episode in states:
            shared = self.rng.integers(0, 1_000_000_000, size=2).tolist()
            held = self.rng.integers(1_000_000_000, 2_000_000_000, size=2*self.eval_pairs).tolist()
            for state, seed in zip(episode, shared + held, strict=True):
                self.reference.reset(seed=seed)
                state[:9], state[9:18], state[18:] = d.qpos, d.qvel, d.qacc_warmstart
        return self.starts.to("cuda", non_blocking=True).index_select(1, self.rows)

    @torch.no_grad()
    def run(self, bank, incumbent):
        self.model.reset(torch.cat((bank, bank, incumbent.expand(2*self.eval_pairs, -1))))
        with self.timer.span("reset", use_cuda=False):
            starts = self._initial_states()
        results, ages = [], []
        with self.timer.span("physics_and_policy"):
            for state in starts:
                self.env.state.copy_(state)
                self.env.ages.zero_()
                self.x[:, :17].copy_(state[:, 1:18])
                self.x[:, 17].zero_()
                self.model.boundary()
                self.total.zero_()
                for _ in range(HORIZON // self.chunk):
                    self.window.replay(self.graph)
                # No autoreset at step 64. The current input already contains
                # the final observation and reward. Never read env.terminal.
                self.model.step(self.x)
                results.append(self.total.clone())
                ages.append(self.env.ages.clone())
        scores, self.costs = torch.stack(results, dim=1).cpu().numpy()
        if not (torch.stack(ages) == HORIZON).all() or not np.isfinite(scores).all():
            raise RuntimeError("Invalid short lifetime")
        return scores
