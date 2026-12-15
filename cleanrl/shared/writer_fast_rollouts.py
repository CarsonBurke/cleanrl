"""Small-batch GPU physics and one bounded, independent evaluation stream."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.writer_native_eval import evaluate_centers, log_native, prepare_evaluator
from cleanrl.shared.writer_progress import log_progress
from cleanrl.shared.writer_short_rollouts import ShortRollouts


class LocalNewton(HalfCheetahVector):
    # Two bodies per workgroup reduce divergent Newton iterations. Each needs
    # 54 independent constraint rows. Bind launch width before the first reset.
    local_rows = 2


class FastRollouts(ShortRollouts):
    engine = LocalNewton


class NativeQueue:
    """Overlap one batch of native assessments with the next training block.

    Graph construction and all RNG operations stay on the training thread.
    The worker has its own population, stream and simulator. Only the main
    thread writes TensorBoard and publishes completed assessments.
    """

    def __init__(self, args, log, population=None):
        self.population = population
        self.args = args
        self.log = log
        self.stream = torch.cuda.Stream(priority=-1)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.steps = []
        self.completed = []
        self.cache = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                self.finish()
        finally:
            self.pool.shutdown()

    def poll(self):
        if self.future is not None and self.future.done():
            self.finish()

    def _evaluate(self, bank, evaluator):
        with torch.cuda.stream(self.stream):
            return evaluate_centers(self.args, bank, evaluator)

    def submit(self, bank):
        self.finish()
        k = len(bank)
        if k not in self.cache:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                if self.population is None:
                    self.cache[k] = prepare_evaluator(self.args, k)
                else:
                    self.cache[k] = prepare_evaluator(self.args, k, self.population)
        self.stream.wait_stream(torch.cuda.current_stream())
        bank.record_stream(self.stream)
        self.future = self.pool.submit(self._evaluate, bank, self.cache[k])

    def finish(self):
        if self.future is None:
            return
        starts, returns = self.future.result()
        self.future = None
        start = sum(batch.shape[1] for batch in self.completed)
        points = self.steps[start:start + returns.shape[1]]
        for point, rows in zip(points, returns.transpose(1, 0, 2), strict=True):
            log_progress(self.log, point, rows, native=True)
        log_native(self.log, points, returns)
        self.completed.append(returns)
        np.savez(Path(self.log.log_dir) / "native_episodes.npz", starts=starts,
                 steps=self.steps[:start + len(points)], returns=np.concatenate(self.completed, axis=1))
