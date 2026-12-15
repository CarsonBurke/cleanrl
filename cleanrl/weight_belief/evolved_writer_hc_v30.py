"""Test scheduling single-step graphs to reduce latency of native assessments.

All v29 training and evaluation settings are retained.
"""
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.weight_belief import evolved_writer_hc_v29 as base


class InterleavedRollouts(FastRollouts):
    graph_steps = 1


if __name__ == "__main__":
    base.FastRollouts = InterleavedRollouts
    base.main()
