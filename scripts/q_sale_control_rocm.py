"""Run the frozen v46 control with bounded graph submission on ROCm.

Only the returned replay handles change. Keep the original optimizer, captures,
random draws, normalization, target cadence, and checkpoint schema.
"""

import torch

from cleanrl import ppo_continuous_action_q_sale_matched_actor_precision_v46 as control
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.shared.graph_step import capture_steps


def paced_capture(*args, **kwargs):
    return [PacedGraph(graph) for graph in capture_steps(*args, **kwargs)]


if __name__ == "__main__":
    if torch.version.hip:
        control.capture_steps = paced_capture
    control.main()
