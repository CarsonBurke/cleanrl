"""Single-call host mirror of the SepClip residual actor, preserving control numerics."""

import ctypes as ct

import numpy as np

from cleanrl.shared.host_graph import HostGraphActor, _kernel_library, make_host_mirror


class ResidualHostMirror:
    """Return reusable logits. Refresh after every optimizer update."""

    def __init__(self, actor, num_envs):
        self.first = make_host_mirror(actor.first, num_envs)
        self.second = make_host_mirror(actor.second, num_envs)
        self.head = make_host_mirror(actor.head, num_envs)
        stages = (self.first, self.second, self.head)
        if not all(isinstance(stage, HostGraphActor) for stage in stages):
            raise TypeError("SepClip requires fused host graphs for all three stages")
        widths = (
            self.first.out_features,
            self.second.in_features,
            self.second.out_features,
            self.head.in_features,
        )
        if widths != (64, 64, 64, 64) or actor.readout_gain.shape != (
            self.head.out_features,
        ):
            raise ValueError(
                "Expected two 64-wide residual stages and one gain per output"
            )

        self.actor = actor
        self._shape = (num_envs, self.first.in_features)
        self._scaled = np.empty((num_envs, 64), dtype=np.float32)
        self.readout_gain = (
            actor.readout_gain.detach().cpu().numpy().astype(np.float32, copy=True)
        )
        self._forward = _kernel_library().cleanrl_sepclip_forward
        self._forward.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.c_int]
        self._forward.restype = None
        # Keep the graphs, scratch and gain alive. Only the input changes per step.
        self._args = (
            *(stage._graph_address for stage in stages),
            self._scaled.ctypes.data,
            self.readout_gain.ctypes.data,
            num_envs,
            self.head.out_features,
        )

    def refresh(self):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.actor.readout_gain.detach().cpu().numpy())

    def __call__(self, observations):
        if (
            observations.shape != self._shape
            or observations.dtype != np.float32
            or not observations.flags.c_contiguous
        ):
            raise ValueError(
                f"Expected contiguous float32 input of shape {self._shape}"
            )
        self._forward(observations.ctypes.data, *self._args)
        return self.head._logits
