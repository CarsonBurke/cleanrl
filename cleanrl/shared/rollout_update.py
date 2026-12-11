"""Stage one rollout for repeated fixed-shape optimizer steps on the GPU."""

import torch

from cleanrl.shared.cuda_update import CudaGraphUpdate
from cleanrl.shared.rollout_graph import graph_compile


class RolloutUpdate:
    """Capture an editable autograd loss over named, row-aligned rollout fields.

    Compile only the loss. Keeping index gathers outside the compiled region
    preserves the control's reduction order. Copy the whole batch once per
    iteration, then change only the permutation indices between minibatches.
    All outputs and gradient norms are reused on the next replay.
    """

    def __init__(
        self, loss, optimizer, examples, minibatch_size, *, modules, clip_groups, max_grad_norm, post_step=None
    ):
        if not examples or any(t.ndim == 0 or t.requires_grad or not t.is_cuda for t in examples.values()):
            raise ValueError("Expected detached CUDA batch fields")
        first = next(iter(examples.values()))
        if any(t.device != first.device or len(t) != len(first) for t in examples.values()):
            raise ValueError("Rollout fields must share device and row count")
        if not 0 < minibatch_size <= len(first) or len(first) % minibatch_size:
            raise ValueError("Capture requires equal, nonempty minibatches")
        buffers = {name: tensor.contiguous().clone() for name, tensor in examples.items()}
        compiled = graph_compile(loss)

        def minibatch(indices):
            return compiled(**{name: tensor[indices] for name, tensor in buffers.items()})

        self._buffers = buffers
        self._update = CudaGraphUpdate(
            minibatch,
            optimizer,
            (torch.arange(minibatch_size, device=first.device),),
            modules=modules,
            max_grad_norm=max_grad_norm,
            clip_groups=clip_groups,
            post_step=post_step,
            compile_loss=False,
        )
        self._ready = True

    def stage(self, **fields):
        """Require every captured field on each iteration, without broadcasting."""
        self._update.check_stream()
        self._ready = False
        if fields.keys() != self._buffers.keys():
            raise ValueError(f"Expected rollout fields {tuple(self._buffers)}")
        for name, target in self._buffers.items():
            source = fields[name]
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
                or source.requires_grad
            ):
                raise ValueError(f"Incompatible rollout field {name}")
            target.copy_(source)
        self._ready = True

    def set_learning_rate(self, value):
        self._update.set_learning_rate(value)

    def __call__(self, indices):
        if not self._ready:
            raise RuntimeError("Stage a complete rollout before replay")
        _, metrics = self._update(indices)
        return metrics, self._update.grad_norms
