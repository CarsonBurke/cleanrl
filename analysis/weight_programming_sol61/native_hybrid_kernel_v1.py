"""Unvalidated CUDA steering for native_program_reset_v3.Program.

Importing this module neither builds an extension nor touches CUDA. Explicit
construction/build must run under mlq after authorization. The frozen source
network is evaluated unchanged; only hybrid steering is fused into one kernel.
Require action/state parity and native replay before deployment. FP32 reduction
orders, especially17-term feedback and six-term projection, remain unverified.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
from pathlib import Path
import subprocess

import torch


_POINTER_NAMES = (
    'input', 'source', 'scale', 'age', 'entry_length', 'entry_path', 'entry_tape', 'entry_gain',
    'program_path', 'program_tape', 'program_gain', 'program_opcode', 'program_transition', 'program_gradient',
    'gait_path', 'gait_tape', 'gait_gain', 'gait_matrix', 'gait_gradient', 'output',
)
_ORDERS = dict(serial_separate=0, serial_fma=1, interleaved_fma=2, split_fma=3)


class _Buffers(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in _POINTER_NAMES]


@functools.cache
def _library(device_index: int):
    """Build once explicitly, outside capture and inside a managed mlq job."""
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prepare the CUDA library before graph capture')
        major, minor = torch.cuda.get_device_capability(device_index)
    source = Path(__file__).with_suffix('.cu')
    flags = ('-O3', '-shared', '-Xcompiler=-fPIC', f'-arch=sm_{major}{minor}',
             '--cudart=shared', '--fmad=false', '--ftz=false', '--prec-div=true', '--prec-sqrt=true')
    digest = hashlib.sha256(source.read_bytes() + repr(flags).encode()).hexdigest()[:20]
    cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'cleanrl' / 'native-hybrid-v1'
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f'{digest}.so'
    if not binary.exists():
        scratch = binary.with_suffix(f'.{os.getpid()}.so')
        try:
            subprocess.run(['nvcc', *flags, str(source), '-o', str(scratch)], check=True)
            scratch.replace(binary)
        finally:
            scratch.unlink(missing_ok=True)
    library = ctypes.CDLL(str(binary))
    library.launch_hybrid.argtypes = [ctypes.POINTER(_Buffers), *([ctypes.c_int] * 7), ctypes.c_void_p]
    library.launch_hybrid.restype = ctypes.c_int
    library.hybrid_error.argtypes = [ctypes.c_int]
    library.hybrid_error.restype = ctypes.c_char_p
    return library


def prepare_library(device: torch.device | str = 'cuda'):
    """Explicit build entry point. Never call from an unqueued GPU operation."""
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('The hybrid kernel requires CUDA')
    index = torch.cuda.current_device() if device.index is None else device.index
    return _library(index)


def _tensor(value, name, shape, dtype, device):
    if (not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape)
            or value.dtype != dtype or value.device != device or not value.is_contiguous()):
        raise ValueError(f'{name} must be contiguous {dtype} on {device}, shape {tuple(shape)}')


class FusedHybridActor(torch.nn.Module):
    """Drop-in Program proxy with shared mutable entry buffers and ages.

    ``reference`` is the original Program instance. Its source is called
    unchanged on every forward, including while the controller is active.
    The returned Nx9 tensor is permanent storage overwritten by the next call.
    The wrapper and a captured graph must remain alive while using this storage.
    Do not replace or resize reference buffers after capture; in-place MPC
    updates to entry_path/tape/gain/length/age remain visible to the kernel.

    Arithmetic orders are explicit to permit later numerical parity work.
    Defaults are unverified, not deployment-ready selections. interleaved_fma
    for projection mirrors an earlier measured batch16 six-term CUDA schedule;
    that measurement does not establish this complete kernel's action parity.
    """
    def __init__(self, reference, *, library=None,
                 feedback_order='serial_fma', projection_order='interleaved_fma'):
        super().__init__()
        if feedback_order not in _ORDERS or projection_order not in _ORDERS:
            raise ValueError(f'Unknown arithmetic order; expected {tuple(_ORDERS)}')
        self.reference = reference
        self.feedback_order = _ORDERS[feedback_order]
        self.projection_order = _ORDERS[projection_order]
        device = reference.age.device
        if device.type != 'cuda':
            raise ValueError('Program state must reside on CUDA')
        self.batch = reference.age.numel()
        self.program_length = len(reference.program_path)
        self.entry_capacity = reference.entry_path.shape[1]
        self.gait_period = len(reference.gait_path)
        self.terminal_phase = int(reference.terminal_phase)
        if self.batch < 1 or self.program_length < 1 or self.entry_capacity < 1:
            raise ValueError('Nonempty fixed-size buffers required')
        if not 0 <= self.terminal_phase < self.gait_period:
            raise ValueError('Terminal phase lies outside the gait period')
        self._device = device
        self._state_tensors = self._validate_state()
        self.library = prepare_library(device) if library is None else library
        self.register_buffer('output', torch.empty((self.batch, 9), dtype=torch.float32, device=device))
        self._last_source = None
        self._last_input = None

    def __getattr__(self, name):
        # Preserve the existing actor.entry_path[...] / age[...] update API.
        try:
            return super().__getattr__(name)
        except AttributeError:
            reference = super().__getattr__('reference')
            return getattr(reference, name)

    def _validate_state(self):
        n, length, capacity, period = self.batch, self.program_length, self.entry_capacity, self.gait_period
        shapes = dict(scale=(17,), age=(n,), entry_length=(n,), entry_path=(n, capacity, 17),
                      entry_tape=(n, capacity, 6), entry_gain=(n, capacity, 6, 17),
                      program_path=(length, 17), program_tape=(length, 6), program_gain=(length, 6, 17),
                      program_opcode=(length,), program_transition=(length, 6, 6), program_gradient=(length, 6, 17),
                      gait_path=(period, 17), gait_tape=(period, 6), gait_gain=(period, 6, 17),
                      gait_matrix=(period, 6, 6), gait_gradient=(period, 6, 17))
        tensors = {}
        for name, shape in shapes.items():
            value = getattr(self.reference, name)
            dtype = torch.int64 if name in ('age', 'entry_length') else torch.float32
            _tensor(value, name, shape, dtype, self._device)
            tensors[name] = value
        return tensors

    def reset(self):
        self.reference.reset()

    @torch.no_grad()
    def forward(self, inputs):
        _tensor(inputs, 'inputs', (self.batch, 34), torch.float32, self._device)
        # This remains the same frozen Reference.forward FP32 CUDA network.
        source = self.reference.source(inputs)
        _tensor(source, 'source output', (self.batch, 9), torch.float32, self._device)
        for name, tensor in self._state_tensors.items():
            if getattr(self.reference, name) is not tensor:
                raise RuntimeError(f'Reference buffer {name} was replaced; rebuild the wrapper and graph')
        pointers = dict(input=inputs, source=source, output=self.output, **self._state_tensors)
        buffers = _Buffers(*(pointers[name].data_ptr() for name in _POINTER_NAMES))
        with torch.cuda.device(self._device):
            status = self.library.launch_hybrid(
                ctypes.byref(buffers), self.batch, self.program_length, self.entry_capacity,
                self.gait_period, self.terminal_phase, self.feedback_order, self.projection_order,
                torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError('Hybrid CUDA launch: ' + self.library.hybrid_error(status).decode())
        # Retain the most recent source/input allocation as well as all mutable
        # state. During capture the graph pool also owns these fixed addresses.
        self._last_source, self._last_input = source, inputs
        return self.output


class HybridGraph:
    """capture_factory adapter that retains the original mutable Program.

    Future queued integration, after parity approval::

        result = evaluate(program, normalization, episodes, seed,
                          on_state=acquire, capture_factory=HybridGraph)

    Existing acquire closures can keep writing ``program.entry_*`` in place.
    This constructor builds before capture and performs no online planning.
    """
    @torch.no_grad()
    def __init__(self, actor, example, **kwargs):
        from analysis.weight_programming_sol61.graph import CapturedActor
        self.actor = actor
        self.steering = FusedHybridActor(actor, **kwargs)
        self.graph = CapturedActor(self.steering, example)
        self.output = self.graph.output

    @torch.no_grad()
    def __call__(self, observations):
        return self.graph(observations)
