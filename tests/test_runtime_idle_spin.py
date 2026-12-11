"""idle_spinning_gpu_runtime_threads: parks only ROCr's busy-polling thread, and the GPU keeps working."""

import os
import threading

import pytest
import torch

from cleanrl.shared import runtime


def test_noop_off_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    assert runtime.idle_spinning_gpu_runtime_threads(window_s=0.01, samples=2) == []


@pytest.mark.cuda
@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="ROCm GPU required")
def test_parks_the_spinner_only_and_gpu_still_works():
    x = torch.ones(1024, device="cuda")
    torch.cuda.synchronize()
    stop = threading.Event()
    sleeper = threading.Thread(target=stop.wait, daemon=True)  # idle thread: must not be moved
    sleeper.start()
    caller_policy = os.sched_getscheduler(0)
    try:
        moved = runtime.idle_spinning_gpu_runtime_threads(cpu=0)
        if not moved:  # ROCr spins only in some runtime states (seen after Triton-heavy work)
            pytest.skip("no ROCr thread spinning in this process state")
        assert sleeper.native_id not in moved and threading.get_native_id() not in moved
        for tid in moved:
            assert os.sched_getscheduler(tid) == os.SCHED_IDLE
            assert os.sched_getaffinity(tid) == {0}
        assert os.sched_getscheduler(0) == caller_policy
        assert os.sched_getscheduler(sleeper.native_id) != os.SCHED_IDLE
        assert (x * 2).sum().item() == 2048.0
    finally:
        stop.set()
