"""Process-level performance defaults for single-file GPU trainers.

STANDARD: every new training version MUST call :func:`configure_runtime`
before building networks. Thread-pool sizing (``OMP_NUM_THREADS=1``,
``MKL_NUM_THREADS=1``) is NOT set here: those variables only take effect when
exported before the process starts, so pass them via ``mlq --env`` (see the
submit template in CLAUDE.md). What this module does set takes effect
post-import and is therefore safe to centralize:
- FP32 matmul precision ``"high"`` and TF32 for CUDA matmuls/cuDNN. These are
  DEFAULTS, not the production setting: the plasticity and 32xlr families all
  call ``configure_runtime(matmul_precision="highest", allow_tf32=False)`` and
  therefore run with TF32 OFF, for fidelity. Only the iterthink/d3bucket
  family and the benchmark scripts take the TF32 defaults;
- ``torch.set_num_threads(1)``: these trainers run all math on CUDA, so CPU
  intra-op parallelism is pure oversubscription overhead on tiny ops.
"""

import os
from pathlib import Path

import torch


def configure_compile_cache():
    """Keep reusable compiler artifacts on disk, respecting explicit locations."""
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(root / "torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / "triton"))
    # Compiler workers are independent of Torch intra-op threads. Bound cold
    # compilation memory when several trainers start together; explicit queue
    # configuration still wins. Set config too if another import loaded it.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    from torch._inductor import config

    config.compile_threads = int(os.environ["TORCHINDUCTOR_COMPILE_THREADS"])


def configure_runtime(
    *,
    cudnn_deterministic=True,
    matmul_precision="high",
    allow_tf32=True,
    cpu_threads=1,
):
    configure_compile_cache()
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.set_float32_matmul_precision(matmul_precision)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)


def _kfd_descriptors():
    fds = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == "/dev/kfd":
                fds.add(int(fd))
        except OSError:
            continue
    return fds


def _thread_cpu_ticks(tid):
    with open(f"/proc/self/task/{tid}/stat") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def idle_spinning_gpu_runtime_threads(window_s=0.2, samples=40, cpu=None, pin=True):
    """Park ROCr's busy-polling event thread: ``SCHED_IDLE`` on one CPU; returns the TIDs moved.

    On this box (ROCm 7.2's bundled ROCr, Linux 7.3) the HSA async-events
    thread (``rocr::core::Runtime::AsyncEventsLoop``) calls the blocking KFD
    wait (``hsaKmtWaitOnMultipleEvents``, 4 events, ~infinite timeout) in a
    loop whose ioctl returns immediately, so every process that touches the GPU
    burns one full core from initialization to exit, idle or not. No ROCr
    variable changes it (interrupts off adds a second poller; the wait-any
    debug flag aborts). Six trainers waste six cores of sixteen and contend
    with the physics threads for SMT siblings.

    ``SCHED_IDLE`` keeps the thread's behavior but lets it run only on
    otherwise idle CPU time, and pinning it to one CPU (default: the highest in
    this process's affinity set, shared by every trainer) stops it from
    occupying the SMT sibling of a physics thread on an idle-looking core
    (``pin=False`` leaves the affinity alone). The thread IS on the GPU
    completion path: with six trainers parked on one shared CPU the update
    phase slowed 44 -> 167 ms/iteration (sepclip fast v2), so do not pin many
    processes to one CPU. The
    thread is identified by behavior: while the caller sleeps, it is the thread
    that stays on-CPU (its KFD wait never blocks). Call it from the main thread
    while no other work of the process is running, e.g. right after building
    the model. No-op off ROCm or Linux, or before the GPU runtime is initialized.
    """
    import threading
    import time

    if getattr(torch.version, "hip", None) is None or not os.path.isdir("/proc/self/task"):
        return []
    kfd = _kfd_descriptors()
    if not kfd:
        return []
    caller = threading.get_native_id()
    before = {}
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != caller:
            try:
                before[int(tid)] = _thread_cpu_ticks(tid)
            except OSError:
                continue
    on_cpu = dict.fromkeys(before, 0)
    start = time.perf_counter()
    for _ in range(samples):
        for tid in before:
            try:
                with open(f"/proc/self/task/{tid}/syscall") as syscall:
                    state = syscall.read().split()
            except OSError:
                continue
            # The spinner's KFD wait returns at once, so it is almost always
            # on-CPU ("running") or inside that ioctl (x86-64 syscall 16 on /dev/kfd).
            if state[:1] == ["running"] or (state[:1] == ["16"] and len(state) > 1 and int(state[1], 16) in kfd):
                on_cpu[tid] += 1
        time.sleep(window_s / samples)
    elapsed_ticks = (time.perf_counter() - start) * os.sysconf("SC_CLK_TCK")
    target = max(os.sched_getaffinity(0)) if cpu is None else int(cpu)
    moved = []
    for tid, ticks in before.items():
        try:
            busy = _thread_cpu_ticks(tid) - ticks
        except OSError:
            continue
        # The caller sleeps throughout, so nothing else of ours should be busy.
        if on_cpu[tid] >= 0.75 * samples and busy >= 0.8 * elapsed_ticks:
            os.sched_setscheduler(tid, os.SCHED_IDLE, os.sched_param(0))
            if pin:
                os.sched_setaffinity(tid, {target})
            moved.append(tid)
    return moved
