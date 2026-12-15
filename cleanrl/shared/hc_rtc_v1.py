"""Compile self-contained HalfCheetah kernels with the runtime shipped with PyTorch.

The compiled module must outlive every graph capturing the launch. Keep one
module per specialization and device for the lifetime of the process.
"""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch


def _library(name: str) -> ct.CDLL:
    # ROCm wheels bundle the compiler in torch/lib. CUDA wheels install it
    # separately under nvidia/cuda_nvrtc (CUDA 12) or nvidia/cu13 (CUDA 13).
    package = Path(torch.__file__).parent
    for directory in (
        package / "lib",
        package.parent / "nvidia/cuda_nvrtc/lib",
        package.parent / "nvidia/cu13/lib",
    ):
        for path in sorted(directory.glob(f"lib{name}.so*")):
            return ct.CDLL(str(path))
    return ct.CDLL(f"lib{name}.so")


def _check(status, function):
    if status:
        raise RuntimeError(f"{function.__name__} failed with status {status}")


def _compile(source: str, name: str, props):
    hip = torch.version.hip is not None
    prefix = "hiprtc" if hip else "nvrtc"
    library = _library(prefix)
    if hip:
        arch = props.gcnArchName.split(":")[0]
        flags = [f"--offload-arch={arch}", "-O3"]
    else:
        flags = [f"--gpu-architecture=compute_{props.major}{props.minor}"]
    options = (ct.c_char_p * len(flags))(*(flag.encode() for flag in flags))
    program = ct.c_void_p()

    def call(operation, *args):
        fn = getattr(library, prefix + operation)
        _check(fn(*args), fn)

    def read(kind):
        size = ct.c_size_t()
        call("Get" + kind + "Size", program, ct.byref(size))
        data = ct.create_string_buffer(size.value)
        call("Get" + kind, program, data)
        return data

    call(
        "CreateProgram",
        ct.byref(program),
        source.encode(),
        (name + ".cu").encode(),
        0,
        None,
        None,
    )
    try:
        try:
            call("CompileProgram", program, len(flags), options)
        except RuntimeError as exc:
            log = read("ProgramLog").value.decode(errors="replace")
            raise RuntimeError(f"{exc}\n{log}") from exc
        return read("Code" if hip else "PTX")
    finally:
        call("DestroyProgram", ct.byref(program))


def compile_kernel(source: str, name: str):
    """Compile an extern "C" GPU kernel taking int n followed by device pointers."""
    return _kernel(source, name, torch.cuda.current_device())


@cache
def _kernel(source: str, name: str, device: int):
    code = _compile(source, name, torch.cuda.get_device_properties(device))
    # Ensure a primary context exists before loading the module via the driver.
    torch.empty(1, device=f"cuda:{device}")
    if torch.version.hip is not None:
        driver = _library("amdhip64")
        load, get, launch = (
            driver.hipModuleLoadData,
            driver.hipModuleGetFunction,
            driver.hipModuleLaunchKernel,
        )
    else:
        driver = ct.CDLL("libcuda.so.1")
        load, get, launch = (
            driver.cuModuleLoadData,
            driver.cuModuleGetFunction,
            driver.cuLaunchKernel,
        )
    module, function = ct.c_void_p(), ct.c_void_p()
    _check(load(ct.byref(module), code), load)
    _check(get(ct.byref(function), module, name.encode()), get)

    def run(n: int, *tensors: torch.Tensor, block_size: int = 64) -> None:
        if not 1 <= block_size <= 1024:
            raise ValueError("Invalid block size")
        if not 0 < n < 2**31:
            raise ValueError("Kernel batch size must be a positive int32")
        if torch.cuda.current_device() != device or any(
            not t.is_cuda or t.device.index != device or not t.is_contiguous()
            for t in tensors
        ):
            raise ValueError(
                f"Expected contiguous arguments on the active GPU cuda:{device}"
            )
        # Each argument is passed by address, including the tensor pointers.
        args = [ct.c_int(n), *(ct.c_void_p(t.data_ptr()) for t in tensors)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        _check(
            launch(function, (n + block_size - 1) // block_size, 1, 1, block_size, 1, 1, 0, stream, params, None),
            launch,
        )

    return run
