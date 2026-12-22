"""Generate kernel variants (source rewrites) of the speed_v1 critic/encoder kernels for the sweep harness.

pipe: every `tl.static_range(0, N)` becomes `tl.range(0, N)` so the K loops are software-pipelined at the
launch-level num_stages (unrolled static loops are not pipelined by Triton).
"""
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 as v4  # noqa: E402

NAMES = ("_sample_block_tree_kernel", "_ens_critic_fwd_fused_kernel", "_critic_bwd_dx_fused_kernel",
         "_critic_dw_adam_fused_kernel", "_enc_zs_fwd_fused_kernel", "_enc_zsa_fwd_fused_kernel",
         "_enc_bwd_dx_fused_kernel", "_enc_dw_adam_fused_kernel")


CHAIN = ("_ens_critic_fwd_fused_kernel", "_critic_bwd_dx_fused_kernel", "_enc_zs_fwd_fused_kernel",
         "_enc_zsa_fwd_fused_kernel", "_enc_bwd_dx_fused_kernel")


def generate(mod, variant: str, out: Path):
    parts = ["import triton\nimport triton.language as tl\n",
             f"from {mod.__name__} import _adam_inline\n" if hasattr(mod, "_adam_inline") else ""]
    for n in NAMES:
        src = inspect.getsource(getattr(mod, n).fn)
        src = src.replace("@triton.jit\n@triton.jit\n", "@triton.jit\n")
        if not src.lstrip().startswith("@triton.jit"):
            src = "@triton.jit\n" + src
        if variant == "pipe" or variant.startswith("kc"):
            src = src.replace("tl.static_range(0, ", "tl.range(0, ")
        if variant.startswith("kc") and n in CHAIN:
            kc = int(variant[2:])
            src = (src.replace("r64 = tl.arange(0, 64)", f"r64 = tl.arange(0, {kc})")
                   .replace("k * 64", f"k * {kc}")
                   .replace("tl.range(0, 4)", f"tl.range(0, {256 // kc})")
                   .replace("tl.range(0, 8)", f"tl.range(0, {512 // kc})"))
        parts.append("\n\n" + src)
    out.write_text("".join(parts))


if __name__ == "__main__":
    import importlib
    mod = importlib.import_module(sys.argv[1])
    generate(mod, sys.argv[2], Path(sys.argv[3]))
