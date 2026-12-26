"""Kernel time of the critic's big layers written in different ways (K = 8 arms, 16 critics, TF32). usage (through mlq, alone): python benchmarks/td7_fast/gemms.py"""
import json, sys
import torch
from torch.profiler import ProfilerActivity, profile
sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
R = lambda *s: torch.randn(*s, device="cuda")
K, n = 8, 256
cases = {}
def case(name, *pairs):
    cases[name] = pairs
T = lambda x: x.transpose(1, 2)
case("256^3 x8", (R(8, n, 256), R(8, 256, 256)))
case("256^3 x16", (R(16, n, 256), R(16, 256, 256)))
case("256^3 2 x8", *[(R(8, n, 256), R(8, 256, 256))] * 2)
case("shared in, 512 out x8", (R(8, n, 256), R(8, 256, 512)))
case("q1 forward as is: 786 x16", (R(16, n, 786), R(16, 786, 256)))
case("q1 forward padded 792", (R(16, n, 792), R(16, 792, 256)))
case("q1 forward split: 256 x16 + 530->512 x8", (R(16, n, 256), R(16, 256, 256)), (R(8, n, 530), R(8, 530, 512)))
case("q1 forward split padded 536", (R(16, n, 256), R(16, 256, 256)), (R(8, n, 536), R(8, 536, 512)))
case("q1 weight grad as is", (T(R(16, n, 786)), R(16, n, 256)))
case("q1 weight grad split", (T(R(16, n, 256)), R(16, n, 256)), (T(R(8, n, 530)), R(8, n, 512)))
case("q1 weight grad split padded", (T(R(16, n, 256)), R(16, n, 256)), (T(R(8, n, 536)), R(8, n, 512)))
case("q1 input grad as is", (R(16, n, 256), T(R(16, 786, 256))))
case("q1 input grad, h only", (R(16, n, 256), T(R(16, 256, 256))))
case("q1 input grad, zsa of both twins", (R(8, n, 512), T(R(8, 256, 512))))
case("43 in", (R(8, n, 43), R(8, 43, 256)))
case("48 in", (R(8, n, 48), R(8, 48, 256)))
case("262 in", (R(8, n, 262), R(8, 262, 256)))
case("264 in", (R(8, n, 264), R(8, 264, 256)))
case("530 in", (R(8, n, 530), R(8, 530, 256)))
case("536 in", (R(8, n, 536), R(8, 536, 256)))
for k in (9, 10, 11, 12):
    case(f"256^3 x{k}", (R(k, n, 256), R(k, 256, 256)))
case("256^3 10 + 10", *[(R(10, n, 256), R(10, 256, 256))] * 2)
case("530 in, 512 out x10", (R(10, n, 530), R(10, 530, 512)))
for i in (512, 530, 532, 536, 544, 560, 576):
    case(f"{i} in, 512 out x8", (R(8, n, i), R(8, i, 512)))
case("530 in, 512 out, 2 x4", *[(R(4, n, 530), R(4, 530, 512))] * 2)
case("530 in, 256 out, 2 x8", *[(R(8, n, 530), R(8, 530, 256))] * 2)
case("536 in, 256 out, 2 x8", *[(R(8, n, 536), R(8, 536, 256))] * 2)
for i in (49, 56, 64):
    case(f"{i} in, 512 out x8", (R(8, n, i), R(8, i, 512)))
case("512 rows, 256^2 x8", (R(8, 512, 256), R(8, 256, 256)))
case("512 rows, 256^2 x16", (R(16, 512, 256), R(16, 256, 256)))
case("512 rows, 530 in, 512 out x8", (R(8, 512, 530), R(8, 530, 512)))
case("512 rows, 530 in, 512 out, halves", *[(R(8, n, 530), R(8, 530, 512))] * 2)
case("256 rows x8, twice", *[(R(8, n, 256), R(8, 256, 256))] * 4)
for name, pairs in cases.items():
    out = [torch.bmm(a, b) for a, b in pairs]
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(100):
            for (a, b), o in zip(pairs, out):
                torch.bmm(a, b, out=o)
        torch.cuda.synchronize()
    p.export_chrome_trace("/var/tmp/td7_fast/g.json")
    ev = [e for e in json.load(open("/var/tmp/td7_fast/g.json"))["traceEvents"] if e.get("cat") == "kernel"]
    flop = sum(2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2] for a, b in pairs)
    us = sum(e["dur"] for e in ev) / 100
    kinds = sorted({(e["name"].split("gemm_")[1][:22] if "gemm_" in e["name"] else e["name"][:30]) + str(e["args"]["grid"]) for e in ev})
    print(f"{name:45s} {us:6.1f} us {flop / us / 1e6:6.1f} TFLOP/s  {len(ev) / 100:.0f} kernels {kinds}", flush=True)
