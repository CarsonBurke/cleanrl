"""GEMM shape microbenchmark for the qsd v7/v8 actor (ROCm): TFLOP/s per shape and layout."""
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
dev = "cuda"

def bench(label, fn, flops, reps=50):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps): fn()
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / reps
    print(f"{label:60s} {ms*1e3:9.1f} us  {flops/ms/1e9:7.2f} TFLOP/s", flush=True)

K = 8
for R in (1024, 4096, 16384):
    x = torch.randn(K, R, 768, device=dev); w = torch.randn(K, 256, 768, device=dev); b = torch.randn(K, 1, 256, device=dev)
    wt = w.mT.contiguous()
    bench(f"baddbmm K={K} R={R} 768->256 w.mT (v7 layout)", lambda: torch.baddbmm(b, x, w.mT), 2*K*R*768*256)
    bench(f"baddbmm K={K} R={R} 768->256 contiguous wT", lambda: torch.baddbmm(b, x, wt), 2*K*R*768*256)
    xs = x[0]
    bench(f"mm R={R*K} 768->256 single", lambda: xs.repeat(K,1) @ wt[0], 2*K*R*768*256)
    xh, wh = x.half(), wt.half()
    bench(f"bmm fp16 K={K} R={R}", lambda: torch.bmm(xh, wh), 2*K*R*768*256)
# split-K weight gradient: (R x 64)^T (R x 320)
for R in (16384, 32768):
    a = torch.randn(R, 64, device=dev); c = torch.randn(R, 320, device=dev)
    bench(f"wgrad mm a.T@c R={R}", lambda: a.T @ c, 2*R*64*320)
    for C in (16, 32, 64):
        bench(f"wgrad bmm split C={C} R={R}", lambda: torch.bmm(a.view(C, -1, 64).transpose(1, 2), c.view(C, -1, 320)).sum(0), 2*R*64*320)
    bench(f"fwd mm c@W R={R} 320->64", lambda: c @ torch.randn(320, 64, device=dev), 2*R*64*320)
    a64 = torch.randn(R, 6, device=dev, dtype=torch.float64)
    bench(f"fp64 elementwise R={R}x6 mul-add x10", lambda: [a64 * a64 + a64 for _ in range(10)], R*6*20)
