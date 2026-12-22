"""Microbenchmarks: v7 vs speed_v1 priority kernel (row-parallel configs) and fp64 Beta KL evaluation."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 as fast  # noqa: E402
import cleanrl.ppo_continuous_action_qsd_fast_ens_v7 as v7  # noqa: E402
from cleanrl.shared.rollout_graph import graph_compile  # noqa: E402

dev = torch.device("cuda")


def timeit(fn, reps=200, inner=10):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / inner)
    ts.sort()
    return ts[len(ts) // 2]


cap, B, K = 65536, 256, 8
g = torch.Generator(device=dev).manual_seed(0)
raw = torch.rand(cap, device=dev, generator=g) + 1
rec = torch.rand(cap, device=dev, generator=g)
eff = raw * rec
bsum = eff.view(-1, 256).sum(1)
idx = torch.randint(0, cap, (B,), device=dev, generator=g)
td = torch.rand(B, K, device=dev, generator=g)
tgt = torch.randn(B, device=dev, generator=g)
rmin, rmax, tdms = torch.zeros((), device=dev), torch.zeros((), device=dev), torch.zeros((), device=dev)
common = (idx, td, tgt, raw.view(torch.int32), eff.view(torch.int32), rec, bsum, rmin, rmax, tdms, 1.0, 0.4, 0.01)
print(f"priority v7 single-CTA: {timeit(lambda: v7._ens_update_priorities_kernel[(1,)](*common, B=B, NH=K, NHP=K)):.1f} us")
for rows in (4, 8, 16, 32):
    for warps in (1, 2, 4):
        t = timeit(lambda: fast._ens_update_priorities_kernel[(B // rows,)](*common, B=B, NH=K, NHP=K, ROWS=rows, num_warps=warps))
        print(f"priority rows={rows:2d} warps={warps}: {t:.1f} us")

N, D = 16384, 6
a64 = 0.5 + 6 * torch.rand(N, D, device=dev, dtype=torch.float64)
b64 = 0.5 + 6 * torch.rand(N, D, device=dev, dtype=torch.float64)
refs = (a64, b64, torch.lgamma(a64) + torch.lgamma(b64) - torch.lgamma(a64 + b64),
        torch.digamma(a64) - torch.digamma(a64 + b64), torch.digamma(b64) - torch.digamma(a64 + b64))
logits = torch.randn(N, 2 * D, device=dev)


def v7_kl(lg):
    alpha, beta = (1.0 + torch.nn.functional.softplus(lg)).chunk(2, -1)
    a, b = alpha.double(), beta.double()
    log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
    return (log_norm - refs[2] + (refs[0] - a) * refs[3] + (refs[1] - b) * refs[4]).sum(-1).mean()


comp = graph_compile(v7_kl)
shapes = graph_compile(lambda lg: (1.0 + torch.nn.functional.softplus(lg)).chunk(2, -1))
partials = torch.empty(N // fast.KL_BLOCK_ROWS, device=dev, dtype=torch.float64)
print(f"KL v7 eager:    {timeit(lambda: v7_kl(logits), 50, 2):.1f} us")
print(f"KL v7 compiled: {timeit(lambda: comp(logits), 20, 2):.1f} us")
print(f"KL fast:        {timeit(lambda: fast.beta_kl_mean(*shapes(logits), *refs, partials), 50, 5):.1f} us")
print("values", comp(logits).item(), fast.beta_kl_mean(*shapes(logits), *refs, partials).item())
