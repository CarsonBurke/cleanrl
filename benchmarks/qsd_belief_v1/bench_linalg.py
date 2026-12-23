"""Cost of the belief critic's linear algebra: eigenbasis refresh vs Cholesky, and the per-step rotations."""
import time
import torch

torch.set_float32_matmul_precision("high")
D = torch.device("cuda")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())


def bench(name, fn, reps=5):
    fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ts.sort()
    print(f"{name:42s} median {1e3 * ts[len(ts) // 2]:9.3f} ms  min {1e3 * ts[0]:9.3f} ms", flush=True)


def spd(k, n):
    x = torch.randn(k, 4096, n, device=D) * torch.logspace(0, -3, n, device=D)
    return x.mT @ x / 4096


for k, n in ((8, 769), (1, 769), (8, 257), (24, 256)):
    a = spd(k, n)
    bench(f"eigh ({k},{n})", lambda: torch.linalg.eigh(a), 3)
    d = a + 1e-4 * torch.eye(n, device=D)
    bench(f"cholesky ({k},{n})", lambda: torch.linalg.cholesky_ex(d))
    bench(f"qr ({k},{n})", lambda: torch.linalg.qr(a), 3)

X, UA, Dl, UG = torch.randn(8, 256, 769, device=D), torch.randn(8, 769, 769, device=D), torch.randn(8, 256, 256, device=D), torch.randn(8, 256, 256, device=D)
W = torch.randn(8, 769, 256, device=D)
N = 100
def loop(f):
    def g():
        for _ in range(N): f()
    return g
bench("x100 X@UA", loop(lambda: torch.bmm(X, UA)))
bench("x100 D@UG", loop(lambda: torch.bmm(Dl, UG)))
bench("x100 UA@W", loop(lambda: torch.bmm(UA, W)))
bench("x100 W@UG", loop(lambda: torch.bmm(W, UG)))
bench("x100 Xt@D", loop(lambda: torch.bmm(X.mT, Dl)))
