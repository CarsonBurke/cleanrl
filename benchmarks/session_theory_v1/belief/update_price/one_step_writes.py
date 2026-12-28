# How well does ONE untuned write a turn learn HalfCheetah's landing, against a learner that keeps every row? Stored varied lives; no simulator, nothing acts.
# Every row is forecast before it is learnt. Error is squared, over 17 outputs in spreads (1 = always forecasting the mean change).
#   kernel, all rows: the exact Matern belief's forecast (innovations of one Cholesky). kernel, one row: smallest change in the same function space that fits the row just lived; c solves (strict lower K + diagonal) c = y.
#   net, one row: 2 x 256 ELU, one gradient step of size |e|^2/|g|^2 on the row just lived (ONE_LIFE_BOUNDED_LOSS.md). half: half that step. with 63 old rows: the same step on the row and 63 drawn from the past.
# The Matern lengths and the units come from the first 10,000 and 8,000 rows, so both kernel writers have some hindsight, equally.
# Set before running, rows 5,000-10,000, both lives. Net, one row, within 2x of the kernel with all rows: one write a turn is enough to build on. Over 10x: a memory beyond the weights' last write is needed. Between: undecided. Whether 63 old rows close the gap is read the same way.
import sys, time, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime; configure_runtime()
from torch.utils.tensorboard import SummaryWriter
F = "benchmarks/session_theory_v1/belief/update_price/"; dd, dev = torch.double, "cuda"; source = open(F + "moves_matern.py").read(); exec(source[source.index("class Matern"):source.index("def ahead")], globals())
n, N, begun = 10000, 50000, time.time(); log = SummaryWriter(f"runs/HalfCheetah-v4__one_step_writes__1__{int(begun)}")
rows = torch.load("/var/tmp/oab/leak/varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")["rows"].double(); change = rows[..., 23:40] - rows[..., :17]; r, c = rows[:, :8000, :23], change[:, :8000]
X = ((rows[..., :23] - r.mean(1, keepdim=True)) / r.std(1, keepdim=True)).to(dev); Y = ((change - c.mean(1, keepdim=True)) / c.std(1, keepdim=True)).to(dev)
ulp = lambda v: 2. ** (v.abs().clamp(min=1e-30).log2().floor() - 23); CUTS = [0, 100, 300, 1000, 2000, 5000, 10000, 20000, 50000]; table = {}

for life in (0, 1):
    L = torch.load(f"/var/tmp/oab/leak/local_varied_{life}_10000.pt", weights_only=False)["laws"]; w = rows[life, :n]; e2 = ulp(w).square() / 12; sx, sy = r[life].std(0), c[life].std(0); rounding = ((e2[:, 23:40] + e2[:, :17]).mean(0) / sy ** 2 + (e2[:, :23].mean(0) / sx ** 2).sum()).tolist()
    full, one = torch.zeros(n, 17, dtype=dd, device=dev), torch.zeros(n, 17, dtype=dd, device=dev)
    for k in range(17):
        x = X[life, :n] / L[k]["lengths"].to(dev); K = Matern.apply(gap2(x, x), L[k]["index"]); y = Y[life, :n, k : k + 1]; K.diagonal().add_(rounding[k] + L[k]["jitter"])
        one[:, k] = (torch.linalg.solve_triangular(K, y, upper=False)[:, 0] * K.diagonal()); C = torch.linalg.cholesky(K); del K
        full[:, k] = torch.linalg.solve_triangular(C, y, upper=False)[:, 0] * C.diagonal(); del C
    table["kernel, all rows", life], table["kernel, one row", life] = full.square().mean(1).cpu(), one.square().mean(1).cpu(); print(f"   kernels, life {life}: {time.time() - begun:.0f} s", flush=True)

# nets: lives x writers in one batch, hand-written slopes; the one-row writers carry 63 rows of weight 0
NETS = [("net, one row", 1., 0), ("net, half step", .5, 0), ("net, with 63 old rows", 1., 1)]; G = 2 * len(NETS); B = 64; g = torch.Generator(dev).manual_seed(1); f = torch.float32
size = torch.tensor([s for _ in (0, 1) for _, s, _ in NETS], device=dev, dtype=f); old = torch.tensor([o for _ in (0, 1) for *_, o in NETS], device=dev, dtype=f); who = torch.tensor([l for l in (0, 1) for _ in NETS], device=dev); x32, y32 = X.to(f), Y.to(f)
def layer(i, o, gain):
    w = torch.randn(1, i + 1, o, generator=g, device=dev) * gain / i ** .5; w[:, -1] = 0; return w.repeat(G, 1, 1)
W = [layer(23, 256, 1.), layer(256, 256, 1.), layer(256, 17, .1)]; weight = torch.cat([torch.ones(G, 1, device=dev), old[:, None].expand(G, B - 1)], 1)[..., None]; pad = lambda h: torch.nn.functional.pad(h, (0, 1), value=1.)
@torch.compile
def write(w0, w1, w2, x, y, weight, size):
    p0 = pad(x); u0 = p0 @ w0; h0 = torch.nn.functional.elu(u0); p1 = pad(h0); u1 = p1 @ w1; h1 = torch.nn.functional.elu(u1); p2 = pad(h1); miss = p2 @ w2 - y; e = miss * weight
    d1 = (e @ w2[:, :-1].mT) * torch.where(u1 > 0, 1., h1 + 1); d0 = (d1 @ w1[:, :-1].mT) * torch.where(u0 > 0, 1., h0 + 1); g0, g1, g2 = p0.mT @ d0, p1.mT @ d1, p2.mT @ e
    s = size * e.square().sum((1, 2)) / (g0.square().sum((1, 2)) + g1.square().sum((1, 2)) + g2.square().sum((1, 2))).clamp(min=1e-30); s = s[:, None, None]
    return w0 - s * g0, w1 - s * g1, w2 - s * g2, miss[:, 0].square().mean(1), s[:, 0, 0]
errors, steps = torch.zeros(N, G, device=dev), torch.zeros(N, G, device=dev)
with torch.no_grad():
    for t in range(N):
        pick = (torch.rand(G, B, generator=g, device=dev) * max(t, 1)).long(); pick[:, 0] = t; *W, errors[t], steps[t] = write(*W, x32[who[:, None], pick], y32[who[:, None], pick], weight, size)
        if t % 5000 == 4999: m = errors[t - 999 : t + 1].mean(0).tolist(); [log.add_scalar(f"progress/{NETS[j % 3][0].replace(', ', '_').replace(' ', '_')}_life{j // 3}", m[j], t + 1) for j in range(G)]; print(f"   nets, {t + 1} rows: {time.time() - begun:.0f} s", flush=True)
for j in range(G): table[NETS[j % 3][0], j // 3] = errors[:, j].double().cpu()

print("mean squared forecast error, each row before it is learnt, by rows lived; life 0 / life 1")
names = ["kernel, all rows", "kernel, one row"] + [q[0] for q in NETS]; print(" " * 24 + "".join(f"{f'{a}-{b}':>20}" for a, b in zip(CUTS, CUTS[1:])))
for name in names:
    print(f"{name:24}" + "".join(f"{' / '.join(f'{table[name, l][a:b].mean():.4f}' for l in (0, 1)) if b <= len(table[name, 0]) else '-':>20}" for a, b in zip(CUTS, CUTS[1:])))
    for l in (0, 1): [log.add_scalar(f"error_life{l}/{name.replace(', ', '_').replace(' ', '_')}", table[name, l][a:b].mean(), b) for a, b in zip(CUTS, CUTS[1:]) if b <= len(table[name, l])]
print("summed error by 1,000 / 10,000 rows: " + "; ".join(f"{name} " + ", ".join(f"{table[name, l][:1000].sum():.1f} / {table[name, l][:n].sum():.1f}" for l in (0, 1)) for name in names))
for name in names[1:]:
    q = [(table[name, l][5000:n].mean() / table[names[0], l][5000:n].mean()).item() for l in (0, 1)]; print(f"   {name}: {q[0]:.2f}x / {q[1]:.2f}x the kernel with all rows, rows 5,000-10,000 -> {'ENOUGH' if max(q) <= 2 else 'NOT ENOUGH' if min(q) > 10 else 'undecided'}")
print(f"largest step / middle step by net: {' '.join(f'{(steps[:, j].max() / steps[:, j].median()):.0f}' for j in range(G))}; {time.time() - begun:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB"); log.close()
