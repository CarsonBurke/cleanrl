"""Does a belief whose evidence is a whole stretch of behaviour, keyed by what the policy does, predict policies not yet run?

Same recorded life as calibrate_v2.py. One piece of evidence = mean reward of one update's rollout (about one episode on each of four lanes).
The belief sees updates before t0 and predicts the mean reward of updates t0 + ahead, for t0 every 10 updates. All settings are fitted by
marginal likelihood on what came before t0. y = level + f + noise, with f a Gaussian process whose kernel is:
  constant   none: same level, constant doubt        walk       random walk in time (doubt grows with time ahead)
  trend      walk plus a straight line in time       behave     exp(-distance), distance between policies' actions on recent states
  tangent    behave plus a term linear in the policies' actions, so it can extrapolate a direction
  both       walk plus tangent
Loss is minus log density, Gaussian and Student-t with 4 degrees (same variance), so one failed episode cannot decide the result.
Student-t losses are paired against `walk`, with an error from blocks of 5 neighbouring t0.
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.set_float32_matmul_precision("highest"); dev = "cuda"; sys.path.insert(0, ".")
from cleanrl.ppo_continuous_action_stream_record_v1 import ResidualMLP
z = np.load(sorted(glob.glob("runs/HalfCheetah-v4__stream_record_v1__1__*/stream.npz"))[-1]); S = z["obs"]; y = torch.tensor(z["reward"].mean((1, 2)), device=dev, dtype=torch.float64); T = len(y)
actor = {k[6:]: torch.tensor(z[k], device=dev) for k in z.files if k.startswith("actor.")}; om, ov = (torch.tensor(z[k].mean(1), device=dev) for k in ("obs_mean", "obs_var")); net = ResidualMLP(17, 12, 0.01).to(dev)


@torch.no_grad()
def acts(s):
    """Every policy's mean action and spread on states s: [T, |s|, 6]."""
    def one(p, m, v):
        a, b = (F.softplus(torch.func.functional_call(net, p, (((s - m) / (v + 1e-8).sqrt()).clamp(-10, 10),))) + 1).chunk(2, -1); return 2 * a / (a + b) - 1, 4 * a * b / ((a + b) ** 2 * (a + b + 1))
    o = [one({k: v[i] for k, v in actor.items()}, om[i], ov[i]) for i in range(T)]; return torch.stack([x[0] for x in o]), torch.stack([x[1] for x in o])


def fit(Ks, Y, new, old):
    """Ks [H, T, T] candidate kernels (unit noise already implied); level has a flat prior, scale in closed form. Best H by restricted likelihood."""
    K = Ks[:, old][:, :, old] + torch.eye(len(old), device=dev, dtype=torch.float64); L = torch.linalg.cholesky(K); one = torch.ones(len(old), 1, device=dev, dtype=torch.float64).expand(len(Ks), -1, -1)
    a, b = torch.cholesky_solve(one, L), torch.cholesky_solve(Y[old][:, None].expand(len(Ks), -1, 1), L); s1 = (one * a).sum((1, 2)); m = (one * b).sum((1, 2)) / s1; r = Y[old][None, :, None] - m[:, None, None]; q = torch.cholesky_solve(r, L); n = len(old)
    s2 = (r * q).sum((1, 2)) / (n - 1); ev = -0.5 * ((n - 1) * s2.log() + 2 * L.diagonal(dim1=1, dim2=2).log().sum(1) + s1.log()); h = ev.argmax()
    k = Ks[h][new][:, old]; mean = m[h] + (k @ q[h])[:, 0]; w = torch.cholesky_solve(k.T, L[h]); var = s2[h] * (1 + Ks[h][new, new] - (k * w.T).sum(1) + (1 - w.sum(0)) ** 2 / s1[h]); return mean, var, h.item()


tm = torch.arange(T, device=dev, dtype=torch.float64); amp = torch.logspace(-2, 3, 11, device=dev, dtype=torch.float64)[:, None, None]; rows = []; AH = (0, 1, 3, 10, 30)
for t0 in range(40, T - 30, 10):
    old, new = torch.arange(max(0, t0 - 120), t0, device=dev), t0 + torch.tensor(AH, device=dev); s = S[t0 - 5:t0].reshape(-1, 17); s = torch.tensor(s[np.random.default_rng(1).choice(len(s), 512, replace=False)], device=dev)
    mu, var = acts(s); psi = ((mu - mu[t0 - 1]) / var[t0 - 1].sqrt()).flatten(1).double() / 512 ** 0.5; G = psi @ psi.T; g = G.diagonal(); d2 = (g[:, None] + g[None] - 2 * G).clamp_min(0)
    walk = -(tm[:, None] - tm[None]).abs() / 120 + 1.0 + (tm - t0).abs()[:, None] / 120 + (tm - t0).abs()[None] / 120  # Brownian, any origin
    c = tm - t0; line = (c[:, None] * c[None]) / 120 ** 2; scale = d2[old][:, old].median(); beh = torch.stack([torch.exp(-(d2 / (scale * l)).sqrt()) for l in (0.1, 0.3, 1, 3, 10, 30)]); lin = G / g[old].mean()
    cross = lambda A, B: (A[:, None] + B[None]).flatten(0, 1)
    fam = {"constant": torch.zeros(1, T, T, device=dev, dtype=torch.float64), "walk": amp * walk, "trend": cross(amp * walk, amp * line), "behave": (amp[:, None] * beh).flatten(0, 1)}
    fam["tangent"] = cross(fam["behave"], amp[::2] * lin); fam["both"] = cross(amp * walk, amp * lin)
    for name, Ks in fam.items():
        m, v, h = fit(Ks, y, new, old); e = m - y[new]; t2 = e ** 2 / v; tl = -(math.lgamma(2.5) - math.lgamma(2) - 0.5 * math.log(2 * math.pi)) + 0.5 * v.log() + 2.5 * torch.log1p(t2 / 2)  # t with 4 dof has variance 2 scale^2
        for i, ah in enumerate(AH): rows.append(dict(t0=t0, ahead=ah, kernel=name, err=e[i].item(), sd=v[i].sqrt().item(), gauss=(0.5 * (2 * math.pi * v[i]).log() + t2[i] / 2).item(), t4=tl[i].item(), dist=d2[t0 - 1, t0 + ah].item()))
get = lambda k, ah, c: np.array([r[c] for r in rows if r["kernel"] == k and r["ahead"] == ah])
for ah in AH:
    print(f"ahead {ah}")
    for k in ("constant", "walk", "trend", "behave", "tangent", "both"):
        e, sd = get(k, ah, "err"), get(k, ah, "sd"); d = get(k, ah, "t4") - get("walk", ah, "t4"); bl = np.array([x.mean() for x in np.array_split(d, len(d) // 5)])
        print(f"  {k:9s} rmse={np.sqrt((e**2).mean()):.3f} median|err|={np.median(abs(e)):.3f} bias={e.mean():+.3f} rms_z={np.sqrt(((e/sd)**2).mean()):.2f} gauss={get(k, ah, 'gauss').mean():.3f} t4={get(k, ah, 't4').mean():.3f} minus_walk={d.mean():+.3f}±{bl.std(ddof=1)/len(bl)**.5:.3f} rank={np.corrcoef(np.argsort(np.argsort(sd)), np.argsort(np.argsort(abs(e))))[0,1]:.2f}")
Path(__file__).with_name("episodes.json").write_text(json.dumps(rows)); print("n t0", len(get("walk", 0, "err")), "reward by eighth of life", [round(v.mean().item(), 2) for v in y.tensor_split(8)])
