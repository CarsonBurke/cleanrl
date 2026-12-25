"""One life, no training: when does optimism stop being enough, and does valuing a plan over the steps left replace it?

16 skills pay phi_k . w + mu0 + noise. Hidden per world: w (scale tau), mu0, tau and the noise level. Worlds:
  separate  one feature per skill
  overlap   skills share three strong features
  probe     overlap, plus three actions that always pay -0.3 (known; every agent may also choose them for that pay) but each show one shared feature with a tenth of the noise
Beliefs: told (true tau and noise) or own (a grid over tau and noise, weighted by how well each predicted this life so far).
Agents, all on the same belief (*_diag: only a variance per feature is kept, no covariances, so 34 numbers per grid point, not 170):
  greedy     highest mean
  opt_C      mean + C * sd(pay) * sqrt(steps left / life)
  thompson   act on one draw
  ids        smallest regret^2 / information about which skill is best (Russo & Van Roy, variance form, deterministic)
  plan       max over (a, m) of  m * pay(a) + (n - m) * E[max_k mean_k after m tries of a].  No constant. The plan chosen last step
             stays a candidate with m - 1, so replanning can always continue it.
  aim        plan, plus plans that go after one challenger k: up to 12 steps, each the action that most shrinks the doubt about
             pay(k) - pay(current best), any prefix, then settle. Needed when no single action is informative enough alone.
World sum: 8 quiet probes each show one weight, a risky skill pays their sum - 3 with noise 10, a safe skill pays 0 (all told).
"""
import json, math, sys
from pathlib import Path
import numpy as np, torch
torch.set_float32_matmul_precision("highest"); dev = "cuda"; M, K, S, FEE = 2000, 16, 256, 0.3
WORLD = sys.argv[1]; LIVES = (50, 500)
torch.manual_seed(1); lu = lambda a, b: torch.exp(torch.empty(M, 1, device=dev).uniform_(math.log(a), math.log(b)))
x, w_ = np.polynomial.hermite_e.hermegauss(16); node = torch.tensor(x, device=dev, dtype=torch.float32); wt = torch.tensor(w_ / w_.sum(), device=dev, dtype=torch.float32)
mu0, tau, sig = torch.randn(M, 1, device=dev), lu(0.2, 3), lu(0.3, 3)
phi = torch.eye(K, device=dev) if WORLD == "separate" else torch.nn.functional.normalize(torch.cat([torch.randn(K, 3, device=dev), 0.3 * torch.randn(K, K - 3, device=dev)], 1), dim=1)
PHI = torch.cat([torch.ones(K, 1, device=dev), phi], 1); H, quiet = PHI, torch.ones(K, device=dev)
if WORLD == "probe": H = torch.cat([PHI, torch.eye(K + 1, device=dev)[1:4]]); quiet = torch.cat([quiet, torch.full((3,), 0.01, device=dev)])
A, D = len(H), K + 1; skill = torch.arange(len(H), device=dev) < K; PAYS = torch.cat([PHI, torch.zeros(A - K, D, device=dev)]); BASE = torch.cat([torch.zeros(K, device=dev), torch.full((A - K,), -FEE, device=dev)]); W = torch.cat([mu0, tau * torch.randn(M, K, device=dev)], 1); theta = W @ PHI.T; PAY = W @ PAYS.T + BASE; SEE = W @ H.T
if WORLD == "sum":
    J, D, A = 8, 9, 10; tau, sig = torch.ones(M, 1, device=dev), torch.full((M, 1), 10.0, device=dev); eye = torch.eye(D, device=dev)[1:]; one = eye.sum(0, keepdim=True); zero = 0 * one
    W = torch.cat([torch.zeros(M, 1, device=dev), torch.randn(M, J, device=dev)], 1); H = torch.cat([one, zero, eye]); PAYS = torch.cat([one, zero, 0 * eye]); BASE = torch.tensor([-3.0, 0.0] + [-FEE] * J, device=dev)
    quiet = torch.tensor([1.0, 1.0] + [1e-6] * J, device=dev); skill = torch.arange(A, device=dev) < 2; PAY = W @ PAYS.T + BASE; SEE = W @ H.T; theta = PAY[:, :2]
gt, gs = torch.cartesian_prod(torch.logspace(-1, math.log10(5), 8, device=dev), torch.logspace(math.log10(0.25), math.log10(4), 7, device=dev)).T
row = torch.arange(M, device=dev); rich = theta.max(1).values > -FEE  # worlds where a probe is not itself the best-paid action


class Belief:
    def __init__(self, told, diag):
        self.keep = torch.eye(D, device=dev) if diag else torch.ones(D, D, device=dev); t, s = (tau, sig) if told else (gt.expand(M, -1), gs.expand(M, -1)); G = t.shape[1]
        self.s2 = s ** 2; self.logw = torch.zeros(M, G, device=dev); self.m = torch.zeros(M, G, D, device=dev)
        self.P = torch.diag_embed(torch.cat([torch.ones(M, G, 1, device=dev), (t ** 2)[..., None].expand(M, G, D - 1)], -1))

    def see(self, a, y):
        h = H[a]; Ph = torch.einsum("mgij,mj->mgi", self.P, h); v = (Ph * h[:, None]).sum(-1) + self.s2 * quiet[a][:, None]; e = y[:, None] - (self.m * h[:, None]).sum(-1)
        self.logw += -0.5 * v.log() - e ** 2 / (2 * v); g = Ph / v[..., None]; self.m = self.m + g * e[..., None]; self.P = (self.P - g[..., None] * Ph[:, :, None]) * self.keep

    def joint(self):
        """Mean and covariance of w, matching the mixture over the grid, and the expected noise variance."""
        p = torch.softmax(self.logw, 1); m = (p[..., None] * self.m).sum(1); d = self.m - m[:, None]
        return m, (p[..., None, None] * self.P).sum(1) + torch.einsum("mg,mgi,mgj->mij", p, d, d) * self.keep, (p * self.s2).sum(1)


def run(told, kind, N, C=0.0, diag=False):
    b = Belief(told, diag); ret = torch.zeros(M, device=dev); used = torch.zeros(M, device=dev); held = torch.zeros(M, device=dev); eps = torch.randn(M, N, device=dev, generator=torch.Generator(dev).manual_seed(5))
    grid = torch.tensor([2.0 ** i for i in range(9)], device=dev); early = 0.0
    for t in range(N):
        n = N - t; m, P, s2 = b.joint(); mean = m @ PAYS.T + BASE
        if kind in ("greedy", "opt"):
            sd = torch.einsum("ki,mij,kj->mk", PAYS, P, PAYS).clamp_min(0).sqrt(); a = (mean + C * sd * math.sqrt(n / N)).argmax(1)
        elif kind in ("thompson", "ids"):
            L = torch.linalg.cholesky_ex(P + 1e-5 * torch.eye(D, device=dev))[0]; draw = m[:, None] + torch.randn(M, 1 if kind == "thompson" else S, D, device=dev) @ L.mT; r = draw @ PAYS.T + BASE
            if kind == "thompson": a = r[:, 0].argmax(1)
            else:
                top, who = r.max(-1); o = (draw - m[:, None]) @ H.T; hot = torch.nn.functional.one_hot(who, A).float(); cnt = hot.sum(1); c = torch.einsum("msk,msa->mka", hot, o) / cnt.clamp_min(1)[..., None]
                info = ((cnt / S)[..., None] * (c - o.mean(1, keepdim=True)) ** 2).sum(1) / (s2[:, None] * quiet); gap = (top.mean(1, keepdim=True) - mean).clamp_min(0); a = (gap ** 2 / info.clamp_min(1e-9)).argmin(1)
        else:
            tries = torch.cat([grid.expand(M, -1), held[:, None]], 1); ok = (tries >= 1) & (tries <= n)
            HP = torch.einsum("ai,mij->maj", H, P); cov = HP @ PAYS.T; var = (HP * H).sum(-1).clamp_min(0)
            move = cov[:, :, None] / (var[..., None] + (s2[:, None] * quiet)[..., None] / tries[:, None].clamp_min(1)).sqrt()[..., None]
            after = ((mean[:, None, None, None] + move[..., None, :] * node[:, None]).amax(-1) * wt).sum(-1)
            val = tries[:, None] * mean[..., None] + (n - tries)[:, None] * after; val = torch.where(ok[:, None], val, -torch.inf)
            best, at = val.flatten(1).max(1); a = at // tries.shape[1]; plays = tries[row, at % tries.shape[1]]; stop = n * mean.amax(1) >= best
            a = torch.where(stop, mean.argmax(1), a); held = torch.where(stop, 0.0, plays - 1); best = torch.maximum(best, n * mean.amax(1))
            if kind == "aim":
                k0 = mean.argmax(1); gap = mean - mean[row, k0][:, None]; dirs = PAYS[None] - PAYS[k0][:, None]; Q = P[:, None].expand(M, A, D, D); cost, shrunk, first = torch.zeros(M, A, device=dev), torch.zeros(M, A, device=dev), None
                for j in range(1, min(12, n - 1) + 1):
                    HQ = torch.einsum("ai,mkij->mkaj", H, Q); v = (HQ * H).sum(-1).clamp_min(0) + (s2[:, None] * quiet)[:, None]; cut = torch.einsum("mkaj,mkj->mka", HQ, dirs) ** 2 / v; gain, c = cut.max(-1); first = c if first is None else first
                    g = HQ.gather(2, c[..., None, None].expand(-1, -1, 1, D))[:, :, 0] / v.gather(2, c[..., None]).sqrt(); Q = Q - g[..., None] * g[..., None, :]; shrunk = shrunk + gain; cost = cost + mean.gather(1, c)
                    sd = shrunk.clamp_min(1e-12).sqrt(); z = gap / sd; win = sd * torch.exp(-z * z / 2) / math.sqrt(2 * math.pi) + gap * 0.5 * torch.erfc(-z / math.sqrt(2))
                    val, k = (cost + (n - j) * (mean[row, k0][:, None] + win)).max(1); hit = val > best + 1e-4 * n; a = torch.where(hit, first[row, k], a); best = torch.maximum(best, val); held = torch.where(hit, 0.0, held)
        got = PAY[row, a]; ret += got; used += (~skill[a] & rich).float(); b.see(a, SEE[row, a] + sig[:, 0] * quiet[a].sqrt() * eps[:, t])
    return ret / N, used


top = PAY.max(1).values; out = {}
print(f"{WORLD}: best skill pays {top.mean():.3f}, average skill {theta.mean():.3f}", flush=True)
kinds = [("greedy", "greedy", 0)] + [(f"opt_{c}", "opt", c) for c in (0.5, 1.0, 2.0, 3.0)] + [("thompson", "thompson", 0), ("ids", "ids", 0), ("plan", "plan", 0), ("aim", "aim", 0), ("opt2_diag", "opt", 2.0), ("plan_diag", "plan", 0)]
for N in LIVES:
    for told in (True,) if WORLD == "sum" else (True, False):
        res = {}
        for name, kind, c in kinds: torch.manual_seed(7); res[name] = run(told, kind, N, c, name.endswith("diag"))
        ref = res["plan"][0]
        for name, (r, u) in res.items():
            d = r - ref; out[f"{N}_{'told' if told else 'own'}_{name}"] = e = {"reward": r.mean().item(), "minus_plan": d.mean().item(), "se": d.std().item() / M ** 0.5, "short_of_best": (top - r).mean().item(), "probes": u[rich].mean().item(), "minus_plan_rich": d[rich].mean().item()}
            print(f"life {N:3d} {'told' if told else 'own ':4s} {name:9s}", " ".join(f"{k}={v:.3f}" for k, v in e.items()), flush=True)
Path(__file__).with_name(f"probe_{WORLD}.json").write_text(json.dumps(out, indent=1))
