"""Is a KDA-style belief over long-term value honest about policies not yet run, on a real HalfCheetah stream?

At iteration t0 the belief has seen only earlier transitions. For a policy k actually run at t0 + ahead it uses the key
h = phi(s,a) - gamma E phi(s', pi_k(s')) and the target r, for every stored transition (dynamics are deterministic, so h.w = r holds
for the true value if it is linear in phi). Then w ~ N(P H'r / v, P), P = (H'H / v + I / tau^2)^-1, with v and tau by marginal likelihood.
Truth: discounted reward actually collected from the start states, and from states along the way, when policy k ran.
phi are fixed random features of (s, a), so nothing goes stale. Scores, per (t0, k, lane):
  err       prediction minus truth, against `last`: the same states' predicted value replaced by the recent average outcome
  z         err / stated sd; honest means rms 1
  rank      Spearman correlation of stated sd with |err|, against a policy-distance baseline and a variances-only P
v2 adds: `cur`, LSTD for the policy at t0 - 1 at the same states with its own actions (what knowing the states alone buys);
`last` is now the recent average outcome of the same kind of state; `sd_ep`, the LSTD error covariance measured from whole episodes,
A^-1 (sum_e u_e u_e') A^-T with u_e = sum of phi * residual over episode e, plus the ridge prior's own doubt; and `nll`, the log loss of each
uncertainty after one scale factor fitted on all earlier t0 only.
Mean is given for the Bayes mean (`bayes`) and for LSTD (`lstd`), which weighs the same equations by phi instead of h.
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
torch.set_float32_matmul_precision("highest"); dev, G, D, HOLD = "cuda", 0.99, 1024, 400
path = sorted(glob.glob("runs/HalfCheetah-v4__stream_record_v1__1__*/stream.npz"))[-1]; z = np.load(path)
S, U, R, S2, END = (torch.tensor(z[k], device=dev) for k in ("obs", "action", "reward", "after", "end")); T, L = S.shape[0], S.shape[1]
S[0, 0], END[0, 0] = S2[0, 0], True
actor = {k[6:]: torch.tensor(z[k], device=dev) for k in z.files if k.startswith("actor.")}; om, ov = (torch.tensor(z[k], device=dev) for k in ("obs_mean", "obs_var"))
torch.manual_seed(1); W1, b1 = torch.randn(23, D, device=dev), 2 * math.pi * torch.rand(D, device=dev)
glu = None
sys.path.insert(0, "."); from cleanrl.ppo_continuous_action_stream_record_v1 import ResidualMLP
net = ResidualMLP(17, 12, 0.01).to(dev)


def conc(k, s, lane):
    x = ((s - om[k, lane]) / (ov[k, lane] + 1e-8).sqrt()).clamp(-10, 10)
    return (F.softplus(torch.func.functional_call(net, {n: v[k] for n, v in actor.items()}, (x,))) + 1).chunk(2, -1)


def feats(s, a, mu, sd, width): return math.sqrt(2 / D) * torch.cos(torch.cat([(s - mu) / sd, a], -1) @ W1 / width + b1)


# discounted outcome from each step, valid only where HOLD more steps of the same policy and episode follow
def outcome(k):
    r, e = R[k].double(), END[k]; g = torch.zeros(4, device=dev, dtype=torch.float64); out = torch.zeros(L, 4, device=dev, dtype=torch.float64); left = torch.zeros(4, device=dev); ok = torch.zeros(L, 4, dtype=torch.bool, device=dev)
    for t in reversed(range(L)):
        g = torch.where(e[t], 0.0, g); left = torch.where(e[t], 0.0, left); g = r[t] + G * g; left += 1; out[t] = g; ok[t] = left >= HOLD
    return out.float(), ok


rows, WIDTHS = [], (8.0, 20.0, 50.0)


def gram(k, width, s, a, r, s2, lane, mu, sd, grp=None, w=None, n_grp=0):
    """Sums for policy k; with w given, the per-episode sums of phi * residual instead."""
    HH, Hr, PH, Pr, rr = torch.zeros(D, D, device=dev, dtype=torch.float64), 0.0, 0.0, 0.0, 0.0; Ue = torch.zeros(n_grp, D, device=dev, dtype=torch.float64); torch.manual_seed(2)
    for i in range(0, len(s), 65536):
        j = slice(i, i + 65536); al, be = conc(k, s2[j], lane[j]); nxt = sum(feats(s2[j], 2 * torch._sample_dirichlet(torch.stack([al, be], -1))[..., 0] - 1, mu, sd, width) for _ in range(4)) / 4
        p = feats(s[j], a[j], mu, sd, width); h = p - G * nxt
        if w is not None: Ue.index_add_(0, grp[j], p.double() * (r[j].double() - h.double() @ w)[:, None]); continue
        HH += (h.T @ h).double(); Hr = Hr + (h.T @ r[j]).double(); PH = PH + (p.T @ h).double(); Pr = Pr + (p.T @ r[j]).double(); rr = rr + r[j].double().square().sum()
    return Ue if w is not None else (HH, Hr, PH, Pr, rr)


def starts_of(k):
    out, ok = outcome(k); pick = torch.roll(END[k], 1, 0) & ok; pick[0] = False; return out, ok, pick


for t0 in (20, 60, 120, 240, 380):
    lo = max(0, t0 - 60); s, a, r, s2, end = (x[lo:t0].flatten(0, 2) for x in (S, U, R, S2, END)); lane = torch.arange(4, device=dev).expand(t0 - lo, L, 4).flatten()
    mu, sd = s.mean(0), s.std(0).clamp_min(1e-3); recent = [starts_of(k) for k in range(t0 - 8, t0)]
    last = {"path": torch.cat([o[ok] for o, ok, _ in recent]).mean().item(), "start": torch.cat([o[p] for o, _, p in recent]).mean().item()}
    grp = (END[lo:t0].flatten(0, 1).long().cumsum(0) - END[lo:t0].flatten(0, 1).long()); grp = (grp + torch.arange(4, device=dev) * (grp.max() + 1)).flatten(); n_grp = int(grp.max()) + 1; cur = {}
    for ahead in (0, 1, 3, 10, 30, 100):
        k = t0 + ahead
        if k >= T: continue
        best = None
        for width in WIDTHS:
            HH, Hr, PH, Pr, rr = gram(k, width, s, a, r, s2, lane, mu, sd); n = len(s)
            e, V = torch.linalg.eigh(HH); e = e.clamp_min(0); q = V.T @ Hr
            for lam in torch.logspace(-7, 3, 21).tolist():  # lam = v / tau^2; the common scale has a closed form
                v = (rr - (q ** 2 / (e + lam)).sum()) / n; ev = (-0.5 * (n * v.log() + torch.log1p(e / lam).sum())).item()
                if best is None or ev > best[0]: best = (ev, width, lam, v.item(), e, V, q, PH, Pr, HH)
        ev, width, lam, v, e, V, q, PH, Pr, HH = best; w = V @ (q / (e + lam)); eye = torch.eye(D, device=dev, dtype=torch.float64); wl = torch.linalg.solve(PH + lam * eye, Pr)
        A = PH + lam * eye; Ue = gram(k, width, s, a, r, s2, lane, mu, sd, grp, wl, n_grp)
        if width not in cur: _, _, ph, pr, _ = gram(t0 - 1, width, s, a, r, s2, lane, mu, sd); cur[width] = torch.linalg.solve(ph + lam * eye, pr)
        al, be = conc(k, s[-65536:], lane[-65536:]); a0, b0 = conc(t0 - 1, s[-65536:], lane[-65536:]); kl = torch.distributions.kl_divergence(torch.distributions.Beta(a0, b0), torch.distributions.Beta(al, be)).sum(-1).mean().item()
        out, ok, first = starts_of(k)
        for ln in range(4):
            starts = first[:, ln]
            for kind, pick in (("start", starts), ("path", ok[:, ln])):
                if pick.sum() == 0: continue
                f = feats(S[k][pick, ln], U[k][pick, ln], mu, sd, width).double().mean(0); y = out[pick, ln].mean().item(); x_ = torch.linalg.solve(A.T, f)
                ca, cb = conc(t0 - 1, S[k][pick, ln], torch.full((int(pick.sum()),), ln, device=dev)); own = sum(feats(S[k][pick, ln], 2 * torch._sample_dirichlet(torch.stack([ca, cb], -1))[..., 0] - 1, mu, sd, width) for _ in range(4)).double().mean(0) / 4
                rows.append(dict(t0=t0, ahead=ahead, lane=ln, kind=kind, truth=y, bayes=(f @ w).item(), lstd=(f @ wl).item(), last=last[kind], cur=(own @ cur[width]).item(), sd_ep=math.sqrt((Ue @ x_).square().sum().item() + v * (x_ @ x_).item() * lam), sd=math.sqrt(v * ((f @ V) ** 2 / (e + lam)).sum().item()), sd_diag=math.sqrt(v * (f ** 2 / (HH.diagonal() + lam)).sum().item()), kl=kl, width=width, lam=lam, noise=v ** 0.5))
    for kd, ah in [(kd, ah) for kd in ("start", "path") for ah in (0, 1, 3, 10, 30, 100)]:
        g = [x for x in rows if x["t0"] == t0 and x["kind"] == kd and x["ahead"] == ah]
        if not g: continue
        q_ = [x for x in g if x["ahead"] == ah]; av = lambda c: np.mean([x[c] for x in q_]); print(f"{kd:5s} t0={t0:3d} ahead={ah:3d}", " ".join(f"{c}={av(c):.3g}" for c in ("truth", "bayes", "lstd", "cur", "last", "sd", "sd_ep", "sd_diag", "kl", "width", "lam", "noise")), flush=True)
rank = lambda x: np.argsort(np.argsort(x)); out = {}
for kind in ("start", "path"):
    g = [x for x in rows if x["kind"] == kind]; c = {k: np.array([x[k] for x in g]) for k in g[0] if k != "kind"}
    for m in ("bayes", "lstd", "cur", "last"):
        err = c[m] - c["truth"]; e_ = dict(rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean()), rms_z=float(np.sqrt(((err / c["sd"]) ** 2).mean())), **{f"rank_{s_}": float(np.corrcoef(rank(c[s_]), rank(abs(err)))[0, 1]) for s_ in ("sd", "sd_ep", "sd_diag", "kl")})
        for s_ in ("one", "sd", "sd_ep", "sd_diag", "kl"):
            u, tot = np.ones(len(err)) if s_ == "one" else c[s_], []
            for t in sorted(set(c["t0"]))[1:]:
                old, new = c["t0"] < t, c["t0"] == t; k2 = (err[old] ** 2 / u[old] ** 2).mean() * u[new] ** 2; tot += list(0.5 * np.log(2 * np.pi * k2) + err[new] ** 2 / (2 * k2))
            e_[f"nll_{s_}"] = float(np.mean(tot))
        late = c["t0"] >= 120; e_["rmse_late"] = float(np.sqrt((err[late] ** 2).mean())); e_["rms_z_ep"] = float(np.sqrt(((err / c["sd_ep"]) ** 2).mean())); e_["corr_gain_late"] = float(np.corrcoef((c[m] - c["last"])[late], (c["truth"] - c["last"])[late])[0, 1]) if m != "last" else 0.0
        out[f"{kind}_{m}"] = e_; print(kind, m, " ".join(f"{a}={b:.3g}" for a, b in e_.items()), f"n={len(err)}")
Path(__file__).with_name("calibrate_v2.json").write_text(json.dumps(dict(run=path, rows=rows, summary=out)))
