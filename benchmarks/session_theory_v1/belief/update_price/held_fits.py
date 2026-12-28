"""Which square teaches a held way's act slopes best from the same 20,000 own turns?  (simulator = measurement only)

Held way p: a = clip(m(x)+.1z), known law.  Unknown: V(x,age) (0 at the end of the pass) and slopes g(x).
A(x,a) = g(x).(a - E_p a) is centred exactly.  Physics is sure, so the true V^p, A^p make every row of
    r - rho + V(x') - V(x) - A(x,a) = 0        (no discount; up to what a linear contrast leaves out)
and the full gradient of its square is unbiased.  Only the weighting of rows' misses differs:
  sum n : square of the miss summed over n turns in a row, / n.   n = 1, 32, 1000 (whole pass: levels inside cancel)
  semi  : n = 1 with the landing's V as a fixed, slowly following target
  score : g fitted to nothing, reference = free critic F of the first 50k rows
Judge: move m by +-eta g, clipped rms .02, 20 episodes each side: slope, bend, and slope^2/(4|bend|).
"""
import sys, time, math, copy, torch
sys.path[:0] = ["/var/tmp/oab/neon", "/home/marvin/Documents/repositories/cleanrl"]
import held_way_step_and_doubt as H
from torch.utils.tensorboard import SummaryWriter
life = int(sys.argv[1]); nm = H.LIVES[life]; dev = torch.device("cuda"); H.configure_runtime(); SD = .1; RMS = .02
rd = f"/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_{nm}_s1_std0.1"
L = torch.load(f"{rd}/life_rows.pt", map_location="cpu", weights_only=False); n = 50_000
S, A, R, Sn = (L[k][:n].float().to(dev) for k in ("S", "A", "R", "Sn"))
om, os_ = S.mean(0), S.std(0).clamp_min(1e-4); nz = lambda x: ((x - om) / os_).clamp(-10., 10.)
C = torch.load(f"{rd}/ckpt_ep49.pt", map_location="cpu", weights_only=False)
oa, sa = C["obs_mean"].to(dev).float(), C["obs_std"].to(dev).float()
act = H.ActorNet(17, 6, C["args"]["act_width"]).to(dev); act.load_state_dict(C["actor"]); act.requires_grad_(False)
m = lambda ob: act(ob, oa, sa)
env = H.make_mujoco_vector_env("HalfCheetah-v4", H.N_EPS, num_threads=2); Nm = torch.distributions.Normal(0., 1.)
with torch.no_grad(): Mtrn = m(Sn)

def lives(mean, base, NB=4):
    out = []
    for j in range(NB):
        gen = torch.Generator(device=dev).manual_seed(base + j)
        cb = lambda ob: (mean(ob) + SD * torch.randn((ob.shape[0], 6), generator=gen, device=dev)).clamp(-1, 1)
        out.append(H.rollout_policy(env, [base + 10 * j + i for i in range(H.N_EPS)], cb, dev))
    return [torch.cat([o[i] for o in out]) for i in range(4)], torch.cat([torch.as_tensor(o[4], dtype=torch.float64).reshape(-1) for o in out]) / 1000

def mean_act(mu):  # E clip(mu + SD z)
    lo, hi = (-1 - mu) / SD, (1 - mu) / SD
    return -Nm.cdf(lo) + (1 - Nm.cdf(hi)) + mu * (Nm.cdf(hi) - Nm.cdf(lo)) + SD * (Nm.log_prob(lo).exp() - Nm.log_prob(hi).exp())

(X, U, P, Y), pay = lives(m, 5000); _, ret0 = lives(m, 200); E = 20
with torch.no_grad(): Mx = m(X); dA = (U - mean_act(Mx)).reshape(E, 1000, 6)
age = torch.arange(1001, device=dev).float() / 1000
Xs = torch.cat([nz(X).reshape(E, 1000, 17), nz(Y).reshape(E, 1000, 17)[:, -1:]], 1)          # E,1001,17
Xs = torch.cat([Xs, age.view(1, -1, 1).expand(E, -1, 1) * 2 - 1], -1); live = (age < 1).float()
torch.save(dict(X=X, U=U, P=P, Y=Y, M=Mx), f'/var/tmp/oab/lead/held_gap/rows_{life}.pt')
rho = P.mean(); r = (P - rho).reshape(E, 1000); VS = 30.

def mlp(i, o):
    n_ = torch.nn; return n_.Sequential(n_.Linear(i, 256), n_.LayerNorm(256), n_.SiLU(), n_.Linear(256, 256), n_.LayerNorm(256), n_.SiLU(), n_.Linear(256, o)).to(dev)

MARK = [0, 50, 100, 200, 400, 800, 1600, 3200]
def windows(k, es):
    e = torch.tensor([e for e in es for _ in range(1000 // k)], device=dev); t = torch.arange(0, 1000 - k + 1, k, device=dev)[:1000 // k].repeat(len(es)); return e, t

def fit(kind, k, wd, B=4096):
    """Trains on 17 passes, keeps the copy whose miss on the 3 unseen passes (in its own weighting) is least."""
    torch.manual_seed(1); V, G = mlp(18, 1), mlp(17, 6)
    with torch.no_grad(): [p.mul_(0) for p in (*V[-1].parameters(), *G[-1].parameters())]      # starts at "nothing known"
    Vt = copy.deepcopy(V); ps = [*V.parameters(), *G.parameters()]; opt = torch.optim.AdamW(ps, 3e-4, fused=True, weight_decay=wd)
    def miss(e, t, k, frozen=False):
        ii = t[:, None] + torch.arange(k + 1, device=dev); x = Xs[e[:, None], ii]; v = VS * V(x)[..., 0] * live[ii]; vn = v[:, 1:]
        if frozen:
            with torch.no_grad(): vn = VS * Vt(x[:, 1:])[..., 0] * live[ii[:, 1:]]
        a = (G(x[:, :-1, :17]) * dA[e[:, None], ii[:, :-1]]).sum(-1) / SD
        return r[e[:, None], ii[:, :-1]] + vn - v[:, :-1] - a
    def held(k):
        with torch.no_grad(): return float(miss(*windows(k, range(17, 20)), k).sum(1).square().mean() / k)
    curve, best = [], (1e9, None, None); nb = max(1, B // k)
    for i in range(MARK[-1] + 1):
        if i in MARK:
            h = (held(1), held(32), held(1000)); curve.append(h); own = h[{1: 0, 32: 1, 1000: 2}[k]]
            if own < best[0]: best = (own, i, copy.deepcopy(G))
        e = torch.randint(0, 17, (nb,), device=dev); t = torch.randint(0, 1000 - k + 1, (nb,), device=dev)
        l = miss(e, t, k, kind == "semi").sum(1).square().mean() / k; opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        if kind == "semi":
            with torch.no_grad(): torch._foreach_lerp_(list(Vt.parameters()), list(V.parameters()), .01)
    return best, curve

w_ = SummaryWriter(f"runs/HalfCheetah-v4__held_fits_{nm}__1__{int(time.time())}")
ms = lambda v: f"{float(v.mean()):+.4f}±{float(v.std()/math.sqrt(len(v))):.4f}"
print(f"[{nm}] pay {float(ret0.mean()):.3f}  sd of one-turn pay {float(P.std()):.2f}", flush=True)
F_ = H.fit_class_F(nz(S), A, nz(Sn), Mtrn, R, dev, seed=10 + life)
def fF(ob): return H.grad_and_hess_q(F_, nz(ob), m(ob), need_hess=False)[0].float()
SPECS = {"semi": ("semi", 1, 0.), "sum1": ("full", 1, 0.), "sum1wd": ("full", 1, 3.), "sum32": ("full", 32, 0.), "sum32wd": ("full", 32, 3.), "sum1000": ("full", 1000, 0.)}
for i, (name, spec) in enumerate(SPECS.items()):
    (own, at, Gb), cv = fit(*spec)
    print(f"  {name:8s} kept step {at:4d} | unseen miss (1/32/1000) by step: " + "  ".join(f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in cv), flush=True)
    if at == 0: print("     nothing learnt: no step"); continue
    f = lambda ob: Gb(nz(ob)) / SD
    bb = f(X).detach(); eta = H.match_plain_eta(Mx, bb, RMS); told = float((bb.square().sum(-1)).mean()) * eta
    fx = fF(X); cosF = float((bb * fx).sum() / (bb.norm() * fx.norm()))
    mv = lambda s_: (lambda ob: m(ob) + s_ * eta * f(ob).detach())
    up, dn = lives(mv(1.), 200)[1], lives(mv(-1.), 200)[1]; sl = (up - dn) / 2; be = (up + dn) / 2 - ret0
    print(f"     told {told:+.3f} slope {ms(sl)} bend {ms(be)} up {ms(up-ret0)} cos {cosF:+.2f}", flush=True)
    w_.add_scalar("fits/slope", float(sl.mean()), i); w_.add_scalar("fits/up", float((up - ret0).mean()), i)
w_.close(); env.close()
