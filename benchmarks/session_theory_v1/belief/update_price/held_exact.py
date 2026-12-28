"""The exact belief over a held way's worth and act slopes from single turns. No learning rate, no window.  (simulator = measurement only)

  r_i = rho + V(x_i) - V(x_i') + g(x_i).(a_i - E_p a_i)/sd + miss,   V, g Gaussian processes (Matern 5/2, one scale per input)
Variant "u": what V cannot say about a place, u, enters neighbouring turns as u' - u, so the misses are white + differences (evidence sets both).
Variant "us": also the size of the act part is not free: sum over a pass of E A^2 <= Var(whole-pass pay), so E A^2 a turn = Var(G)/H.
Scales, sizes and the miss are set by the evidence on 4 blocks of 1000 turns in a row; then all 17 passes are read exactly.
Judge as in fits2: rms .02 move along the mean slope; now with the belief's own sd for the promised gain.
"""
import sys, time, math, torch
sys.path[:0] = ["/var/tmp/oab/neon", "/home/marvin/Documents/repositories/cleanrl"]
import held_way_step_and_doubt as H
from torch.utils.tensorboard import SummaryWriter
VAR = sys.argv[2]; life = int(sys.argv[1]); nm = H.LIVES[life]; dev = torch.device("cuda"); H.configure_runtime(); SD = .1; RMS = .02
torch.backends.cuda.matmul.allow_tf32 = False
rd = f"/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_{nm}_s1_std0.1"
C = torch.load(f"{rd}/ckpt_ep49.pt", map_location="cpu", weights_only=False)
oa, sa = C["obs_mean"].to(dev).float(), C["obs_std"].to(dev).float()
act = H.ActorNet(17, 6, C["args"]["act_width"]).to(dev); act.load_state_dict(C["actor"]); act.requires_grad_(False)
m = lambda ob: act(ob, oa, sa)
Q = torch.load(f"/var/tmp/oab/lead/held_gap/rows_{life}.pt", map_location=dev); X, U, P, Y, M = (Q[k] for k in "XUPYM"); Nm = torch.distributions.Normal(0., 1.)
def mean_act(mu):
    lo, hi = (-1 - mu) / SD, (1 - mu) / SD
    return -Nm.cdf(lo) + (1 - Nm.cdf(hi)) + mu * (Nm.cdf(hi) - Nm.cdf(lo)) + SD * (Nm.log_prob(lo).exp() - Nm.log_prob(hi).exp())
D = torch.float64; mu_, sd_ = X.mean(0), X.std(0).clamp_min(1e-4); nz = lambda o: ((o - mu_) / sd_).to(D)
age = (torch.arange(1000, device=dev).repeat(20) / 500. - 1)[:, None].to(D)
Z0 = torch.cat([nz(X), age], 1); Z1 = torch.cat([nz(Y), age + .002], 1); dA = ((U - mean_act(M)) / SD).to(D)
rbar = P[:17000].mean().to(D); r = P.to(D) - rbar; tr = torch.arange(17000, device=dev)
def mat(a, b, l):
    a, b = a / l, b / l; d2 = (a.square().sum(1)[:, None] + b.square().sum(1)[None] - 2 * a @ b.T).clamp_min(1e-12); d = (5 * d2).sqrt(); return (1 + d + d * d / 3) * torch.exp(-d)
th = {"lv": torch.full((18,), math.log(4.), device=dev, dtype=D), "lg": torch.full((17,), math.log(4.), device=dev, dtype=D), "av": torch.tensor(math.log(10.), device=dev, dtype=D),
      "ag": torch.full((6,), math.log(.3), device=dev, dtype=D), "sn": torch.tensor(math.log(.3), device=dev, dtype=D), "su": torch.tensor(math.log(.3), device=dev, dtype=D), "ar": torch.tensor(math.log(.5), device=dev, dtype=D)}
Gp = r[:17000].reshape(17, 1000).sum(1); vA = float(Gp.var() / 1000); e2 = dA[:17000].square().mean(0)
def ag2f():
    a = (2 * th["ag"]).exp(); return a * vA / (a * e2).sum() if VAR == "us" else a
def noise(i):
    n_ = len(i); N = ((2 * th["sn"]).exp() + 1e-6 + 2 * (2 * th["su"]).exp()) * torch.eye(n_, device=dev, dtype=D)
    nb = ((i[1:] == i[:-1] + 1) & (i[1:] % 1000 != 0)).to(D); return N - (2 * th["su"]).exp() * (torch.diag(nb, 1) + torch.diag(nb, -1))
for v in th.values(): v.requires_grad_(True)
def cov(i, j):
    lv, lg = th["lv"].exp(), th["lg"].exp(); a0, a1, b0, b1 = Z0[i], Z1[i], Z0[j], Z1[j]
    K = (2 * th["av"]).exp() * (mat(a0, b0, lv) - mat(a0, b1, lv) - mat(a1, b0, lv) + mat(a1, b1, lv))
    return K + mat(a0[:, :17], b0[:, :17], lg) * ((dA[i] * ag2f()) @ dA[j].T) + (2 * th["ar"]).exp()
opt = torch.optim.Adam(th.values(), .08); t0 = time.time(); gen = torch.Generator().manual_seed(0)
for it in range(70):
    e = torch.randperm(17, generator=gen)[:3]; s0 = torch.randint(0, 2, (1,), generator=gen).item() * 500
    ii = torch.cat([torch.arange(500, device=dev) + int(k) * 1000 + s0 for k in e])
    Lc = torch.linalg.cholesky(cov(ii, ii) + noise(ii))
    y = torch.linalg.solve_triangular(Lc, r[ii][:, None], upper=False); nl = (.5 * y.square().sum() + Lc.diagonal().log().sum()) / len(ii)
    opt.zero_grad(); nl.backward(); opt.step()
    if it % 69 == 0: print(f"  evidence step {it}: {-float(nl.detach()):+.3f} a row", flush=True)
for v in th.values(): v.requires_grad_(False)
print(f"[{nm}] scales {time.time()-t0:.0f}s  {VAR} spread of pass pay a turn {vA:.3f}  white {math.exp(th['sn']):.3f} place {math.exp(th['su']):.3f} worth sd {math.exp(th['av']):.1f} slope sd {[round(float(v),2) for v in ag2f().sqrt()]}", flush=True)
K = torch.empty((17000, 17000), dtype=D, device=dev)
for c in tr.split(2000): K[c] = cov(c, tr)
su2 = (2 * th["su"]).exp(); K.diagonal().add_((2 * th["sn"]).exp() + 1e-6 + 2 * su2); q_ = tr[:-1][(tr[1:] % 1000) != 0]; K[q_, q_ + 1] -= su2; K[q_ + 1, q_] -= su2; Lc = torch.linalg.cholesky(K); del K
al = torch.cholesky_solve(r[tr][:, None], Lc)[:, 0]; te = torch.arange(17000, 20000, device=dev)
pr = torch.cat([cov(c, tr) @ al for c in te.split(1000)]); ms1 = (r[te] - pr)
print(f"  read all {time.time()-t0:.0f}s | unseen miss (1/32/1000): " + "/".join(f"{float(ms1.reshape(3,1000)[:, :1000//k*k].reshape(-1,k).sum(1).square().mean()/k):.2f}" for k in (1, 32, 1000)) + "  nothing known: " + "/".join(f"{float(r[te].reshape(3,1000)[:, :1000//k*k].reshape(-1,k).sum(1).square().mean()/k):.2f}" for k in (1, 32, 1000)), flush=True)
lg, ag2 = th["lg"].exp(), ag2f(); W = dA[tr] * al[:, None] * ag2
g = lambda ob: (mat(nz(ob), Z0[tr, :17], lg) @ W / SD).float()
env = H.make_mujoco_vector_env("HalfCheetah-v4", H.N_EPS, num_threads=2)
def lives(mean, base, NB=4):
    out = []
    for j in range(NB):
        gn = torch.Generator(device=dev).manual_seed(base + j)
        cb = lambda ob: (mean(ob) + SD * torch.randn((ob.shape[0], 6), generator=gn, device=dev)).clamp(-1, 1)
        out.append(H.rollout_policy(env, [base + 10 * j + i for i in range(H.N_EPS)], cb, dev)[4])
    return torch.cat([torch.as_tensor(o, dtype=D).reshape(-1) for o in out]) / 1000
qi = torch.arange(0, 20000, 10, device=dev); b = g(X[qi]); eta = H.match_plain_eta(M[qi], b, RMS); d = (eta * b).to(D) / SD
told = float((b.to(D) * SD * d).sum(1).mean()); kl = ((mat(Z0[qi, :17], Z0[tr, :17], lg).T @ (d * ag2)) * dA[tr]).sum(1) / len(qi)
prior = float((mat(Z0[qi, :17], Z0[qi, :17], lg) * ((d * ag2) @ d.T)).mean()); sdv = math.sqrt(max(prior - float(torch.linalg.solve_triangular(Lc, kl[:, None], upper=False).square().sum()), 0))
del Lc; torch.cuda.empty_cache()
ms = lambda v: f"{float(v.mean()):+.4f}±{float(v.std()/math.sqrt(len(v))):.4f}"
ret0 = lives(m, 200); up, dn = lives(lambda o: m(o) + eta * g(o), 200), lives(lambda o: m(o) - eta * g(o), 200)
sl, be = (up - dn) / 2, (up + dn) / 2 - ret0
print(f"  [{VAR}] limit {math.sqrt(vA*float(d.square().sum(1).mean())):.3f} told {told:+.4f}±{sdv:.4f} (before any row ±{math.sqrt(prior):.3f}) slope {ms(sl)} bend {ms(be)} up {ms(up-ret0)} | {time.time()-t0:.0f}s", flush=True)
w_ = SummaryWriter(f"runs/HalfCheetah-v4__held_exact_{VAR}_{nm}__1__{int(time.time())}"); w_.add_scalar("fits/slope", float(sl.mean()), 9); w_.add_scalar("fits/up", float((up - ret0).mean()), 9); w_.close(); env.close()
