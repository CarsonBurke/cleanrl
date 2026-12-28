"""Can the worth of a small step be graded from the held way's own noisy turns, before stepping?  (simulator = measurement only)

Held way: a = clip(m(x)+.1 z).  Step: m -> m + eta*b (b = critic's slope, eta fixed so the clipped step is rms .03).
truth    : central difference of pay per turn over 20 paired episodes each side (same seeds, same z)
told     : E b.(eta b), what the critic promises
s*d      : E s delta, s = exact score of the clipped law (atoms at the limits included), delta = lived one-turn miss of the held way
(s+w)*d  : plus the visit weight w balanced on the critic's features, plus (1-g) E w h
lam      : E s * sum (g lam)^k delta
All fitted things saw only rows < 50k; the graded rows are new.
"""
import sys, time, math, torch
sys.path[:0] = ["/var/tmp/oab/neon", "/home/marvin/Documents/repositories/cleanrl"]
import held_way_step_and_doubt as H
from torch.utils.tensorboard import SummaryWriter
life = int(sys.argv[1]); nm = H.LIVES[life]; dev = torch.device("cuda"); H.configure_runtime(); SD = .1; g = H.GAMMA; NB = 4
rd = f"/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_{nm}_s1_std0.1"
L = torch.load(f"{rd}/life_rows.pt", map_location="cpu", weights_only=False); n = 50_000
S, A, R, Sn = (L[k][:n].float().to(dev) for k in ("S", "A", "R", "Sn"))
om, os_ = S.mean(0), S.std(0).clamp_min(1e-4); nz = lambda x: ((x - om) / os_).clamp(-10., 10.)
C = torch.load(f"{rd}/ckpt_ep49.pt", map_location="cpu", weights_only=False)
oa, sa = C["obs_mean"].to(dev).float(), C["obs_std"].to(dev).float()
act = H.ActorNet(17, 6, C["args"]["act_width"]).to(dev); act.load_state_dict(C["actor"]); act.requires_grad_(False)
m = lambda ob: act(ob, oa, sa)
env = H.make_mujoco_vector_env("HalfCheetah-v4", H.N_EPS, num_threads=2)
with torch.no_grad(): Mtr, Mtrn = m(S), m(Sn)

def lives(mean):
    out = []
    for j in range(NB):
        gen = torch.Generator(device=dev).manual_seed(900 + j)
        cb = lambda ob: (mean(ob) + SD * torch.randn((ob.shape[0], 6), generator=gen, device=dev)).clamp(-1, 1)
        out.append(H.rollout_policy(env, [200 + 10 * j + i for i in range(H.N_EPS)], cb, dev))
    X = [torch.cat([o[i] for o in out]) for i in range(4)]
    return X, torch.cat([torch.as_tensor(o[4], dtype=torch.float64).reshape(-1) for o in out]) / 1000

(X, U, P, Y), ret0 = lives(m); E = NB * H.N_EPS
Nm = torch.distributions.Normal(0., 1.)
w_ = SummaryWriter(f"runs/HalfCheetah-v4__held_grade_{nm}__1__{int(time.time())}")
ep = lambda v: v.reshape(E, 1000).mean(1)
ms = lambda v: f"{float(v.mean()):+.4f}±{float(v.std()/math.sqrt(len(v))):.4f}"
print(f"[{nm}] pay of noisy held way {float(ret0.mean()):.3f}", flush=True)
for cls in (H.fit_class_F(nz(S), A, nz(Sn), Mtrn, R, dev, seed=10 + life), H.fit_class_T(nz(S), A, nz(Sn), Mtr, R, dev, seed=20 + life)):
    x, y = nz(X), nz(Y)
    with torch.no_grad(): Mx, My = m(X), m(Y)
    b = H.grad_and_hess_q(cls, x, Mx, need_hess=False)[0].float()
    eta = H.match_plain_eta(Mx, b, .03); d = eta * b
    def mv(sign):
        def f(ob):
            mm = m(ob); return mm + sign * eta * H.grad_and_hess_q(cls, nz(ob), mm, need_hess=False)[0].float()
        return f
    up, dn = lives(mv(1.))[1], lives(mv(-1.))[1]; truth = (up - dn) / 2; bend = (up + dn) / 2 - ret0
    with torch.no_grad():
        if cls["kind"] == "F":
            fe = cls["q_net"].feat if hasattr(cls["q_net"], "feat") else None
            h = H.eval_q(cls, x, Mx).double(); hn = H.eval_q(cls, y, My).double()
        else:
            h = cls["vnet"](x).double().reshape(-1); hn = cls["vnet"](y).double().reshape(-1); fe = None
        de = P.double() - cls["rho"] + g * hn - h; de = de - de.mean()
        z = (U - Mx).double() / SD; lo = (-1 - Mx).double() / SD; hi = (1 - Mx).double() / SD
        sc = torch.where(U >= 1., Nm.log_prob(hi).exp() / Nm.cdf(-hi).clamp_min(1e-300), torch.where(U <= -1., -Nm.log_prob(lo).exp() / Nm.cdf(lo).clamp_min(1e-300), z)) / SD
        s = (sc * d.double()).sum(-1)
        told = (b * d).double().sum(-1)
        # visit weight on fixed features: a common test bed for both critics = V-features of a body-tied critic or q-features at m
        if cls["kind"] == "T": Fx, Fy = cls["vnet"].feat(x).double(), cls["vnet"].feat(y).double()
        else:
            hk = {}; lin = [k for k in cls["q_net"].net if isinstance(k, torch.nn.Linear)][-1]
            hd = lin.register_forward_pre_hook(lambda _m, i: hk.__setitem__("f", i[0]))
            cls["q_net"].net(torch.cat([x, Mx], -1)); Fx = hk["f"].double(); cls["q_net"].net(torch.cat([y, My], -1)); Fy = hk["f"].double(); hd.remove()
        mu, sdv = Fx.mean(0), Fx.std(0).clamp_min(1e-6); Fx = (Fx - mu) / sdv; Fy = (Fy - mu) / sdv; N = len(x)
        # cross-fit: w's coefficients from the other half of the episodes
        w = torch.zeros(N, dtype=torch.float64, device=dev); half = torch.arange(N, device=dev) // 1000 % 2
        for k in (0, 1):
            i = half != k; j = half == k; Mt = (Fx[i] - Fy[i]).T @ Fx[i] / i.sum(); q = Fy[i].T @ s[i] / i.sum()
            lam = 1e-2; G = Fx[i].T @ Fx[i] / i.sum()
            w[j] = Fx[j] @ torch.linalg.solve(Mt.T @ Mt + lam * G, Mt.T @ q)
        res = {"told": told, "s*d": s * de, "(s+w)*d": (s + w) * de + (1 - g) * w * (h - h.mean())}
        for lm in (.5, .9, .97, 1.):
            v = de.reshape(E, 1000); a = torch.zeros_like(v); c = torch.zeros(E, dtype=v.dtype, device=dev)
            for t in range(999, -1, -1): c = v[:, t] + g * lm * c; a[:, t] = c
            res[f"lam{lm}"] = s * a.reshape(-1)
        c = float(((res["s*d"]) * 1).mean())
    print(f" [{cls['kind']}] truth={ms(truth.cpu())} bend={ms(bend)} | sd(delta)={float(de.std()):.2f} sd(s)={float(s.std()):.2f} sd(w)={float(w.std()):.2f} corners={float((U.abs()>=1).float().mean()):.2f}", flush=True)
    print("     " + "  ".join(f"{k} {ms(ep(v).cpu())}" for k, v in res.items()), flush=True)
    for k, v in res.items(): w_.add_scalar(f"grade_{cls['kind']}/{k}", float(v.mean()), life)
    w_.add_scalar(f"grade_{cls['kind']}/truth", float(truth.mean()), life)
w_.close(); env.close()
