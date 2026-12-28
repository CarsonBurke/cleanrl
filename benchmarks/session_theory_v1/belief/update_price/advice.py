"""Is a critic's advice on acts right, whatever its misses?  Critic and rule as saved at 50,000 turns, the rule then held.  (simulator = measurement only)
Move the mean act by +-rms .03 along the critic's own slope, 20 paired episodes a side, act noise .1 kept.
true  : half the difference in pay per turn;  bend: mean of both sides against no move;  up: gain of the forward step
told  : what the critic promises, E s q(x, a), s the exact score of the clipped law
c(n)  : sum over l < n of E s_i delta_{i+l}: what the critic's later misses say its promise lacks (true - told, once n is long and g = 1)
"""
import sys, math, time, torch
sys.path[:0] = ["/var/tmp/oab/neon", "/home/marvin/Documents/repositories/cleanrl"]
import held_way_step_and_doubt as H
from torch.utils.tensorboard import SummaryWriter
d, name = sys.argv[1], sys.argv[2]; dev = torch.device("cuda"); H.configure_runtime(); SD, RMS, N = .1, .03, torch.distributions.Normal(0., 1.)
C = torch.load(d + "/ckpt_ep49.pt", map_location=dev, weights_only=False); a = C["args"]; g = a["gamma"]
q = H.WorthNet(17, 6, a["q_width"]).to(dev); q.load_state_dict(C["worth"]); q.requires_grad_(False)
act = H.ActorNet(17, 6, a["act_width"]).to(dev); act.load_state_dict(C["actor"]); act.requires_grad_(False)
om, os_ = C["obs_mean"], C["obs_std"]; nz = lambda s: ((s - om) / os_).clamp(-10, 10); m = lambda s: act(s, om, os_); Q = lambda s, u: q.net(torch.cat([nz(s), u], -1))[..., 0]
def slope(s):
    with torch.enable_grad(): u = m(s).detach().requires_grad_(True); return torch.autograd.grad(Q(s, u).sum(), u)[0]
env = H.make_mujoco_vector_env("HalfCheetah-v4", H.N_EPS, num_threads=2)
def lives(mean):
    o = []
    for j in range(4):
        gen = torch.Generator(device=dev).manual_seed(900 + j)
        o.append(H.rollout_policy(env, [200 + 10 * j + i for i in range(H.N_EPS)], lambda s: (mean(s) + SD * torch.randn((len(s), 6), generator=gen, device=dev)).clamp(-1, 1), dev))
    return [torch.cat([x[i] for x in o]) for i in range(4)], torch.cat([torch.as_tensor(x[4], dtype=torch.float64).reshape(-1) for x in o]) / 1000
(X, U, P, Y), r0 = lives(m); M = m(X); b = slope(X); eta = H.match_plain_eta(M, b, RMS)
up, dn = (lives(lambda s, k=k: m(s) + k * eta * slope(s))[1] for k in (1, -1))
with torch.no_grad():
    lo, hi = (-1 - M) / SD, (1 - M) / SD
    sc = torch.where(U >= 1, N.log_prob(hi).exp() / N.cdf(-hi).clamp_min(1e-30), torch.where(U <= -1, -N.log_prob(lo).exp() / N.cdf(lo).clamp_min(1e-30), (U - M) / SD)) / SD
    s = (sc * eta * b).sum(-1).double()
    torch.manual_seed(0); z = torch.randn(16, len(Y), 6, device=dev) * SD; mean_q = lambda S: torch.stack([Q(S, (m(S) + e).clamp(-1, 1)) for e in torch.cat([z, -z])]).mean(0).double()
    v = mean_q(X); qa = Q(X, U).double(); de = P.double() - C["rho"] + g * mean_q(Y) - qa
    told = s * (qa - v); E = 20; S_, D_ = s.view(E, 1000), (de - de.mean()).view(E, 1000)
    def c(n):  # per episode
        k = torch.nn.functional.pad(D_.cumsum(1), (1, 0)); e = (torch.arange(1000, device=dev) + n).clamp_max(1000); return (S_ * (k[:, e] - k[:, :1000])).mean(1)
    f = lambda x: f"{float(x.mean()):+.3f}±{float(x.std() / math.sqrt(len(x))):.3f}"
    print(f"{name:14s} pay {float(r0.mean()):.2f} | true {f((up - dn) / 2)} bend {f((up + dn) / 2 - r0)} up {f(up - r0)} | told {f(told.view(E, 1000).mean(1))} | " + " ".join(f"c({n}) {f(c(n))}" for n in (1, 8, 32, 128)) + f" | sd miss {float(de.std()):.2f}", flush=True)
w = SummaryWriter(f"runs/HalfCheetah-v4__advice_{name}__1__{int(time.time())}"); w.add_scalar("advice/true", float((up - dn).mean() / 2), 0); w.add_scalar("advice/told", float(told.mean()), 0); w.close(); env.close()
