"""How do a critic's one-turn misses hang together along turns it has not yet learnt from?  Critic and rule saved at 50,000 turns, rows 50,000..52,000 (no simulator).
delta = r - rho + g E_p q(s', .) - q(s, a), E_p over 64 draws in opposite pairs. If worth errors (P) and act errors (B) go their own ways:
lag 0 = (1 + g^2) P + B, lag 1 = -g P, further lags flat (a common error of rho)."""
import glob, sys, torch
sys.path.insert(0, "/home/marvin/Documents/repositories/cleanrl")
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet
dev = torch.device("cuda"); L = [1, 2, 3, 4, 8, 16, 32, 64]
print(f"{'life':28s} {'sd':>5s} {'mean':>6s} | covariance over lag 0, lags {L} | Var of summed miss / n / lag 0 at n = 1, 8, 32, 128")
for d in sorted(glob.glob("/var/tmp/oab/lead/one_life_windows_v3_windows_v3_*_s1_std0.1") + glob.glob("/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_nudge?_s1_std0.1")):
    try: C = torch.load(d + "/ckpt_ep49.pt", map_location=dev, weights_only=False); R = torch.load(d + "/life_rows.pt", map_location=dev, weights_only=False)
    except FileNotFoundError: continue
    a = C["args"]; q = WorthNet(17, 6, a["q_width"]).to(dev); q.load_state_dict(C["worth"]); m = ActorNet(17, 6, a["act_width"]).to(dev); m.load_state_dict(C["actor"])
    om, os_ = C["obs_mean"], C["obs_std"]; nz = lambda s: ((s - om) / os_).clamp(-10, 10); g = a["gamma"]; t = slice(C["step"], C["step"] + 2000)
    S, A, P, Y = (R[k][t].float() for k in ("S", "A", "R", "Sn")); torch.manual_seed(0)
    with torch.no_grad():
        z = torch.randn(32, 2000, 6, device=dev) * a["act_std"]; e = torch.cat([z, -z]); acts = (m(Y, om, os_) + e).clamp(-1, 1)
        v = q.net(torch.cat([nz(Y).expand(64, -1, -1), acts], -1))[..., 0].mean(0); x = (P - C["rho"] + g * v - q.net(torch.cat([nz(S), A], -1))[..., 0]).view(2, 1000)
    c = lambda y, l: (y[:, : 1000 - l] * y[:, l:]).mean(); mu = x.mean(); y = x - x.mean(1, True); c0 = c(y, 0)
    vs = [y[:, : 1000 // n * n].reshape(-1, n).sum(1).square().mean() / n / c0 for n in (1, 8, 32, 128)]
    print(f"{d.split('lives_')[-1].split('one_life_windows_v3_')[-1][:-11]:28s} {c0.sqrt():5.2f} {mu:+6.2f} | " + " ".join(f"{c(y, l) / c0:+.2f}" for l in L) + " | " + " ".join(f"{k:.2f}" for k in vs))
