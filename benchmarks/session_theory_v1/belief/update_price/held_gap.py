"""Where does the gap between told and true gain on the new walk sit?  (simulator = measurement only)

With q_m = V + rho, on any walk:  mean realised one-turn advantage = pay - rho - (1-g) mean V + ends.
So  (told_new + e_new) - true gain  =  e_held  +  [realised-held identity terms]:
   e_held  = critic's mean one-turn miss on the held way's OWN walk (its own acts)
   drift   = (1-g)(Vbar_held - Vbar_new) : worse places a discount does not charge for
   ends    = the rest (start/end of the episode)
Runs g=.99 and g=1 (average pay) for class F and T at 50k rows.
"""
import sys, time, math, torch
sys.path[:0] = ["/var/tmp/oab/neon", "/home/marvin/Documents/repositories/cleanrl"]
import held_way_step_and_doubt as H
from torch.utils.tensorboard import SummaryWriter

life = int(sys.argv[1]); nm = H.LIVES[life]; dev = torch.device("cuda"); H.configure_runtime()
rd = f"/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_{nm}_s1_std0.1"
L = torch.load(f"{rd}/life_rows.pt", map_location="cpu", weights_only=False); n = 50_000
S, A, R, Sn = (L[k][:n].float().to(dev) for k in ("S", "A", "R", "Sn"))
om, os_ = S.mean(0), S.std(0).clamp_min(1e-4); nz = lambda x: ((x - om) / os_).clamp(-10., 10.)
C = torch.load(f"{rd}/ckpt_ep49.pt", map_location="cpu", weights_only=False)
oa, sa = C["obs_mean"].to(dev).float(), C["obs_std"].to(dev).float()
act = H.ActorNet(17, 6, C["args"]["act_width"]).to(dev); act.load_state_dict(C["actor"]); act.requires_grad_(False)
m = lambda ob: act(ob, oa, sa)
env = H.make_mujoco_vector_env("HalfCheetah-v4", H.N_EPS, num_threads=2); seeds = [101, 102, 103, 104, 105]
Sh, Ah, Rh, Snh, ret_m = H.rollout_policy(env, seeds, m, dev)
w = SummaryWriter(f"runs/HalfCheetah-v4__held_gap_{nm}__1__{int(time.time())}"); k = 0
with torch.no_grad(): Mh, Mtr, Mtrn = m(Sh), m(S), m(Sn)

def walk(cls, S0, A0, R0, S1):
    """mean told, mean realised, mean own-act worth, ends, for one set of episodes."""
    with torch.no_grad():
        x, y = nz(S0), nz(S1); qm = H.eval_q(cls, x, m(S0)).double(); qa = H.eval_q(cls, x, A0).double()
        if cls["kind"] == "F":
            v1 = H.eval_q(cls, y, m(S1)).double(); v0 = qm; rl = R0.double() + H.GAMMA * v1 - cls["rho"] - qm
        else:
            v1 = cls["vnet"](y).double().reshape(-1); v0 = cls["vnet"](x).double().reshape(-1); rl = R0.double() + H.GAMMA * v1 - qm
        return float((qa - qm).mean()), float(rl.mean()), float(v1.mean()), float((v1 - v0).mean())

for g in (0.99, 1.0):
    H.GAMMA = g
    for cls in (H.fit_class_F(nz(S), A, nz(Sn), Mtrn, R, dev, seed=10 + life), H.fit_class_T(nz(S), A, nz(Sn), Mtr, R, dev, seed=20 + life)):
        _, e_h, vh, endh = walk(cls, Sh, Ah, Rh, Snh)
        print(f"[{nm} g={g} {cls['kind']}] pay_m={float(ret_m.mean())/1000:.3f} rho={cls['rho']:.3f} e_held={e_h:+.3f} Vbar_held={vh:+.1f} ends={endh:+.3f}", flush=True)
        b, d, _ = H.newton_dir_and_stats(cls, nz(Sh), Mh, chunk=512)
        for mode, t in (("newt", .125), ("plain", .03), ("plain", .1)):
            sc = t if mode == "newt" else H.match_plain_eta(Mh, b, t)
            Sx, Ax, Rx, Sy, ret = H.rollout_policy(env, seeds, lambda ob: H.step_act_fn(cls, act, oa, sa, om, os_, mode, sc, ob), dev)
            dr = (ret - ret_m) / 1000; told, real, vn, endn = walk(cls, Sx, Ax, Rx, Sy)
            tg = float(dr.mean()); se = float(dr.std(ddof=1)) / math.sqrt(len(dr))
            print(f"   {mode:5s} {t:.3f} true={tg:+.3f}±{se:.3f} told={told:+.3f} e_new={real-told:+.3f} | gap={real-tg:+.3f} = e_held {e_h:+.3f} + drift {(1-g)*(vh-vn):+.3f} + ends {endn-endh:+.3f} | told-true={told-tg:+.3f}", flush=True)
            w.add_scalar("gap/true", tg, k); w.add_scalar("gap/told", told, k); w.add_scalar("gap/gap", real - tg, k); k += 1
w.close(); env.close()
