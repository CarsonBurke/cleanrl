"""A held uncertainty about the rule's own value, from the lived rows alone: does its slope lift the actor where TD7's critic's does not?

better_act_worth.py: 10,000 rows in, small single acts toward the same life's later rule pay about 10 a turn (life 0), and TD7's critic gives that direction the wrong sign.
Here the value Q of the CURRENT rule pi is one Gaussian unknown, read by every lived row at once through what a value must satisfy (the body is without chance):
    pay_t = Q(x_t, a_t) - .99 Q(x_t+1, pi(x_t+1)) + misfit.
Prior: a constant + a function of the place + a function of place and act (Matern 3/2, one length an input). Lengths, sizes and the misfit's size are what makes the pays of rows 6,000 to 9,999 likeliest. No target nets, no replay, no drawn rows, no world model.
The actor's direction is the gradient of the mean of Q(x, pi(x)) over the 10,000 lived places. Worth measured as in Neon's grad_shift_worth.py (same places, noise, sizes, random reference); that file's code is reused here.
Set before running, at size .05 on places ep10, in units of random shifts (TD7's critic there: +.1/-.79; one-step belief + critic: about +.9/+.32):
  above 1.5 in both lives -> build on it. Below .5 in either life -> the evidence read this way does not hold the direction, or the prior is wrong. Between -> undecided. Standard errors alone prove nothing: nearly every random shift is over 2 of them.
Usage: value_memory_worth.py LIFE
"""
import sys, os, math, time, copy
import numpy as np
import torch
import gymnasium as gym
import mujoco
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime
configure_runtime()
# Full precision FP32 everywhere as specified!
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from cleanrl.shared.hc_lives import Life, _library
from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net

FOLDER = "benchmarks/session_theory_v1/belief/update_price/"
LEAK = "/var/tmp/oab/leak/"
NEON = "/var/tmp/oab/neon/"
life = int(sys.argv[1])
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
H = 200
N_STATES = 256
DRAWS = 4
N_RAND_PAIRS = 15
THREADS = 6
STD = 0.1
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256  # 136,192
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12  # 214,028
EPS_LIST = (0.02, 0.05, 0.10)
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__value_memory_worth_life{life}__1__{int(begun)}")

# --- Load saved data (same 10,000-row rule, critic, lives, and 16k replayed rules)
kept16 = torch.load(NEON + "varied_rules_16000.pt", weights_only=False, map_location="cpu")
kept11 = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu")
o_loc = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False, map_location="cpu")
v_data = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")
rows = v_data["rows"][life].double()
rows_10k = rows[:N_ROWS]
rule0_np = kept11["rules"][10][life].copy()
assert len(rule0_np) == ENC_LEN + ACT_LEN
# Verify rule 10 from kept16 matches kept11!
r10_diff = float(np.abs(kept16["rules"][10][life] - rule0_np).max())
print(f"== life {life}: value_memory_worth | rule10 replay max diff = {r10_diff:.2e} | kept16 same={kept16['same'][life]}", flush=True)

pay_want = np.eye(18, dtype=np.float32)[0]
logit_std = math.atanh((math.log(STD) + 5.0) / 2.5 - 1.0)

def make_spread_policy(p_np):
    p = p_np.copy()
    head = p[-257 * 12:].reshape(257, 12)
    head[:256, 6:] = 0.0
    head[256, 6:] = logit_std
    return p

rule0_spread_np = make_spread_policy(rule0_np)

# Exact same two unseen place sets as rule_dir_worth.py (identical rng seed 1234 + life!)
rng_states = np.random.default_rng(1234 + life)
ep10_at = 10000 + np.sort(rng_states.choice(1000, size=N_STATES, replace=False))
at_pool = o_loc["at"].numpy()
ep10_49_at = at_pool[np.sort(rng_states.choice(len(at_pool), size=N_STATES, replace=False))]
PLACE_SETS = {
    "ep10": (rows[ep10_at, :17].numpy().astype(np.float64), (ep10_at - 10000) // 100),   # 10 contiguous 100-step blocks in ep10
    "ep10_49": (rows[ep10_49_at, :17].numpy().astype(np.float64), ep10_49_at // 1000),   # 40 episodes 10..49
}

# --- Differentiable full-precision FP32 actor + TD7 critic
want_vec_gpu = torch.tensor(pay_want, device=dev, dtype=torch.float32)

def policy_forward_diff(w_full, s_gpu):
    """Differentiable policy mean action (B, 6) from flat policy_np vector w_full (350,220,)."""
    at = 0
    norm = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    elu, relu = torch.nn.functional.elu, torch.relu
    want = want_vec_gpu.expand(len(s_gpu), 18)
    def dense(z, inp, out):
        nonlocal at
        W = w_full[at:at + inp * out].view(inp, out)
        b = w_full[at + inp * out:at + (inp + 1) * out]
        at += (inp + 1) * out
        return z @ W + b
    z = norm(dense(elu(dense(elu(dense(s_gpu, 17, 256)), 256, 256)), 256, 256))
    y = norm(dense(torch.cat([s_gpu, want], 1), 35, 256))
    y = relu(dense(relu(dense(torch.cat([y, z, want], 1), 530, 256)), 256, 256))
    pre = dense(y, 256, 12)[:, :6]
    assert at == len(w_full)
    return pre.tanh()

shapes = layouts(17, 6, 18, 256, 256)
nets = {q: views(kept11["nets"][q].to(dev), shapes[kind][0], members)
        for q, kind, members in (("fixed_encoder", "encoder", 2), ("critic", "critic", 4))}

def Q_td7_diff(s_g, a_g):
    """Differentiable TD7 twin-mean Q(s, a) in FP32."""
    x2, y2 = s_g[None].expand(2, -1, -1), a_g[None].expand(2, -1, -1)
    w = torch.zeros(*x2.shape[:2], 18, device=dev, dtype=torch.float32)
    w[..., 0] = 1.0
    e = nets["fixed_encoder"]
    z = zs_net(e, x2)
    return critic_net(nets["critic"], x2, y2, zsa_net(e, z, y2), z, w)[life, :, :, 0].mean(0)

# --- Shift (1): critic_grad = grad_{w_actor} mean_{s in rows[0:10000]} Q_TD7(s, pi(s; w_actor))
s_10k_gpu = rows_10k[:, :17].float().to(dev)
w_enc_const = torch.tensor(rule0_np[:ENC_LEN], device=dev, dtype=torch.float32)
w_act_param = torch.tensor(rule0_np[ENC_LEN:], device=dev, dtype=torch.float32, requires_grad=True)

q_sum = torch.zeros((), device=dev, dtype=torch.float32)
w_full_param = torch.cat([w_enc_const, w_act_param])
for bs in s_10k_gpu.split(2000):
    a_b = policy_forward_diff(w_full_param, bs)
    q_sum = q_sum + Q_td7_diff(bs, a_b).sum()
(q_sum / N_ROWS).backward()
g_critic_act = w_act_param.grad.detach().clone()
# Zero out log_std columns (last 257*12 floats, cols 6:12)
g_critic_act[-257 * 12:].view(257, 12)[:, 6:] = 0.0
g_critic_full = np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), g_critic_act.cpu().numpy()])
print(f"   computed (1) critic_grad: norm={float(g_critic_act.norm()):.4e}; {time.time()-begun:.1f}s", flush=True)

# --- The value as one Gaussian unknown
w_full_const = torch.tensor(rule0_np, device=dev, dtype=torch.float32)
with torch.no_grad(): pi_of = lambda s: policy_forward_diff(w_full_const, s.float()).double()
R = rows[:11000].to(dev); X0, A0, X1, PAY = R[:, :17], R[:, 17:23], R[:, 23:40], R[:, 57]
with torch.no_grad(): A1 = pi_of(X1); AP = pi_of(X0)
cx, sx = X0[:10000].mean(0), X0[:10000].std(0); unit = lambda x, a: torch.cat([(x - cx) / sx, a], 1); Z0, Z1, ZP = unit(X0, A0), unit(X1, A1), unit(X0, AP)

def matern(a, b):
    r = (3 * ((a.square().sum(1)[:, None] + b.square().sum(1)[None] - 2 * a @ b.T).clamp(min=1e-14))).sqrt(); return (1 + r) * (-r).exp()

def kernel(th, a, b):
    """constant + place + place and act"""
    lp, lb, size = th[:17].exp(), th[17:40].exp(), th[40:43].exp(); return size[0] + size[1] * matern(a[:, :17] / lp, b[:, :17] / lp) + size[2] * matern(a / lb, b / lb)

def gram(th, i):
    a, b = Z0[i], Z1[i]; k01 = kernel(th, a, b); return kernel(th, a, a) - G * (k01 + k01.T) + G * G * kernel(th, b, b)

def nll(th, i):
    K = gram(th, i); K = K + (th[43].exp() + 1e-8) * torch.eye(len(i), device=dev, dtype=dd); C = torch.linalg.cholesky(K); e = torch.linalg.solve_triangular(C, PAY[i][:, None], upper=False); return (.5 * e.square().sum() + C.diagonal().log().sum()) / len(i)

v = PAY[:10000].var().item(); th = torch.cat([torch.full((17,), math.log(4.)), torch.full((17,), math.log(4.)), torch.full((6,), math.log(1.5)), torch.tensor([math.log(100 * v + 1), math.log(10 * v), math.log(v), math.log(.1 * v)])]).to(dev, dd).requires_grad_()
opt = torch.optim.Adam([th], .06); pick = torch.arange(6000, 10000, device=dev)
for step in range(140):
    part = pick[(step % 2) * 2000 : (step % 2) * 2000 + 2000]; opt.zero_grad(); l = nll(th, part); l.backward(); opt.step()
    if step % 20 < 2 and step % 2 == 0: print(f"   likelihood step {step}: {l.item():.4f}; {time.time() - begun:.0f}s", flush=True)
th = th.detach(); print("   lengths, place alone:", [round(x, 1) for x in th[:17].exp().tolist()], "\n   lengths, place and act:", [round(x, 1) for x in th[17:40].exp().tolist()], "\n   sizes (constant, place, place and act), misfit, against the pays' variance:", [round(x / v, 3) for x in th[40:].exp().tolist()], flush=True)
with torch.no_grad():
    i = torch.arange(10000, device=dev); K = gram(th, i); K.diagonal().add_(th[43].exp() + 1e-8); C = torch.linalg.cholesky(K); del K; alpha = torch.cholesky_solve(PAY[i][:, None], C)[:, 0]; del C
def value(z): return (kernel(th, z, Z0[:10000]) - G * kernel(th, z, Z1[:10000])) @ alpha
with torch.no_grad():
    j = torch.arange(10000, 11000, device=dev); told = value(Z0[j]) - G * value(Z1[j]); print(f"   unseen episode 10: pay foretold through the value, squared error over variance {((told - PAY[j]).square().mean() / PAY[j].var()).item():.3f}")
    ret = torch.zeros(1000, dtype=dd, device=dev); run = value(Z0[10999:11000])[0]
    for t in reversed(range(1000)): run = PAY[10000 + t] + G * run; ret[t] = run
    q, qt = value(Z0[j]), Q_td7_diff(X0[j].float(), A0[j].float()).double(); c = lambda a: torch.corrcoef(torch.stack([a[:700], ret[:700]]))[0, 1].item(); print(f"   its return as lived (mean {ret[:700].mean():.1f}): this value says {q[:700].mean():.1f}, correlation {c(q):.2f}; TD7's critic says {qt[:700].mean():.1f}, correlation {c(qt):.2f}", flush=True)
late = v_data; lay = shapes; w50 = np.concatenate([x[life].flatten().numpy() for x in views(late["fixed_encoder"], lay["encoder"][0], 2)[:6] + views(late["actor"], lay["actor"][0], 2)])
slopes = []
for zb in ZP[:11000].split(500): x = zb[:, 17:].clone().requires_grad_(); slopes.append(torch.autograd.grad(value(torch.cat([zb[:, :17], x], 1)).sum(), x)[0].detach())
slopes = torch.cat(slopes)
with torch.no_grad(): dw = policy_forward_diff(torch.tensor(w50, device=dev), X0[10000:11000].float()).double() - AP[10000:11000]
g = slopes[10000:11000]; told_w = (g * dw).sum(1); print(f"   toward the rule of row 50,000, at episode 10's places: slope {told_w.mean():+.2f}+-{told_w.view(10, 100).mean(1).std() / 10**.5:.2f} a turn (true, undiscounted, from better_act_worth.py; TD7's critic says -.61 / -1.98), cosine {(told_w.sum() / g.norm() / dw.norm()).item():+.3f}", flush=True)
p2 = torch.tensor(rule0_np[ENC_LEN:], device=dev, dtype=torch.float32, requires_grad=True); loss = sum((policy_forward_diff(torch.cat([w_enc_const, p2]), bs) * gb.float()).sum() for bs, gb in zip(s_10k_gpu.split(2000), slopes[:10000].split(2000))) / N_ROWS; loss.backward()
g_val = p2.grad.detach().clone(); g_val[-257 * 12:].view(257, 12)[:, 6:] = 0; g_value_full = np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), g_val.cpu().numpy()])
print(f"   cosine of its actor gradient with TD7's {float((g_val * g_critic_act).sum() / g_val.norm() / g_critic_act.norm()):+.3f}; {time.time() - begun:.0f}s", flush=True)

def clean_diff(p_later):
    d = (p_later - rule0_np).astype(np.float32).copy()
    d[-257 * 12:].reshape(257, 12)[:, 6:] = 0.0
    return d
CANDIDATES = {"value_memory": g_value_full, "later_rule_50": clean_diff(w50)}

# --- Calibrate every direction so average rms(pi(s; w +- alpha*d) - pi(s; w)) == eps on the 10,000 lived states
with torch.no_grad():
    a0_10k = policy_forward_diff(w_full_const, s_10k_gpu)

@torch.no_grad()
def calibrate_alpha(d_np, eps):
    d_g = torch.tensor(d_np, device=dev, dtype=torch.float32)
    def rms_pair(sc):
        ap = policy_forward_diff(w_full_const + sc * d_g, s_10k_gpu)
        am = policy_forward_diff(w_full_const - sc * d_g, s_10k_gpu)
        return float((0.5 * ((ap - a0_10k).square().mean() + (am - a0_10k).square().mean())).sqrt().item())
    # Start scale using small probe
    dn = float(d_g.norm().item())
    if dn < 1e-18:
        return 0.0
    lo, hi = 0.0, eps / max(dn * 1e-2, 1e-6)
    while rms_pair(hi) < eps and hi < 1e8:
        hi *= 2.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if rms_pair(mid) < eps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

alphas_cand = {(nm, eps): calibrate_alpha(d_np, eps) for nm, d_np in CANDIDATES.items() for eps in EPS_LIST}
print(f"   calibrated all shift scales at {time.time()-begun:.1f}s", flush=True)

# --- Exact full-precision C cleanrl_live simulator for ALL rules!
body = gym.make("HalfCheetah-v4").unwrapped
body.reset(seed=0)
model = body.model
frame_skip = body.frame_skip
energy = copy.deepcopy(model)
energy.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
POOL_C = N_STATES * DRAWS
data_c = [mujoco.MjData(model) for _ in range(POOL_C)]
scratch_c = [mujoco.MjData(energy) for _ in range(POOL_C)]

def eval_policy_c(policy_spread_np, places_arr, noise_all):
    m = POOL_C
    pays = np.zeros((m, H), dtype=np.float64)
    ends = np.zeros((2, m, 17), dtype=np.float64)
    pl_wide = np.repeat(places_arr, DRAWS, axis=0)
    for i in range(m):
        mujoco.mj_resetData(model, data_c[i])
        data_c[i].qpos[1:] = pl_wide[i, :8]
        data_c[i].qvel[:] = pl_wide[i, 8:]
    lives = (Life * m)()
    for i, l in enumerate(lives):
        l.model, l.data, l.energy_model, l.scratch = model._address, data_c[i]._address, energy._address, scratch_c[i]._address
        l.wants, l.first, l.final = pay_want.ctypes.data, ends[0, i].ctypes.data, ends[1, i].ctypes.data
        l.steps, l.frame_skip = H, frame_skip
        l.obs, l.positions, l.act, l.want, l.zs, l.hidden = 17, 0, 6, 18, 256, 256
        l.policy, l.noise, l.rewards = policy_spread_np.ctypes.data, noise_all[i].ctypes.data, pays[i].ctypes.data
    _library().cleanrl_live(lives, m, THREADS)
    return pays.reshape(N_STATES, DRAWS, H)

rng_noise = np.random.default_rng(777 + life)
noise_all = rng_noise.standard_normal((POOL_C, H, 6), dtype=np.float32)
disc = G ** np.arange(H)

def cluster_mean_se(per_place_vals, clusters):
    """Exact cluster-robust mean and SE across episode/block clusters (matching acts_worth.py)."""
    uniq = np.unique(clusters)
    n_tot = len(per_place_vals)
    mean_v = float(per_place_vals.mean())
    c_sums = np.array([(per_place_vals - mean_v)[clusters == u].sum() for u in uniq]) / n_tot
    G_c = len(uniq)
    se = float(np.sqrt(G_c / max(G_c - 1, 1) * np.sum(c_sums ** 2)))
    return mean_v, se

results = dict(life=life, summary={})

for ps_name, (places_arr, clusters) in PLACE_SETS.items():
    se_kind = "ep-SE (40 eps)" if ps_name == "ep10_49" else "block-SE (10 blocks)"
    base_ret = (eval_policy_c(rule0_spread_np, places_arr, noise_all) * disc).sum(-1)  # (256, 4)
    print(f"\n=== life {life} | {ps_name} | base 200-step ret = {base_ret.mean():.2f} ({se_kind}) ===", flush=True)

    old = torch.load(f"{NEON}grad_shift_worth_life{life}.pt", weights_only=False)["summary"]; rand_rms = {e: old[(ps_name, "1_critic_grad", e)]["rand_rms"] for e in EPS_LIST}  # the same places, noise and sizes
    # 2. Evaluate the candidate shifts at all 3 sizes
    for nm, d_np in CANDIDATES.items():
        gains_plus = {}
        print(f"   -- {nm} --", flush=True)
        for eps in EPS_LIST:
            al = alphas_cand[(nm, eps)]
            rp = (eval_policy_c(make_spread_policy(rule0_np + al * d_np), places_arr, noise_all) * disc).sum(-1) - base_ret  # (256, 4)
            rm = (eval_policy_c(make_spread_policy(rule0_np - al * d_np), places_arr, noise_all) * disc).sum(-1) - base_ret  # (256, 4)
            dp_pl = rp.mean(axis=1)               # (256,)
            dm_pl = rm.mean(axis=1)               # (256,)
            odd_pl = 0.5 * (dp_pl - dm_pl)        # (256,)
            even_pl = 0.5 * (dp_pl + dm_pl)       # (256,)
            gp, sep = cluster_mean_se(dp_pl, clusters)
            gm, sem = cluster_mean_se(dm_pl, clusters)
            go, seo = cluster_mean_se(odd_pl, clusters)
            ge, see = cluster_mean_se(even_pl, clusters)
            z_o = go / max(seo, 1e-12)
            in_rand = go / rand_rms[eps]
            se_in_rand = seo / rand_rms[eps]
            gains_plus[eps] = gp
            tag_v = ""
            if eps == 0.05:
                tag_v = " -> >+2SE" if z_o > 2.0 else (" -> <-2SE (WRONG SIGN!)" if z_o < -2.0 else " -> WITHIN 2SE OF 0")
            print(f"      eps={eps:.2f}: +v {gp:+7.2f}+-{sep:4.2f} | -v {gm:+7.2f}+-{sem:4.2f} | SLOPE {go:+7.2f}+-{seo:4.2f} ({in_rand:+5.2f}+-{se_in_rand:4.2f} rand_rms, z={z_o:+5.2f}) | even {ge:+6.2f}+-{see:4.2f}{tag_v}", flush=True)
            log.add_scalar(f"{ps_name}/{nm}_slope_eps{int(eps*100)}", go, life)
            log.add_scalar(f"{ps_name}/{nm}_slope_in_rand_eps{int(eps*100)}", in_rand, life)
            log.add_scalar(f"{ps_name}/{nm}_gain_plus_eps{int(eps*100)}", gp, life)
            results["summary"][(ps_name, nm, eps)] = dict(gp=gp, sep=sep, gm=gm, sem=sem, go=go, seo=seo, z=z_o, in_rand=in_rand, se_in_rand=se_in_rand, ge=ge, rand_rms=rand_rms[eps])
        peak_eps = max(EPS_LIST, key=lambda e: gains_plus[e])
        print(f"      +v peak along (0.02, 0.05, 0.10): eps={peak_eps:.2f} (gain={gains_plus[peak_eps]:+.2f}; curve: " +
              ", ".join(f"{e:.2f}:{gains_plus[e]:+.2f}" for e in EPS_LIST) + ")", flush=True)

r = results["summary"][("ep10", "value_memory", .05)]["in_rand"]; print(f"\nPRESET, life {life}: {r:+.2f} random shifts -> {'above 1.5' if r > 1.5 else 'below .5' if r < .5 else 'between'}; {time.time() - begun:.0f}s")
torch.save(dict(results, th=th.cpu(), alpha=alpha.cpu(), direction=g_value_full), f"/var/tmp/oab/leak/value_memory_{life}.pt"); log.close()
