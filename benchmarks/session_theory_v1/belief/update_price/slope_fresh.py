"""slope_readings.py: no reading of the 10,000 lived rows tells the rule's true slopes (correlations of .3 at most, against .5 to .98 if noise alone were the limit). Is it because those rows were lived by OTHER, older rules?

The same readings on rows the current rule lives itself: 100 episodes of 1,000 turns from fresh starts, acts with the same spread of .1. The simulator makes these rows; this is a measurement of what is missing, not a method.
If the correlations rise to "at best" with 10 episodes (the same number of rows), the age of the rows was the fault. If long readings (k = 50, 200) rise and short ones don't, the value V is the other fault: long ones need it least.
100 episodes check the identity itself: k = 200 must come near 1. "own V": a value fitted to these same rows' own pays (ridge on 1,000 random tanh features of the place, return cut at 200 turns), each half of the episodes read with the other half's fit.
Last part, "body known": at 6,000 of those places the slope of [pay + .99 V(landing)] in the act, the landing taken from the simulator (16 pairs of departures of the same spread .1, so the same smoothed slope as above without its chance).
It asks what knowing the body for ONE turn would save in rows, for three values: TD7's, own from 10 episodes, own from 100. A value fitted on the very episodes whose places are asked is marked by nothing: the 10-episode one is asked at the other half's places too.
"old rows": the 9,000 lived rows of slope_readings.py read with these same values: by their own departures from the rule that lived them (k = 1), and with the body known, at the CURRENT rule's act on their places.
If the right value (own, 100) makes the old rows good, only the value ages. If not, the places or the acts of old rows are at fault too.
SPREAD: live the fresh rows with another spread of the acts and stop after the first table. With an exact value the spread drops out of one row's information about a slope; an error e of the value adds e^2 / spread^2.
So told before running: with values this wrong, wider acts (.2, .4) should tell the slopes better from the same 10 episodes, and .05 worse, until the bend spoils it. The bank's true slopes stay those of spread .1.
Usage: slope_fresh.py LIFE [SPREAD]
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
life, STD = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else .1
dev = "cuda"
dd = torch.double
N_ROWS = 10000
G = 0.99
H = 200
N_STATES = 512
DRAWS = 1
N_RAND_PAIRS = 15
THREADS = 7
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256  # 136,192
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12  # 214,028
EPS, M = .05, 100
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__slope_fresh_life{life}_spread{STD}__1__{int(begun)}")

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
print(f"== life {life}: slope_bank | rule10 replay max diff = {r10_diff:.2e} | kept16 same={kept16['same'][life]}", flush=True)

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
ep10_at = 10000 + np.sort(rng_states.choice(1000, size=256, replace=False))
at_pool = o_loc["at"].numpy()
ep10_49_at = at_pool[np.sort(rng_states.choice(len(at_pool), size=256, replace=False))]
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

w_full_const = torch.tensor(rule0_np, device=dev, dtype=torch.float32)
with torch.no_grad(): a0_10k = policy_forward_diff(w_full_const, s_10k_gpu)
def change(m):
    """the m-th change: its weights, scaled so that both signs move the acts by EPS on the 10,000 lived places"""
    d = np.random.default_rng([2718, m]).standard_normal(ACT_LEN).astype(np.float32); d[-257 * 12:].reshape(257, 12)[:, 6:] = 0; d = np.concatenate([np.zeros(ENC_LEN, dtype=np.float32), d]); g = torch.tensor(d, device=dev); lo, hi = 0., .02
    with torch.no_grad():
        size = lambda c: sum((policy_forward_diff(w_full_const + h * c * g, s_10k_gpu[::5]) - a0_10k[::5]).square().mean() for h in (1, -1)).div(2).sqrt().item()
        while size(hi) < EPS: hi *= 2
        for _ in range(16): c = .5 * (lo + hi); lo, hi = (c, hi) if size(c) < EPS else (lo, c)
    return c * d
bank = torch.load(f"/var/tmp/oab/leak/slope_bank_{life}.pt", weights_only=False); true = np.stack([bank["true"][:, :256].mean(1), bank["true"][:, 256:].mean(1)])
from mujoco import rollout as mj_rollout
from concurrent.futures import ThreadPoolExecutor
E, T = 100, 1000; body = gym.make("HalfCheetah-v4").unwrapped; model, SKIP, dt = body.model, body.frame_skip, body.dt; TH = 4; datas, pool = [mujoco.MjData(model) for _ in range(TH)], ThreadPoolExecutor(TH); dice = np.random.default_rng(99 + life)
state = np.concatenate([dice.uniform(-.1, .1, (E, 9)), .1 * dice.standard_normal((E, 9))], 1); state[:, :9] += body.init_qpos; cut = np.linspace(0, E, TH + 1).astype(int); S, DEP, P, MEAN = (torch.empty(T + 1, E, 17, device=dev), torch.empty(T, E, 6, device=dev), torch.empty(T, E, device=dev, dtype=dd), torch.empty(T + 1, E, 6, device=dev))
with torch.no_grad():
    for t in range(T + 1):
        S[t] = torch.tensor(state[:, 1:], device=dev); MEAN[t] = policy_forward_diff(w_full_const, S[t])
        if t == T: break
        act = (MEAN[t] + STD * torch.tensor(dice.standard_normal((E, 6)), device=dev, dtype=torch.float32)).clamp(-1, 1); DEP[t] = act - MEAN[t]; u = act.double().cpu().numpy()
        new = np.concatenate(list(pool.map(lambda j: mj_rollout.rollout(model, datas[j], state[cut[j] : cut[j + 1]], np.repeat(u[cut[j] : cut[j + 1], None], SKIP, 1))[0][:, -1].copy(), range(TH)))); P[t] = torch.tensor((new[:, 0] - state[:, 0]) / dt - .1 * (u**2).sum(1), device=dev); state = new
print(f"   rows lived, pay an episode {P.sum(0).mean():.0f}+-{P.sum(0).std() / E**.5:.0f}; {time.time() - begun:.0f}s", flush=True)
USE = T - 200; flat = S[:USE].reshape(-1, 17)
def td7(x): return torch.cat([Q_td7_diff(b, policy_forward_diff(w_full_const, b)).detach() for b in x.split(20000)]).double()
with torch.no_grad(): VT = td7(S.reshape(-1, 17)).view(T + 1, E)
def ret(k):
    out = torch.zeros(USE, E, device=dev, dtype=dd)
    for j in reversed(range(k)): out = P[j : j + USE] + G * out
    return out
g200 = ret(200); fmean, fstd = S[:T].reshape(-1, 17).mean(0), S[:T].reshape(-1, 17).std(0); gen = torch.Generator(dev).manual_seed(5); Wf, bf = torch.randn(17, 1000, device=dev, generator=gen) * .5, torch.randn(1000, device=dev, generator=gen) * 2; feat = lambda x: torch.cat([((x - fmean) / fstd @ Wf + bf).tanh(), torch.ones(*x.shape[:-1], 1, device=dev)], -1).double()
def own(E_used):
    V = torch.empty(T + 1, E_used, device=dev, dtype=dd); half = E_used // 2
    for fit, use in ((slice(0, half), slice(half, E_used)), (slice(half, E_used), slice(0, half))): F = feat(S[:USE, fit]).view(-1, 1001); y = g200[:, fit].reshape(-1); m = y.mean(); w = torch.linalg.solve(F.T @ F + 3e-3 * len(F) * torch.eye(1001, device=dev, dtype=dd), F.T @ (y - m)); V[:, use] = feat(S[:, use]) @ w + m
    return V
moved = torch.empty(M, USE, E, 6, device="cpu")
with torch.no_grad():
    for m in range(M): d = torch.tensor(change(m), device=dev); moved[m] = ((policy_forward_diff(w_full_const + d, flat) - policy_forward_diff(w_full_const - d, flat)) / 2).view(USE, E, 6).cpu()
print(f"   acts of the changed rules; {time.time() - begun:.0f}s", flush=True)
per = np.sqrt((true**2).mean(1))[0] / ((1 - G**H) / (1 - G)); print(f"== life {life}: correlation with the true slopes of episode 10 / of episodes 10-49")
for n in (10, 100):
    vs = {"TD7's V": VT[:, :n], "own V": own(n)}; mv = moved[:, :, :n].to(dev).double() if n <= 10 else None; g_n = g200[:, :n]; print(f"   {n} episodes: share of the 200-turn return's variance foretold by TD7's V {np.corrcoef(VT[:USE, :n].flatten().cpu(), g_n.flatten().cpu())[0, 1]**2:.2f}, by own V {np.corrcoef(vs['own V'][:USE].flatten().cpu(), g_n.flatten().cpu())[0, 1]**2:.2f}")
    for vn, V in vs.items():
        for k in (1, 5, 20, 50, 200):
            adv = ret(k)[:, :n] + G**k * V[k : k + USE] - V[:USE]; adv = adv - adv.mean(); c = DEP[:USE, :n].double() * adv[:, :, None] / STD**2
            if mv is not None: each = torch.einsum("mtej,tej->me", mv, c) / USE
            else: each = torch.stack([(moved[m].to(dev).double() * c).sum((0, 2)) / USE for m in range(M)])
            told = each.mean(1).cpu().numpy(); err = (each.var(1) / n).mean().item(); r = [np.corrcoef(told, t)[0, 1] for t in true]; size = (told @ true[0]) / (true[0] @ true[0]) * ((1 - G**H) / (1 - G))
            print(f"      {n:3d} episodes, {vn:8s} k {k:3d}: {r[0]:+.2f} / {r[1]:+.2f}, told over true {size:+.2f}, noise by episodes allows {np.sqrt(per**2 / (per**2 + err)):.2f}; spread of what followed {adv.std():.1f}", flush=True); log.add_scalar(f"correlation_{n}_episodes_{vn.split()[0]}/by_k", r[0], k)
    # the critic's slope at the current rule's places
    s = S[:USE:10, :n].reshape(-1, 17); a = policy_forward_diff(w_full_const, s).detach().requires_grad_(); g = torch.autograd.grad(Q_td7_diff(s, a).sum(), a)[0].cpu(); told = np.array([(moved[m, ::10, :n].reshape(-1, 6) * g).sum(1).mean().item() for m in range(M)]); print(f"      {n:3d} episodes, TD7's critic's slope at these places: " + " / ".join(f"{np.corrcoef(told, t)[0, 1]:+.2f}" for t in true), flush=True)
if len(sys.argv) > 2: print(f"spread {STD}; {time.time() - begun:.0f}s"); log.close(); sys.exit()
def fit(E_used):
    F = feat(S[:USE, :E_used]).view(-1, 1001); y = g200[:, :E_used].reshape(-1); m = y.mean(); w = torch.linalg.solve(F.T @ F + 3e-3 * len(F) * torch.eye(1001, device=dev, dtype=dd), F.T @ (y - m)); return lambda x: feat(x) @ w + m
values = {"TD7's V": td7, "own V, 10": fit(10), "own V, 100": fit(100)}
for where, cols in (("episodes 0-9", slice(0, 10)), ("episodes 10-99", slice(10, 100))):
    n = USE * (cols.stop - cols.start); at = torch.tensor(np.sort(np.random.default_rng(3).choice(n, 6000, replace=False)), device=dev); s = S[:USE, cols].reshape(-1, 17)[at]; mean = MEAN[:USE, cols].reshape(-1, 6)[at]; half = torch.randn(16, 6000, 6, device=dev, generator=gen); z = torch.cat([half, -half]); a = (mean + STD * z).clamp(-1, 1); A = a.reshape(-1, 6).double().cpu().numpy()
    start = np.tile(np.concatenate([np.zeros((6000, 1)), s.double().cpu().numpy()], 1), (32, 1)); c2 = np.linspace(0, len(A), TH + 1).astype(int); new = np.concatenate(list(pool.map(lambda j: mj_rollout.rollout(model, datas[j], start[c2[j] : c2[j + 1]], np.repeat(A[c2[j] : c2[j + 1], None], SKIP, 1))[0][:, -1].copy(), range(TH)))); pay = torch.tensor(new[:, 0] / dt - .1 * (A**2).sum(1), device=dev).view(32, 6000); land = torch.tensor(new[:, 1:], device=dev, dtype=torch.float32)
    mv = moved[:, :, cols].reshape(M, -1, 6)[:, at.cpu()].to(dev).double(); dep = (a - mean).double() / STD**2
    for vn, V in {"pay alone": None, **values}.items():
        q = pay + (G * V(land).view(32, 6000) if V else 0); c = (dep * (q - q.mean(0))[:, :, None]).mean(0); each = torch.einsum("mnj,nj->mn", mv, c); told = each.mean(1).cpu().numpy(); r = [np.corrcoef(told, t)[0, 1] for t in true]
        print(f"      body known, places of {where}, {vn:11s}: {r[0]:+.2f} / {r[1]:+.2f}, told over true {(told @ true[0]) / (true[0] @ true[0]) * ((1 - G**H) / (1 - G)):+.2f}", flush=True); log.add_scalar(f"body_known_{cols.start}/{vn.replace(' ', '_').replace(',', '')}", r[0], 0)
old = rows[1000:10000]; s, a_old, x1, pay1, mean_old = old[:, :17].float().to(dev), old[:, 17:23].to(dev), old[:, 23:40].float().to(dev), old[:, 57].to(dev), v_data["means"][life, 1000:10000].double().to(dev)
with torch.no_grad():
    mv = torch.stack([(policy_forward_diff(w_full_const + d, s) - policy_forward_diff(w_full_const - d, s)) / 2 for d in (torch.tensor(change(m), device=dev) for m in range(M))]).double(); mean = policy_forward_diff(w_full_const, s)
half = torch.randn(16, 9000, 6, device=dev, generator=gen); a = (mean + STD * torch.cat([half, -half])).clamp(-1, 1); A = a.reshape(-1, 6).double().cpu().numpy(); start = np.tile(np.concatenate([np.zeros((9000, 1)), s.double().cpu().numpy()], 1), (32, 1)); c2 = np.linspace(0, len(A), TH + 1).astype(int)
new = np.concatenate(list(pool.map(lambda j: mj_rollout.rollout(model, datas[j], start[c2[j] : c2[j + 1]], np.repeat(A[c2[j] : c2[j + 1], None], SKIP, 1))[0][:, -1].copy(), range(TH)))); pay = torch.tensor(new[:, 0] / dt - .1 * (A**2).sum(1), device=dev).view(32, 9000); land = torch.tensor(new[:, 1:], device=dev, dtype=torch.float32); dep = (a - mean).double() / STD**2
print(f"   old rows: the current rule's act differs from the act lived by {(mean - a_old).square().mean().sqrt():.2f} (its own spread is .1)")
for vn, V in values.items():
    adv = pay1 + G * V(x1) - V(s); adv = adv - adv.view(9, 1000).mean(1).repeat_interleave(1000); q = pay + G * V(land).view(32, 9000)
    for way, c in (("own departures", (a_old - mean_old) / STD**2 * adv[:, None]), ("body known", (dep * (q - q.mean(0))[:, :, None]).mean(0))):
        for w, cut in (("1,000-9,999", slice(0, 9000)), ("last 2,000", slice(7000, 9000))):
            told = torch.einsum("mnj,nj->mn", mv[:, cut], c[cut]).mean(1).cpu().numpy(); r = [np.corrcoef(told, t)[0, 1] for t in true]; print(f"      old rows {w:11s}, {way:14s}, {vn:11s}: {r[0]:+.2f} / {r[1]:+.2f}, told over true {(told @ true[0]) / (true[0] @ true[0]) * ((1 - G**H) / (1 - G)):+.2f}", flush=True)
print(f"{time.time() - begun:.0f}s"); log.close()
