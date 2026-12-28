"""Which reading of the 10,000 lived rows tells the actor's true slopes? Scored against slope_bank.py (100 random changes, two sets of places); no simulator here.

Every reading gives each lived row a slope in the act, c_t; its slope along a change v is the mean over rows of c_t . (change of act at x_t).
  critic         : TD7's critic, slope of Q at the rule's act
  tried, k       : (a_t - m_t) / .01 times [pay of k turns + .99^k V(x_t+k) - V(x_t)]: what followed the act's own small departure from the rule that lived the row. V is TD7's Q at the current rule's act; m_t is the mean that acted.
  tried - critic : the same with the critic's own guess for that departure taken off and its slope put back, so that the critic is only as wrong as it must be
Windows: rows 1,000 to 9,999 (row 0 to 999 are the uniform opening), the last 5,000, the last 1,000.
What to expect if the rows were lived by the current rule with a perfect V: correlation^2 = s^2 / (s^2 + v / n), s the rms true slope a turn, v / n the variance of the mean over n rows; printed as "at best". It needs no smoothness of anything, and does not get worse with more weights.
No bar: a description, to see what 10,000 rows hold. With 100 changes chance is +-.10. Many readings are shown, so one good number is not a finding. Usage: slope_readings.py LIFE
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
N_STATES = 512
DRAWS = 1
N_RAND_PAIRS = 15
THREADS = 7
STD = 0.1
ENC_LEN = (17 + 1) * 256 + 2 * (256 + 1) * 256  # 136,192
ACT_LEN = (35 + 1) * 256 + (530 + 1) * 256 + (256 + 1) * 256 + (256 + 1) * 12  # 214,028
EPS, M = .05, 100
begun = time.time()

log = SummaryWriter(f"runs/HalfCheetah-v4__slope_readings_life{life}__1__{int(begun)}")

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
S = rows[:10001, :17].float().to(dev); A = rows[:10000, 17:23].float().to(dev); X1 = rows[:10000, 23:40].float().to(dev); P = rows[:10000, 57].double().to(dev); MEAN = v_data["means"][life, :10000].float().to(dev)
with torch.no_grad():
    pi = policy_forward_diff(w_full_const, s_10k_gpu); moved = torch.stack([(policy_forward_diff(w_full_const + torch.tensor(d, device=dev), s_10k_gpu) - policy_forward_diff(w_full_const - torch.tensor(d, device=dev), s_10k_gpu)) / 2 for d in map(change, range(M))]).double()
    V, V1 = Q_td7_diff(s_10k_gpu, pi).double(), Q_td7_diff(X1, policy_forward_diff(w_full_const, X1)).double(); Qa, Qm = Q_td7_diff(s_10k_gpu, A).double(), Q_td7_diff(s_10k_gpu, torch.nan_to_num(MEAN)).double()
slope = lambda at: torch.autograd.grad(Q_td7_diff(s_10k_gpu, at).sum(), at)[0].double()
c_crit = slope(pi.clone().requires_grad_()); c_mean = slope(torch.nan_to_num(MEAN).clone().requires_grad_())
def ahead(k):
    """pay of k turns and the value there, less the value here; cut at the end of an episode, where the value takes over"""
    out = torch.zeros(10000, dtype=dd, device=dev); g = 1.; alive = torch.ones(10000, dtype=bool, device=dev); idx = torch.arange(10000, device=dev)
    for j in range(k):
        out[alive] += g * P[idx[alive]]; last = alive & ((idx % 1000 == 999) | (j == k - 1)); g *= G; out[last] += g * V1[idx[last]]; alive &= ~last; idx = idx + alive.long()
    return out - V
dep = (A - torch.nan_to_num(MEAN)).double() / STD**2; dep[:1000] = 0
windows = {"1,000-9,999": slice(1000, 10000), "last 5,000": slice(5000, 10000), "last 1,000": slice(9000, 10000)}; per_turn = np.sqrt((true**2).mean(1)) / ((1 - G**H) / (1 - G))
print(f"== life {life}: true slope a turn, rms over changes {per_turn[0]:.4f} / {per_turn[1]:.4f}; the two sets of places agree {np.corrcoef(true)[0, 1]:+.2f}. Below: correlation with the true slopes of episode 10 / of episodes 10-49")
def show(name, c, noisy=True):
    line = f"   {name:22s}"
    for w, cut in windows.items():
        each = torch.einsum("mnj,nj->mn", moved[:, cut], c[cut]); told = each.mean(1).cpu().numpy(); err = (each.var(1) / each.shape[1]).mean().item(); r = [np.corrcoef(told, t)[0, 1] for t in true]
        line += f" | {w}: {r[0]:+.2f} / {r[1]:+.2f}, told rms {np.sqrt((told**2).mean()):.4f}" + (f", at best {np.sqrt(per_turn[0]**2 / (per_turn[0]**2 + err)):.2f}" if noisy else "")
        log.add_scalar(f"correlation_{w.replace(',', '').replace(' ', '_')}/{name.replace(' ', '_').replace(',', '')}", r[0], 0)
    print(line, flush=True)
show("critic", c_crit, False)
guess = Qa - Qm
for k in (1, 5, 20, 50, 200):
    adv = ahead(k); adv[1000:] -= adv[1000:].view(9, 1000).mean(1).repeat_interleave(1000); show(f"tried, {k}", dep * adv[:, None]); show(f"tried - critic, {k}", dep * (adv - guess)[:, None] + c_mean); print(f"      what followed, less V: standard deviation {adv[1000:].std():.2f}; the critic's guess for the departures {guess[1000:].std():.2f}, correlation {torch.corrcoef(torch.stack([adv[1000:], guess[1000:]]))[0, 1]:+.3f}")
print(f"{time.time() - begun:.0f}s"); log.close()
