"""True slopes of the 10,000-row rule along 100 random changes of its actor, measured once and saved, so that any way of telling an actor's gradient can be scored without the simulator.

One direction at a time says little: nearly every random change is over 2 SE from nought, and even the way to the same life's far better rule is worth only 1 to 2 random changes (value_memory_worth.py).
A told gradient g is scored by the correlation, over the 100 changes v, of g.v with the true slope (chance: 0 +- .1). Its square is the share of the true slopes g accounts for.
Same rule, changes (whole actor, size .05 of act), noise and horizon (200 turns, .99) as Neon's grad_shift_worth.py; 512 places (its 256 of episode 10 and 256 of episodes 10 to 49), one draw each, both signs on common noise.
The simulator only measures. An older rule can be asked about with a second argument (its own episode's places take the place of episode 10's): the critic of 10,000 rows is at rest on the rule of 10,000 rows, which has climbed it for 4,500 steps, so there
its slope is only what is left over. At an older rule its slope is what it has learnt since. That tells "the critic knows nothing" from "what it knows is already in the actor".
Usage: slope_bank.py LIFE [RULE = 10]  ->  /var/tmp/oab/leak/slope_bank_LIFE.pt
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
life, RULE = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10; NAME = "" if RULE == 10 else f"_rule{RULE}"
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

log = SummaryWriter(f"runs/HalfCheetah-v4__slope_bank_life{life}{NAME}__1__{int(begun)}")

# --- Load saved data (same 10,000-row rule, critic, lives, and 16k replayed rules)
kept16 = torch.load(NEON + "varied_rules_16000.pt", weights_only=False, map_location="cpu")
kept11 = torch.load(LEAK + "varied_rules_11000.pt", weights_only=False, map_location="cpu")
o_loc = torch.load(LEAK + f"local_varied_{life}_10000.pt", weights_only=False, map_location="cpu")
v_data = torch.load(LEAK + "varied_lives_50000.pt", weights_only=False, mmap=True, map_location="cpu")
rows = v_data["rows"][life].double()
rows_10k = rows[:N_ROWS]
rule0_np = kept11["rules"][RULE][life].copy()
assert len(rule0_np) == ENC_LEN + ACT_LEN
# Verify rule 10 from kept16 matches kept11!
r10_diff = float(np.abs(kept16["rules"][RULE][life] - rule0_np).max())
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
ep10_at = 1000 * RULE + np.sort(rng_states.choice(1000, size=256, replace=False))
at_pool = o_loc["at"].numpy()
ep10_49_at = at_pool[np.sort(rng_states.choice(len(at_pool), size=256, replace=False))]
PLACE_SETS = {
    "ep10": (rows[ep10_at, :17].numpy().astype(np.float64), (ep10_at - 1000 * RULE) // 100),   # 10 contiguous 100-step blocks in ep10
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


places = np.concatenate([PLACE_SETS["ep10"][0], PLACE_SETS["ep10_49"][0]]); noise_all = np.random.default_rng(777 + life).standard_normal((POOL_C, H, 6), dtype=np.float32); disc = G ** np.arange(H); true, whole, told = [], [], []
for m in range(M):
    d = change(m); up, down = (eval_policy_c(make_spread_policy(rule0_np + h * d), places, noise_all)[:, 0] for h in (1, -1)); true.append((up - down) @ disc / 2); whole.append((up - down).sum(1) / 2); told.append(float(g_critic_full @ d))
    log.add_scalar("true_slope/episode_10", true[-1][:256].mean(), m); log.add_scalar("true_slope/episodes_10_49", true[-1][256:].mean(), m)
    if m == 1: print(f"   two changes done; {time.time() - begun:.0f}s", flush=True)
true, whole, told = np.array(true), np.array(whole), np.array(told); torch.save(dict(true=true, whole=whole, places=places, critic_gradient=g_critic_full, eps=EPS, H=H, G=G), f"/var/tmp/oab/leak/slope_bank_{life}{NAME}.pt")
for name, part in ((f"episode {RULE}", slice(0, 256)), ("episodes 10-49", slice(256, 512))):
    t = true[:, part]; a, b = t[:, ::2].mean(1), t[:, 1::2].mean(1); share = (a * b).mean() / (t.mean(1)**2).mean(); print(f"== life {life}, rule {RULE}, {name}: true slope rms {np.sqrt((t.mean(1)**2).mean()):.2f}, sound share by halves {share:.3f}; with undiscounted {np.corrcoef(t.mean(1), whole[:, part].mean(1))[0, 1]:.2f}; TD7's critic: correlation {np.corrcoef(told, t.mean(1))[0, 1]:+.3f}, told rms {told.std():.3f}")
if RULE != 10: print(f"{time.time() - begun:.0f}s"); log.close(); sys.exit()
old = torch.load(f"/var/tmp/oab/leak/value_memory_{life}.pt", weights_only=False)["direction"]; tv = np.array([float(old @ change(m)) for m in range(M)])
print(f"== life {life}: value_memory: correlation {np.corrcoef(tv, true[:, :256].mean(1))[0, 1]:+.3f} / {np.corrcoef(tv, true[:, 256:].mean(1))[0, 1]:+.3f}, told rms {tv.std():.2f}; between the two sets of places {np.corrcoef(true[:, :256].mean(1), true[:, 256:].mean(1))[0, 1]:+.3f}; {time.time() - begun:.0f}s"); log.close()
