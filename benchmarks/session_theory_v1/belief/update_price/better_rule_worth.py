# Why is the agent stuck: can its critic not see the better act, or does the better act pay only when later acts change too? A measurement, no part of an agent; the simulator only measures.
# pi: the rule after 10,000 rows of a varied life. w: a later rule of the SAME life (after 16,000 and after 50,000 rows). Acts without noise, pay summed without discount over TURNS = 300, w never acting after turn 200.
# S_k: pay of "w for k turns, then pi" less pay of pi, from the same place. S_200 = sum over t < 200 of E[Q^pi(x_t, w) - Q^pi(x_t, pi)] with x_t the places w itself reaches, so S_1 is the first term of that sum and the rises of S_k are the rest.
# Places: "pi": rows 10,000 to 10,999, lived by pi after it was fixed. "w": rows 49,000 to 49,999, lived by nearly the last rule. All 1,000 each; standard errors from 10 blocks of 100 consecutive rows.
# Set before running, on w = the 50,000-row rule, places "pi", R = 200 S_1 / S_200, needing S_200 > 2 SE:
#   both lives R >= .5  -> single acts of w already pay under pi as it is: the critic's comparisons of acts are the fault (E).
#   both lives R <= .1  -> they do not: the better acts pay only with later ones changed too (N), or only at places w reaches (told apart by S_1 at places "w": R_w >= .5 there means reach).
#   otherwise           -> undecided, told as such.
# Described, not judged: the acts pi + e (w - pi) at every turn (is the way to w uphill, and from which e?) and at one turn only.
# Usage: better_rule_worth.py LIFE
import sys, time, copy
import numpy as np, torch, mujoco, gymnasium as gym
from mujoco import rollout as mj_rollout
from concurrent.futures import ThreadPoolExecutor
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, ".")
from cleanrl.shared.td7_stack import layouts, views
life, LEAK, TURNS, THREADS = int(sys.argv[1]), "/var/tmp/oab/leak/", 300, 4; began = time.time(); torch.set_grad_enabled(False)
log = SummaryWriter(f"runs/HalfCheetah-v4__better_rule_worth_life{life}__1__{int(began)}")
load = lambda f: torch.load(LEAK + f, weights_only=False, mmap=True, map_location="cpu")
late, early, mid = load("varied_lives_50000.pt"), load("varied_rules_11000.pt"), torch.load("/var/tmp/oab/neon/varied_rules_16000.pt", weights_only=False, mmap=True, map_location="cpu"); lay = layouts(17, 6, 18, 256, 256)
last = torch.cat([x.flatten(1) for x in views(late["fixed_encoder"], lay["encoder"][0], 2)[:6] + views(late["actor"], lay["actor"][0], 2)], 1)[life].numpy()
assert np.array_equal(early["rules"][10][life], mid["rules"][10][life]), "not one and the same life"
RULES = dict(pi=early["rules"][10][life], w16=mid["rules"][-1][life], w50=last); print({k: v.shape for k, v in RULES.items()}, "rules kept:", len(mid["rules"]), flush=True)

def layers(p):
    w, at, out = torch.tensor(np.array(p), device="cuda", dtype=torch.double), 0, []
    for a, b in ((17, 256), (256, 256), (256, 256), (35, 256), (530, 256), (256, 256), (256, 12)): out.append((w[at : at + a * b].view(a, b), w[at + a * b : at + (a + 1) * b])); at += (a + 1) * b
    assert at == len(w); return out
NET = {k: layers(v) for k, v in RULES.items()}; want = torch.eye(18, device="cuda", dtype=torch.double)[:1]

def act(net, s):
    """policy_forward of hc_lives.c, the mean"""
    norm, elu, relu, W = lambda z: z / z.abs().mean(-1, keepdim=True).clamp(min=1e-8), torch.nn.functional.elu, torch.relu, want.expand(len(s), 18); d = lambda i, z: z @ net[i][0] + net[i][1]
    z = norm(d(2, elu(d(1, elu(d(0, s)))))); y = norm(d(3, torch.cat([s, W], 1))); return d(6, relu(d(5, relu(d(4, torch.cat([y, z, W], 1))))))[:, :6].tanh()

row = late["rows"][life, 10000:11000].double().cuda(); off = (act(NET["pi"], row[:, :17]) - late["means"][life, 10000:11000].double().cuda()).abs().max().item(); print(f"pi's acts against those lived: off by {off:.1e}", flush=True); assert off < 1e-3
body = gym.make("HalfCheetah-v4").unwrapped; body.reset(seed=0); model, dt, SKIP = body.model, body.dt, body.frame_skip; datas, pool = [mujoco.MjData(model) for _ in range(THREADS)], ThreadPoolExecutor(THREADS)

def turn(state, a):
    cuts = np.linspace(0, len(state), THREADS + 1).astype(int); u = np.repeat(a[:, None], SKIP, 1)
    new = np.concatenate(list(pool.map(lambda i: mj_rollout.rollout(model, datas[i], state[cuts[i] : cuts[i + 1]], u[cuts[i] : cuts[i + 1]])[0][:, -1].copy(), range(THREADS)))); return new, (new[:, 0] - state[:, 0]) / dt - .1 * (a**2).sum(1)

def live(places, w, plans):
    """pay (plans, places): plan (k, e) acts pi + e (w - pi) for k turns, then pi"""
    P, n = len(plans), len(places); state = np.tile(np.concatenate([np.zeros((n, 1)), places], 1), (P, 1)); pay = np.zeros(P * n); k = torch.tensor([p[0] for p in plans], device="cuda").repeat_interleave(n); e = torch.tensor([p[1] for p in plans], device="cuda", dtype=torch.double).repeat_interleave(n)
    for t in range(TURNS):
        s = torch.tensor(state[:, 1:], device="cuda"); a = act(NET["pi"], s); on = (t < k).nonzero()[:, 0]
        if len(on): a[on] += e[on, None] * (act(NET[w], s[on]) - a[on])
        state, r = turn(state, a.cpu().numpy()); pay += r
    return pay.reshape(P, n)

# the simulator's own step against the lived row
s0 = row[:, :17].cpu().numpy(); new, r = turn(np.concatenate([np.zeros((1000, 1)), s0], 1), row[:, 17:23].cpu().numpy()); print(f"one lived turn again: place off by {np.abs(new[:, 1:] - row[:, 23:40].cpu().numpy()).max():.1e}, or by the next block of the row {np.abs(new[:, 1:] - row[:, 40:57].cpu().numpy()).max():.1e}, pay by {np.abs(r - row[:, 57].cpu().numpy()).max():.1e}", flush=True)
KS, ES = (1, 2, 5, 10, 20, 50, 100, 200), (.05, .1, .25, .5, .75); plans = [(0, 0.)] + [(k, 1.) for k in KS] + [(200, e) for e in ES] + [(1, e) for e in (.1, .25, .5)]; told = {}
for where, at in (("pi", 10000), ("w", 49000)):
    places = late["rows"][life, at : at + 1000, :17].double().numpy()
    for w in ("w16", "w50"):
        pay = live(places, w, plans); gain = (pay[1:] - pay[0]).reshape(len(plans) - 1, 10, 100).mean(2); m, se = gain.mean(1), gain.std(1, ddof=1) / 10**.5; told[where, w] = m, se
        print(f"\n== life {life}, places {where}, w = {w}: pi's own pay over {TURNS} turns {pay[0].mean():.1f}; {time.time() - began:.0f}s"); print("   w for k turns, then pi:        " + "  ".join(f"k={k}: {m[i]:+.2f}±{se[i]:.2f}" for i, k in enumerate(KS)))
        print("   worth of one act of w, by when: " + "  ".join(f"{a}-{b}: {(m[i + 1] - m[i]) / (b - a):+.3f}" for i, (a, b) in enumerate(zip(KS, KS[1:]))) + f"  (first: {m[0]:+.3f})")
        print("   pi + e(w - pi), 200 turns:     " + "  ".join(f"e={e}: {m[8 + i]:+.2f}±{se[8 + i]:.2f}" for i, e in enumerate(ES)) + f"  e=1: {m[7]:+.2f}"); print("   the same, one turn:            " + "  ".join(f"e={e}: {m[13 + i]:+.3f}±{se[13 + i]:.3f}" for i, e in enumerate((.1, .25, .5))) + f"  e=1: {m[0]:+.3f}")
        print(f"   R = 200 S_1 / S_200 = {200 * m[0] / m[7]:+.2f} (S_1 alone: ±{abs(200 * se[0] / m[7]):.2f})", flush=True)
        for i, k in enumerate(KS): log.add_scalar(f"places_{where}/{w}_gain_after_k_turns", m[i], k)
        for i, e in enumerate((*ES, 1.)): log.add_scalar(f"places_{where}/{w}_gain_by_mix_percent", (*m[8:13], m[7])[i], int(100 * e))
        log.flush()
(m, se), (mw, sw) = told["pi", "w50"], told["w", "w50"]; R, clear = 200 * m[0] / m[7], m[7] > 2 * se[7]
print(f"\nPRESET, life {life}: S_200 {m[7]:.1f}±{se[7]:.1f} {'clear' if clear else 'NOT CLEAR'}; R {R:.2f} -> {'E' if R >= .5 else 'N or reach' if R <= .1 else 'undecided'}; at places w: R_w {200 * mw[0] / mw[7]:.2f}; {time.time() - began:.0f}s"); log.close()
