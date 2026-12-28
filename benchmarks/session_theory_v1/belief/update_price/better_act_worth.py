# better_rule_worth.py left S_1, the worth of one act of the later rule w, buried in noise (life 0: -1.6 +- 5.8 where the whole change is worth 5.6 a turn). The same question with more draws, and what the critic says of the same acts.
# Two readings of "do single acts of w pay under pi", w = the same life's rule after 50,000 rows, pi after 10,000:
#   one: E[Q^pi(x, w) - Q^pi(x, pi)] at 1,000 places lived by pi (rows 10,000 to 10,999), 16 draws each (the place moved by a thousandth of the lived spread; both arms from the same moved place), 150 turns.
#   slope: J(e) = pay of pi + e(w - pi) at 200 turns, then pi to 300. J'(0) is exactly the sum over turns of E[Q^pi_a (w - pi)] at pi's OWN places: single small acts only, no joint change. From J(e) - J(-e), e = .01, .02, .05, 4 draws.
# Set before running, both lives needed:
#   slope: J'(0) * .05 at least 5% of J(1) - J(0) and > 2 SE (from e = .02) -> small single acts toward w pay by themselves; what is missing at first order is the critic's comparison of acts (E), not later acts (N).
#   critic: its own slope sum(E[Q_a (w - pi)]) over 200 turns against J'(0): between .5 and 2 times -> the critic knows; wrong sign or outside -> the critic is at fault there.
# This judges one known good direction. It does not say that E is easy to mend, nor that no N remains further along. No discount in J; "one" also with .99, the critic's own unit.
# Usage: better_act_worth.py LIFE
import sys, time, copy
import numpy as np, torch, mujoco, gymnasium as gym
from mujoco import rollout as mj_rollout
from concurrent.futures import ThreadPoolExecutor
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, ".")
from cleanrl.shared.td7_stack import layouts, views, zs_net, zsa_net, critic_net
life, LEAK, TURNS, THREADS = int(sys.argv[1]), "/var/tmp/oab/leak/", 300, 4; began = time.time(); torch.set_grad_enabled(False)
log = SummaryWriter(f"runs/HalfCheetah-v4__better_act_worth_life{life}__1__{int(began)}")
load = lambda f: torch.load(LEAK + f, weights_only=False, mmap=True, map_location="cpu")
late, early, mid = load("varied_lives_50000.pt"), load("varied_rules_11000.pt"), torch.load("/var/tmp/oab/neon/varied_rules_16000.pt", weights_only=False, mmap=True, map_location="cpu"); lay = layouts(17, 6, 18, 256, 256)
last = torch.cat([x.flatten(1) for x in views(late["fixed_encoder"], lay["encoder"][0], 2)[:6] + views(late["actor"], lay["actor"][0], 2)], 1)[life].numpy()
assert np.array_equal(early["rules"][10][life], mid["rules"][10][life]), "not one and the same life"
RULES = dict(pi=early["rules"][10][life], w50=last); print({k: v.shape for k, v in RULES.items()}, "rules kept:", len(mid["rules"]), flush=True)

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

def live(places, plans, turns):
    """pay (2, plans, places), whole and discounted by .99: plan (k, e) acts pi + e (w - pi) for k turns, then pi"""
    P, n = len(plans), len(places); state = np.tile(np.concatenate([np.zeros((n, 1)), places], 1), (P, 1)); pay = np.zeros((2, P * n)); k = torch.tensor([p[0] for p in plans], device="cuda").repeat_interleave(n); e = torch.tensor([p[1] for p in plans], device="cuda", dtype=torch.double).repeat_interleave(n)
    for t in range(turns):
        s = torch.tensor(state[:, 1:], device="cuda"); a = act(NET["pi"], s); on = ((t < k) & (e != 0)).nonzero()[:, 0]
        if len(on): a[on] = (a[on] + e[on, None] * (act(NET["w50"], s[on]) - a[on])).clamp(-1, 1)
        state, r = turn(state, a.cpu().numpy()); pay += np.stack([r, .99**t * r])
    return pay.reshape(2, P, n)

# the simulator's own step against the lived row
s0 = row[:, :17].cpu().numpy(); new, r = turn(np.concatenate([np.zeros((1000, 1)), s0], 1), row[:, 17:23].cpu().numpy()); print(f"one lived turn again: place off by {np.abs(new[:, 1:] - row[:, 23:40].cpu().numpy()).max():.1e}, or by the next block of the row {np.abs(new[:, 1:] - row[:, 40:57].cpu().numpy()).max():.1e}, pay by {np.abs(r - row[:, 57].cpu().numpy()).max():.1e}", flush=True)

nets = {q: [x.double() for x in views(early["nets"][q].cuda(), lay[q.replace("fixed_", "")][0], m)] for q, m in (("fixed_encoder", 2), ("critic", 4))}
def told(s, a):
    two = lambda x: x[None].expand(2, -1, -1); z = zs_net(nets["fixed_encoder"], two(s)); return critic_net(nets["critic"], two(s), two(a), zsa_net(nets["fixed_encoder"], z, two(a)), z, want.expand(2, len(s), 18))[life, :, :, 0].mean(0)
s = row[:, :17]; p, w = act(NET["pi"], s), act(NET["w50"], s); d = w - p; claim = (told(s, w) - told(s, p)).cpu().numpy()
with torch.enable_grad(): x = p.clone().requires_grad_(); g = torch.autograd.grad(told(s, x).sum(), x)[0]
slope = (g * d).sum(1).cpu().numpy(); cos = (slope.sum() / (g.norm() * d.norm())).item(); er = lambda v: v.reshape(10, -1).mean(1).std(ddof=1) / 10**.5
print(f"== life {life}: rms of w - pi {d.square().mean().sqrt():.3f}; the critic says: one act of w {claim.mean():+.2f}+-{er(claim):.2f}, its slope toward w {slope.mean():+.2f}+-{er(slope):.2f} a turn; cosine of its slope with w - pi {cos:+.3f}", flush=True)
spread, dice = late["rows"][life, :10000, :17].double().std(0).numpy(), np.random.default_rng(31 + life); moved = lambda m: (s.cpu().numpy()[None] + 1e-3 * spread * dice.standard_normal((m, 1000, 17))).reshape(-1, 17)
EPS = (.01, .02, .05); J = live(moved(4), [(200, 0.), (200, 1.)] + [(200, h * e) for e in EPS for h in (1, -1)], 300)[0].reshape(8, 4, 1000); full = (J[1] - J[0]).mean(0); print(f"   all of w for 200 turns: {full.mean():+.1f}+-{er(full):.1f}; {time.time() - began:.0f}s", flush=True); got = {}
for i, e in enumerate(EPS):
    odd, even = (J[2 + 2 * i] - J[3 + 2 * i]).mean(0) / 2 / e, (J[2 + 2 * i] + J[3 + 2 * i] - 2 * J[0]).mean(0) / 2; got[e] = odd.mean(), er(odd); print(f"   e = {e}: slope J'(0) {odd.mean():+.0f}+-{er(odd):.0f}, a turn {odd.mean() / 200:+.2f}; both ways' mean gain {even.mean():+.1f}+-{er(even):.1f}; as share of the whole gain for {e} of the way: {odd.mean() * e / full.mean():+.3f}", flush=True); log.add_scalar("slope_a_turn/by_e_thousandths", odd.mean() / 200, int(1000 * e))
O = live(moved(16), [(1, 0.), (1, 1.)], 150).reshape(2, 2, 16, 1000); one, oned = (O[0, 1] - O[0, 0]).mean(0), (O[1, 1] - O[1, 0]).mean(0)
print(f"   one act of w, then pi: {one.mean():+.2f}+-{er(one):.2f} (whole change, a turn: {full.mean() / 200:+.2f}); discounted {oned.mean():+.2f}+-{er(oned):.2f}, the critic said {claim.mean():+.2f}")
order = np.argsort(claim).reshape(5, 200); print("   places by the critic's claim, fifths: claimed " + " ".join(f"{claim[o].mean():+.1f}" for o in order) + "; true " + " ".join(f"{oned[o].mean():+.1f}+-{oned[o].std() / 200**.5:.1f}" for o in order))
m, se = got[.02]; share, ratio = m * .05 / full.mean(), slope.mean() * 200 / m; log.add_scalar("one_act/true", one.mean(), 0); log.add_scalar("one_act/critic", claim.mean(), 0); log.close()
print(f"\nPRESET, life {life}: slope share {share:+.3f} (>= .05), {m / se:+.1f} SE -> {'single acts pay' if share >= .05 and m > 2 * se else 'not shown'}; critic's slope over the true one {ratio:+.2f} -> {'knows' if .5 <= ratio <= 2 else 'at fault'}; {time.time() - began:.0f}s")
