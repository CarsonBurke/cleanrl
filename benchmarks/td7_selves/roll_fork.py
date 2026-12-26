"""Can the roll beat running when physics is solved finely? DIAGNOSTIC, not a method. Arms agreed with the author of benchmarks/practice_price/pay_fork.py, which runs the same ones in standard physics (one update per step, from another life).
usage: roll_fork.py start | roll_fork.py ARM RUN     arms: graft back bare

START. td7_practice_value_v11_fine at 500k steps: its pay self runs (11.6k, 0 turns), its bare +pitch self rolls (119 turns, 9.8k). Only actor, critic and encoders were saved, so THE REPLAY IS REBUILT, it is not the one it learned from. The first 26k random steps
are repeated exactly. After that the saved policies live v11_fine's recorded schedule of wants again, each from its own step to the next one saved (every 25k). None was saved before 100k: the 74k steps from 26k to 100k come from a stand-in, the 100k policy. Range of the
targets and noise temperature are taken from the run's log; targets start as copies, Adam's moments and priorities start empty. Then 10k steps as v11_fine lived and trained at 500k (its last allocation) fill those in. No simulator state is restored or branched.
STOP before any arm unless, noiseless at /8, the pay self is within 5% of 11.6k and +pitch makes at least 100 turns and 9k. No tuning until it passes.
ARMS, 100k steps each, two updates per step, physics /8, all from that one state, normal resets, only what an arm lives itself is added to the replay:
  back    pay self unchanged; life and batches pay only
  graft   the pay self starts with the actor of +pitch (weights, target, moments; critic kept); life and batches pay only
  bare    life half pay, half bare +pitch, changed with chance 1% per step; batches half pay, half bare +pitch
MEASURED every 10k: pay, +pitch and five rays between, 10 noiseless episodes each from the same resets, at /8 and at the standard step: pay, turns, broken episodes. Life pay, practice included, broken episodes as 0.
READINGS, fixed before running. At /8, means of the last three checkpoints (80k, 90k, 100k); a self turns if it makes 25 turns or more. Noise of a contrast: 281 (sd between two runs in pay_fork, /8) or the sd of the contrast over those three, whichever is larger.
A contrast under twice its noise gets a second run of both its arms, no other does.
  graft   stops turning: this learner does not hold the roll, no verdict on the roll's worth. Turns and is more than 5% above back: the roll is worth finding in fine physics. Turns and is not: not shown to be worth it at this budget.
  bare    +pitch, or any self it holds, turns and is more than 5% above back's pay self: the roll can grow past running in fine physics. The best of seven selves is favoured by chance, so the self is named and +pitch is given beside it.
          A self that is ahead without turning is a better runner and says nothing about the roll.
          Behind, but +pitch still rising (last three above 50k-70k by more than the noise): a slope. Then the answer is "not within 100k steps", the slope is given, and no win is extrapolated from it.
  life    the arm with the most life pay over the 100k is said to be so whatever the readings above: it is the main measure.
PREDICTION. Start passes 0.75. back: 11.8-12.5k, does not turn (0.9), life pay 1.14-1.21M. graft: still turns at 100k 0.5; more than 5% above back 0.15; life pay 0.95-1.15M. bare: +pitch 10.5-13k, some self turning and more than 5% above back 0.25, +pitch behind but rising 0.45;
its pay self takes up the roll 0.35; life pay 0.9-1.08M, the least of the three (0.7).
ADDED AFTER RUN 1, BEFORE RUN 2. Run 1: graft - back is -11, +pitch in bare - back +595 with noise 308, so all three arms get a second run by the rule above. The best self of bare was the ray at 30 degrees, +1439. It was picked from seven, so run 2 tests that self and no other:
it counts as ahead if the mean of both runs is more than 5% above back's and run 2 alone is above its own back by more than 5% too, still turning. Meanwhile the noise in pay_fork at /8 turned out to be 729, not 281 (two runs per arm, learned in standard physics). Both are reported, and the sd between the runs here. (Run 2 of bare was then stopped at 50k on request: no second runs. That test was not made.)"""
import sys, os, glob, json, time, math, importlib.util, numpy as np, torch
from torch.utils.tensorboard import SummaryWriter
sys.path.insert(0, "."); NAME = "td7_practice_value_v11_fine"; s = importlib.util.spec_from_file_location(NAME, f"cleanrl/td7/selves/{NAME}.py"); T = importlib.util.module_from_spec(s); sys.modules[NAME] = T; s.loader.exec_module(T)
OUT, C, OLD, WARM, LIFE, UPDATES = "/var/tmp/practice/roll/", 17, 500000, 10000, 100000, 2; os.makedirs(OUT, exist_ok=True); D = glob.glob(f"runs/HalfCheetah-v4__{NAME}__1__*")[0]; sense = T.make_sense(range(8)); one = np.eye(2 * C)[T.PITCH]
NETS = ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target"); OPT = ("actor_optimizer", "critic_optimizer", "encoder_optimizer", "alpha_optimizer"); SCALARS = ("log_alpha", "max_priority", "running_max", "running_min", "max_target", "min_target", "change_scale", "allocation")
ARMS = {"back": (0., 1., 0., 1.), "graft": (0., 1., 0., 1.), "bare": (.5, 1., .5, 1.)}  # practised share and its bare part, in life; in batches
DEG = (0, 15, 30, 45, 60, 75, 90); E = 10; WANTS = np.zeros((len(DEG), 1 + C), np.float32); WANTS[:, 0], WANTS[:, 1 + T.PITCH] = np.cos(np.radians(DEG)), np.sin(np.radians(DEG)); WANTS[-1, 0] = 0
class Agent(T.TD7Agent):
    def _draw_wants(s, n):  # v11's draw, with the practised share and its bare part as a tensor the host can set
        u = torch.rand(4, n, device=s.device); angle = (u[0] < s.mix[0]).float() * torch.where(u[1] < s.mix[1], 1., u[3]) * (math.pi / 2); ray = torch.searchsorted(s.allocation, u[2] * s.allocation[-1]).clamp(max=2 * s.coords - 1)
        want = torch.zeros(n, s.want_dim, device=s.device); want[:, 0] = torch.where(angle < math.pi / 2, angle.cos(), 0.); sign = torch.where(ray < s.coords, 1., -1.); return want.scatter(1, (1 + ray % s.coords).unsqueeze(1), (angle.sin() * sign).unsqueeze(1))
def agent(writer): T.configure_runtime(); Agent.mix = torch.tensor([.5, .5], device="cuda"); return Agent(25, 6, C, 1000, T.Args(buffer_size=OLD + WARM + LIFE + 1000), torch.device("cuda"), writer)
def moments(g): return [v for o in OPT for group in getattr(g, o).param_groups for p in group["params"] for _, v in sorted(getattr(g, o).state[p].items())]
def dump(g, path): torch.save(dict(nets={n: getattr(g, n).state_dict() for n in NETS}, moments=[v.clone() for v in moments(g)], scalars={n: getattr(g, n).detach().clone() for n in SCALARS}, storage=g.storage[: g.size].cpu(), priority=g.priority[: g.size].cpu(), steps=g.training_steps), path)
@torch.no_grad()
def load(g, path):
    f = torch.load(path, map_location="cpu", weights_only=False); old = moments(g); assert len(old) == len(f["moments"]) > 0; [a.copy_(b) for a, b in zip(old, f["moments"])]; [getattr(g, n).load_state_dict(f["nets"][n]) for n in NETS]; [getattr(g, n).copy_(f["scalars"][n]) for n in SCALARS]
    n = len(f["storage"]); g.storage.zero_(); g.priority.zero_(); g.storage[:n] = f["storage"].cuda(); g.priority[:n] = f["priority"].cuda(); g.size = g.ptr = n; g.last.fill_(n - 1); g.training_steps = f["steps"]; g.policy.refresh()
def save(g, path): torch.save(dict(actor=g.actor.state_dict(), encoder=g.encoder.state_dict(), fixed_encoder=g.fixed_encoder.state_dict(), critic=g.critic.state_dict(), change_scale=g.change_scale, positions=list(range(8)), want=WANTS[0]), path)
def episode(env, br, g, rng, want, seed=None):
    """One lived episode; want(t) gives the self at step t, None = a uniform random action. Returns pay and whether the simulator broke."""
    o, _ = env.reset(seed=seed); br.reset(); pay = 0.
    for t in range(1000):
        w = want(t); x = sense(o); a = env.action_space.sample() if w is None else g.select_action(x, w, rng); o2, r, *_ = env.step(a)
        if br.step(a): g.stage(x, a, x, 0., 0., 1.); g.flush(); return pay, True, t + 1
        g.stage(x, a, sense(o2), o2 - o, r, 0.); o = o2; pay += r
    g.flush(); return pay, False, 1000
ENVS = {}
def measure(g):
    out = {}
    for d in (8, 1):
        if d not in ENVS: es = [T.make_env("HalfCheetah-v4", d) for _ in range(len(DEG) * E)]; ENVS[d] = es, [T.Breaks(e) for e in es]
        es, bs = ENVS[d]; [e.reset(seed=9000 + i % E) for i, e in enumerate(es)]; p, c, _, b = T.evaluate(g.policy, sense, es, bs, np.repeat(WANTS, E, 0), 1.0); sh = lambda v: v.reshape(len(DEG), E); p, b = sh(p), sh(b)
        out[d] = dict(pay=p.mean(1).round(1).tolist(), counted=(p * ~b).mean(1).round(1).tolist(), turns=(sh(c[:, T.PITCH]) / (2 * np.pi)).mean(1).round(1).tolist(), broke=b.sum(1).tolist())
    return out
def drawer(rng, share, bare):
    now = [None]
    def want(t):
        if now[0] is None or rng.random() < .01:
            w = np.zeros(1 + C, np.float32); a = math.pi / 2 * (1. if rng.random() < bare else rng.random()) if rng.random() < share else 0.; w[0], w[1 + T.PITCH] = math.cos(a) if a < math.pi / 2 else 0., math.sin(a); now[0] = w
        return now[0]
    return want
@torch.no_grad()
def graft(g):
    """The want enters l0 and l1 linearly: the pay column becomes the +pitch column, in weights and Adam's moments."""
    for net in (g.actor, g.actor_target):
        for l, at in ((net.l0, 25), (net.l1, 256 + 256)):
            l.weight[:, at] = l.weight[:, at + 1 + T.PITCH]
            for v in g.actor_optimizer.state.get(l.weight, {}).values():
                if v.ndim == 2: v[:, at] = v[:, at + 1 + T.PITCH]
    g.policy.refresh(); x = np.random.default_rng(0).standard_normal((4, 25)).astype(np.float32); assert np.allclose(g.policy(x, np.repeat(WANTS[:1], 4, 0))[0], g.policy(x, np.repeat(WANTS[-1:], 4, 0))[0], atol=1e-5)
class Quiet:
    def add_scalar(s, *a): pass
def start():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
    ea = EA(D, size_guidance={"scalars": 0}); ea.Reload(); last = lambda t: ea.Scalars(t)[-1].value; torch.manual_seed(1); g, t0 = agent(Quiet()), time.time(); W = np.zeros((OLD, 1 + C), np.float32)
    for l in map(json.loads, open(D + "/stretches.jsonl")): w = np.zeros(1 + C); w[0] = l["want"][0]; w[1 + l["coord"]] = l["want"][1]; W[l["step"] - l["steps"]: l["step"]] = w / np.linalg.norm(w)
    assert (np.linalg.norm(W[26000:], axis=1) > .99).all(); env = T.make_env("HalfCheetah-v4", 8); env.action_space.seed(1); br, rng, have, pays = T.Breaks(env), np.random.default_rng(1), None, []
    for ep in range(OLD // 1000):
        k = max(100000, 1000 * ep // 25000 * 25000)
        if ep >= 26 and k != have: f = torch.load(f"{D}/pay_{k}.cleanrl_model", map_location="cpu", weights_only=False); g.actor.load_state_dict(f["actor"]); g.fixed_encoder.load_state_dict(f["fixed_encoder"]); g.policy.refresh(); have = k
        pay, b, n = episode(env, br, g, rng, (lambda t: None) if ep < 26 else (lambda t: W[1000 * ep + t]), 1 if ep == 0 else None); pays.append(0. if b else pay)
        if ep % 50 == 49: print(f"rebuilt {ep + 1}k, pay per episode in these 50: {np.mean(pays[-50:]):.0f}, {time.time() - t0:.0f}s", flush=True)
    ea2 = [x.value for x in ea.Scalars("life/mixed_return")]; print("random phase: largest difference of an episode's pay from the log", np.abs(np.array(ea2[:26]) - pays[:26]).max(), "| after it, pay per episode: rebuilt", round(np.mean(pays[26:])), "log", round(np.mean(ea2[26:500])), flush=True)
    f = torch.load(f"{D}/pay_{OLD}.cleanrl_model", map_location="cpu", weights_only=False)
    for n in NETS: getattr(g, n).load_state_dict(f[{"actor_target": "actor", "critic_target": "critic", "fixed_encoder_target": "fixed_encoder"}.get(n, n)])
    with torch.no_grad(): g.running_max.fill_(last("charts/max_target")), g.max_target.fill_(last("charts/max_target")), g.running_min.fill_(last("charts/min_target")), g.min_target.fill_(last("charts/min_target")), g.log_alpha.fill_(math.log(last("losses/alpha")))
    g.training_steps = UPDATES * (OLD - 26000); g.policy.refresh(); print("targets", g.min_target.item(), g.max_target.item(), "alpha", g.log_alpha.exp().item(), "| restored:", json.dumps(measure(g)[8]), flush=True)
    share = np.array(json.loads(open(D + "/plan.jsonl").readlines()[-1])["share"]); share = share / share.sum(); g.set_allocation(share); g.mix.copy_(torch.tensor([.5, .5])); now = [None]
    def want(t):
        if now[0] is None or rng.random() < .01: now[0] = T.draw_want(rng, C, True, share)[0]
        return now[0]
    for ep in range(WARM // 1000): pay, b, n = episode(env, br, g, rng, want); g.train_burst(UPDATES * n)
    m = measure(g); print("after 10k steps of v11's own learning:", json.dumps(m), "alpha", g.log_alpha.exp().item(), flush=True); m = m[8]; ok = abs(m["pay"][0] / 11600 - 1) <= .05 and m["turns"][-1] >= 100 and m["pay"][-1] >= 9000
    dump(g, OUT + "start.full"); save(g, OUT + "start.pt"); print("START", "passes" if ok else "FAILS", flush=True); sys.exit(0 if ok else 1)
def live(arm, r):
    seed, name = 200 + r, f"td7_practice_roll_fork_{arm}" + (f"_run{r}" if r > 1 else ""); writer = SummaryWriter(f"runs/HalfCheetah-v4__{name}__1__{int(time.time())}"); writer.add_text("hyperparameters", f"arm {arm}, run {r}, from {OUT}start.full; steps count from the fork")
    torch.manual_seed(seed); g = agent(writer); load(g, OUT + "start.full"); g.set_allocation(one); share, bare, bs, bb = ARMS[arm]; g.mix.copy_(torch.tensor([bs, bb])); graft(g) if arm == "graft" else None
    env = T.make_env("HalfCheetah-v4", 8); env.reset(seed=seed); br, rng = T.Breaks(env), np.random.default_rng(seed); want, t0, pays, broke, log = drawer(rng, share, bare), time.time(), [], 0, []
    for ep in range(LIFE // 1000 + 1):
        if ep % 10 == 0:
            m = measure(g); log.append(dict(step=1000 * ep, life=float(sum(pays)), broke=broke, fine=m[8], standard=m[1])); json.dump(dict(log=log, pays=pays), open(f"{OUT}{arm}_{r}.json", "w")); save(g, f"{OUT}{arm}_{r}_{ep}.pt")
            for tag, v in (("charts/episodic_return", m[8]["pay"][0]), ("fork/pitch_pay", m[8]["pay"][-1]), ("fork/pitch_turns", m[8]["turns"][-1]), ("fork/pay_turns", m[8]["turns"][0]), ("fork/standard_pay", m[1]["counted"][0]), ("fork/standard_pitch_pay", m[1]["counted"][-1])): writer.add_scalar(tag, v, 1000 * ep)
            print(f"{arm} {ep}k life {sum(pays) / 1e6:.3f}M broke {broke} {time.time() - t0:.0f}s | /8 pay {np.round(m[8]['pay']).astype(int).tolist()} turns {np.round(m[8]['turns']).astype(int).tolist()} broke {sum(m[8]['broke'])} | /1 counted {np.round(m[1]['counted']).astype(int).tolist()} broke {sum(m[1]['broke'])}", flush=True)
            assert np.isfinite(m[8]["pay"]).all()
        if ep == LIFE // 1000: break
        pay, b, n = episode(env, br, g, rng, want); broke += b; pays.append(0. if b else float(pay)); g.train_burst(UPDATES * n)
        for tag, v in (("life/mixed_return", pay), ("life/total_pay", sum(pays)), ("breaks/episode", float(b)), ("charts/SPS", 1000 * (ep + 1) / (time.time() - t0))): writer.add_scalar(tag, v, 1000 * (ep + 1))
    dump(g, f"{OUT}{arm}_{r}.full"); writer.close(); print("done", arm, r, flush=True)
if __name__ == "__main__": start() if sys.argv[1] == "start" else live(sys.argv[1], int(sys.argv[2]))
