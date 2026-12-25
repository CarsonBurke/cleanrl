"""DIAGNOSTIC, not a method. Forks of one v8 life at 100k: what is lived x what the batches train. See RESULTS.md, second part.
usage (OWN = folder of one past): own_fork.py past SEED | own_fork.py ARMS(,) SEEDS(,)     arms: a e d b m x b1 m1 x1 b0 m0 x0 bs ms xs. X is read from X.json."""
import sys, glob, json, os, time, numpy as np, torch, gymnasium as gym, importlib.util
sys.path.insert(0, "."); torch.set_num_threads(1); OUT = os.environ.get("OWN", "/var/tmp/infogain/own/")
s = importlib.util.spec_from_file_location("t8", "cleanrl/td7/selves/td7_practice_value_v8.py"); T = importlib.util.module_from_spec(s); sys.modules["t8"] = T; s.loader.exec_module(T)
START, LIVE, C = 100000, 40000, 17; NETS = ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target"); OPT = ("actor_optimizer", "critic_optimizer", "encoder_optimizer", "alpha_optimizer")
SCALARS = ("log_alpha", "max_priority", "running_max", "running_min", "max_target", "min_target", "change_scale", "allocation")
class Log:
    def add_scalar(s, *a): pass
def moments(g): return [v for o in OPT for group in getattr(g, o).param_groups for p in group["params"] for _, v in sorted(getattr(g, o).state[p].items())]
def dump(g): return dict(nets={n: getattr(g, n).state_dict() for n in NETS}, moments=[v.clone() for v in moments(g)], scalars={n: getattr(g, n).detach().clone() for n in SCALARS}, storage=g.storage[: g.size].cpu(), priority=g.priority[: g.size].cpu(), steps=g.training_steps)
@torch.no_grad()
def load(g, f):
    for n in NETS: getattr(g, n).load_state_dict(f["nets"][n])
    old = moments(g); assert len(old) == len(f["moments"]); [a.copy_(b) for a, b in zip(old, f["moments"])]
    for n in SCALARS: getattr(g, n).copy_(f["scalars"][n])
    n = len(f["storage"]); g.storage.zero_(); g.priority.zero_(); g.storage[:n] = f["storage"].cuda(); g.priority[:n] = f["priority"].cuda(); g.size = g.ptr = n; g.last.fill_(n - 1); g.staged = 0; g.training_steps = f["steps"]; g.policy.refresh()
def save(g, path): torch.save(dict(actor=g.actor.state_dict(), fixed_encoder=g.fixed_encoder.state_dict(), critic=g.critic.state_dict(), change_scale=g.change_scale), path)
def agent(play=True): T.configure_runtime(); return T.TD7Agent(25, 6, C, 1000, T.Args(play=play, buffer_size=START + LIVE + 1000), torch.device("cuda"), Log())
def episode(env, br, g, sense, rng, want):
    """One lived episode; want(t) gives the self at step t, None = a uniform random action."""
    o, _ = env.reset(); br.reset(); seen = [o]; pay = 0.
    for t in range(1000):
        w = want(t); x = sense(o); a = env.action_space.sample() if w is None else g.select_action(x, w, rng); o2, r, *_ = env.step(a)
        if br.step(a): g.stage(x, a, x, 0., 0., 1.); print("  broke at", t, flush=True); break
        g.stage(x, a, sense(o2), o2 - o, r, 0.); o = o2; seen.append(o); pay += r
    g.flush(); return np.array(seen), pay
def past(seed):
    torch.manual_seed(seed); np.random.seed(seed); g = agent(); D = glob.glob("runs/*practice_value_v8__1__*")[0]; plans = {p["step"]: p["share"] for p in map(json.loads, open(D + "/plan.jsonl"))}; W = np.zeros((START, 1 + C), np.float32); W[:, 0] = 1
    for l in map(json.loads, open(D + "/stretches.jsonl")):
        if l["step"] <= START: w = np.zeros(1 + C); w[0] = l["want"][0]; w[1 + l["coord"]] = l["want"][1]; W[l["step"] - l["steps"]: l["step"]] = w / np.linalg.norm(w)
    env = gym.make("HalfCheetah-v4"); env.action_space.seed(seed); env.reset(seed=seed); br, sense, rng, reach, pays, t0 = T.Breaks(env), T.make_sense(range(8)), np.random.default_rng(seed), np.zeros(C), [], time.time()
    B = T.PracticeBelief(C, 1)
    for ep in range(START // 1000):
        seen, pay = episode(env, br, g, sense, rng, (lambda t: None) if ep < 26 else (lambda t: W[1000 * ep + t])); pays.append(pay)
        if ep < 26:
            for o in seen[1:]: B.random_step(o, 0.)
            B.random_episode_end(); g.set_allocation(B.free / B.free.sum())
        else:
            if 1000 * ep + 999 in plans: g.set_allocation(np.array(plans[1000 * ep + 999]))
            g.train_burst(1000)
        if ep % 10 == 9: print(ep + 1, "k", "lived pay", np.mean(pays[-10:]).round(), f"{time.time() - t0:.0f}s", flush=True)
        if ep + 1 in (50, 75, 100): save(g, f"{OUT}past_{ep + 1}.pt")
    np.save(OUT + "reach.npy", B.reach); torch.save(dump(g), OUT + "fork.pt")
def shares(arm):
    """(lived practice share or None, batch share or None)"""
    one = lambda k: np.eye(2 * C)[k]; even = np.full(2 * C, .5 / C)
    if arm in "aed": return even if arm == "d" else None, None if arm == "e" else even
    k = {"b": 1, "m": 1 + C}[arm[0]] if arm[0] != "x" else json.load(open(OUT + "X.json"))["want"]
    return {"": one(k), "1": one(k), "0": None, "s": (1 - one(k)) / (2 * C - 1)}[arm[1:]], even if arm[1:] == "" else one(k)
def run(g, f, arm, seed):
    life, batch = shares(arm); torch.manual_seed(100 + seed); load(g, f)
    if batch is not None: g.set_allocation(batch)
    env = gym.make("HalfCheetah-v4"); env.reset(seed=100 + seed); br, sense, rng, t0, own, now, broke = T.Breaks(env), T.make_sense(range(8)), np.random.default_rng(100 + seed), time.time(), np.zeros(2 * C + 1), [None], 0
    def draw():
        w = np.zeros(1 + C, np.float32)
        if life is None or rng.random() < .5: w[0] = 1; now[:] = [w, 2 * C]; return
        k = int(rng.choice(2 * C, p=life)); w[1 + k % C] = 1 if k < C else -1; now[:] = [w, k]
    def want(t):
        if now[0] is None or (t and rng.random() < .01): draw()
        own[now[1]] += 1; return now[0]
    for ep in range(LIVE // 1000):
        seen, _ = episode(env, br, g, sense, rng, want); broke += len(seen) < 1001; g.train_burst(1000)
        if ep % 10 == 9: save(g, f"{OUT}{arm}_{seed}_{ep + 1}.pt")
    print(arm, "seed", seed, f"{time.time() - t0:.0f}s broke {broke} own steps", {int(k): int(own[k]) for k in np.argsort(-own)[:3]}, "alpha %.3f" % g.log_alpha.exp().item(), flush=True); json.dump(own.tolist(), open(f"{OUT}{arm}_{seed}_own.json", "w"))
if __name__ == "__main__":
    if sys.argv[1] == "past": past(int(sys.argv[2])); sys.exit()
    f = torch.load(OUT + "fork.pt", map_location="cpu", weights_only=False); arms = sys.argv[1].split(","); kept = {}
    for seed in map(int, sys.argv[2].split(",")):
        for arm in arms:
            if (arm == "e") not in kept: kept.clear(); kept[arm == "e"] = agent(play=arm != "e")
            run(kept[arm == "e"], f, arm, seed)
