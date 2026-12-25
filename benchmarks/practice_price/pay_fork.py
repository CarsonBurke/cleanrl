"""DIAGNOSTIC, not a method. From a +pitch that moves but does not pay, what makes it pay? See RESULTS.md, third part. Uses own_fork.py's learner and life.
usage: pay_fork.py start b1|e | pay_fork.py ARMS(,) RUNS(,)     arms: on back bare rays graft control"""
import sys, os, json, time, math, numpy as np, torch, gymnasium as gym
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import own_fork as F
T, C, PAY = F.T, F.C, "/var/tmp/infogain/pay/"; LIFE = 60000; one = np.eye(2 * C)[1]
ARMS = {"on": (.5, 1., .5, .5), "back": (0., 1., 0., 1.), "bare": (.5, 1., .5, 1.), "rays": (.5, 0., .5, 0.), "graft": (0., 1., 0., 1.), "control": (0., 1., 0., 1.)}  # practised share and its bare part, in life; in batches
class Agent(T.TD7Agent):
    def _draw_wants(s, n):  # v8's draw with the practised share and its bare part as tensors the host can set
        u = torch.rand(4, n, device=s.device); angle = (u[0] < s.mix[0]).float() * torch.where(u[1] < s.mix[1], 1., u[3]) * (math.pi / 2); ray = torch.searchsorted(s.allocation, u[2] * s.allocation[-1]).clamp(max=2 * s.coords - 1)
        want = torch.zeros(n, s.want_dim, device=s.device); want[:, 0] = torch.where(angle < math.pi / 2, angle.cos(), 0.); sign = torch.where(ray < s.coords, 1., -1.); return want.scatter(1, (1 + ray % s.coords).unsqueeze(1), (angle.sin() * sign).unsqueeze(1))
def agent(): T.configure_runtime(); Agent.mix = torch.tensor([.5, .5], device="cuda"); return Agent(25, 6, C, 1000, T.Args(buffer_size=F.START + F.LIVE + LIFE + 1000), torch.device("cuda"), F.Log())
@torch.no_grad()
def graft(g):
    """The want enters l0 and l1 linearly: the pay column becomes the +pitch column, in weights and Adam moments."""
    for net in (g.actor, g.actor_target):
        for l, at in ((net.l0, 25), (net.l1, 256 + 256)):
            l.weight[:, at] = l.weight[:, at + 2]
            for v in g.actor_optimizer.state.get(l.weight, {}).values():
                if v.ndim == 2: v[:, at] = v[:, at + 2]
    g.policy.refresh(); x, e = np.random.default_rng(0).standard_normal((4, 25)).astype(np.float32), np.eye(1 + C, dtype=np.float32); assert np.allclose(g.policy(x, np.repeat(e[:1], 4, 0))[0], g.policy(x, np.repeat(e[2:3], 4, 0))[0], atol=1e-5)
def live(g, lp, lb, steps, seed, name, pays=None):
    env = gym.make("HalfCheetah-v4"); env.reset(seed=seed); br, sense, rng, now, t0, broke, pays = T.Breaks(env), T.make_sense(range(8)), np.random.default_rng(seed), [None], time.time(), 0, []
    def want(t):
        if now[0] is None or (t and rng.random() < .01):
            w = np.zeros(1 + C, np.float32); a = math.pi / 2 * (1. if rng.random() < lb else rng.random()) if rng.random() < lp else 0.; w[0], w[2] = math.cos(a) if a < math.pi / 2 else 0., math.sin(a); now[0] = w
        return now[0]
    for ep in range(steps // 1000):
        seen, pay = F.episode(env, br, g, sense, rng, want); b = len(seen) < 1001; broke += b; pays.append(0. if b else pay); g.train_burst(len(seen) - 1 + b)
        if name and ep % 10 == 9: F.save(g, f"{PAY}{name}_{ep + 1}.pt"); json.dump(dict(pays=pays, broke=int(broke)), open(f"{PAY}{name}_life.json", "w")); print(name, ep + 1, "k life pay of these 10:", round(np.mean(pays[-10:])), "broke", broke, f"{time.time() - t0:.0f}s", flush=True)
    return pays
if __name__ == "__main__":
    g = agent()
    if sys.argv[1] == "start":
        arm = sys.argv[2]; torch.manual_seed(101); F.load(g, torch.load(F.OUT + "fork.pt", map_location="cpu", weights_only=False)); g.set_allocation(one); p = .5 if arm == "b1" else 0.; g.mix.copy_(torch.tensor([p, .5]))
        pays = live(g, p, 1., F.LIVE, 101, None); torch.save(F.dump(g), f"{PAY}start_{arm}.full"); F.save(g, f"{PAY}start_{arm}.pt"); json.dump(pays, open(f"{PAY}start_{arm}_life.json", "w")); print("start", arm, "life pay", round(sum(pays)), flush=True); sys.exit()
    for r in map(int, sys.argv[2].split(",")):
        for arm in sys.argv[1].split(","):
            f = torch.load(PAY + ("start_e" if arm == "control" else "start_b1") + ".full", map_location="cpu", weights_only=False); torch.manual_seed(200 + r); F.load(g, f); g.set_allocation(one); lp, lb, bp, bb = ARMS[arm]; g.mix.copy_(torch.tensor([bp, bb]))
            if arm == "graft": graft(g)
            live(g, lp, lb, LIFE, 200 + r, f"{arm}_{r}")
