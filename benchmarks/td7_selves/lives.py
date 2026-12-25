"""DIAGNOSTIC, not part of the method. Regenerates what a run lived around each checkpoint, since the runs did not save transitions.
life   25 episodes of noisy acting with the run's own mixture of wants and share of practice at that step (as many steps as lived until
       the next checkpoint; the policy is frozen, in the run it kept learning). A break ends the episode, as in the run.
truth  noiseless episodes of the pay self, the benchmark's evaluation: which episodes break, when, and every state on the way.
Usage: lives.py RUN(v7|v8) PART PARTS [TRUTH_EPISODES]. CPU. Writes /var/tmp/practice/lives/{run}_{step}.npz"""
import sys, glob, json, os, re, importlib.util, numpy as np, torch, gymnasium as gym
sys.path.insert(0, "."); torch.set_num_threads(1)
run, part, parts, NT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 200
s = importlib.util.spec_from_file_location("t", f"cleanrl/td7/selves/td7_practice_value_{run}.py"); T = importlib.util.module_from_spec(s); sys.modules["t"] = T; s.loader.exec_module(T)
D = glob.glob(f"runs/*practice_value_{run}__1__*")[0]; OUT = "/var/tmp/practice/lives"; os.makedirs(OUT, exist_ok=True)
steps = sorted(int(re.search(r"pay_(\d+)\.", f).group(1)) for f in glob.glob(f"{D}/pay_*.cleanrl_model"))
plans = [json.loads(l) for l in open(f"{D}/plan.jsonl")]


class Watch(T.Breaks):
    """The run's own break test, plus how near each step came: energy made / the most it may make (>= 1 is a break), ground depth."""
    def step(self, ctrl):
        total, kinetic, at = self.potential + self.kinetic, self.kinetic, self.at
        broke = super().step(ctrl)
        work = self.gear * ctrl * (self.at - at)
        self.ratio = float(np.nan_to_num((self.potential + self.kinetic - total - work.sum()) / (kinetic + np.abs(work).sum() + 1e-9), nan=1e6, posinf=1e6, neginf=-1e6))
        self.depth = float(min((c.dist for c in self.data.contact), default=0.0))
        return broke


def roll(P, sense, envs, noisy, share, seed, H=1000):
    n, rng = len(envs), np.random.default_rng(seed); w = [Watch(e) for e in envs]
    raw = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]); [x.reset() for x in w]
    pay_want = np.eye(18, dtype=np.float32)[0]; want = np.stack([T.draw_want(rng, 17, True, share)[0] if noisy else pay_want for _ in envs])
    out = {k: np.zeros((H, n) + sh, np.float32) for k, sh in dict(obs=(17,), act=(6,), nxt=(17,), want=(18,), rew=(), ratio=(), depth=()).items()}
    out["broke"], out["first"] = np.zeros((H, n), bool), np.zeros((H, n), bool); out["first"][0] = True
    for t in range(H):
        if noisy:
            for i in np.flatnonzero(rng.random(n) < 0.01): want[i] = T.draw_want(rng, 17, True, share)[0]
        mu, ls = P(sense(raw), want); a = np.clip(mu + (np.exp(ls) * rng.standard_normal(mu.shape) if noisy else 0), -1, 1).astype(np.float32)
        out["obs"][t], out["act"][t], out["want"][t] = raw, a, want
        for i, e in enumerate(envs):
            o, r, *_ = e.step(a[i]); b = w[i].step(a[i])
            out["nxt"][t, i], out["rew"][t, i], out["ratio"][t, i], out["depth"][t, i], out["broke"][t, i] = o, r, w[i].ratio, w[i].depth, b
            if b and noisy:  # the life ends here; a new one begins
                o = e.reset()[0]; w[i].reset(); want[i] = T.draw_want(rng, 17, True, share)[0]
                if t + 1 < H: out["first"][t + 1, i] = True
            raw[i] = o
    return out


envs = [gym.make("HalfCheetah-v4").unwrapped for _ in range(max(25, NT))]
for step in steps[part::parts]:
    sv = torch.load(f"{D}/pay_{step}.cleanrl_model", map_location="cpu", weights_only=False); sense = T.make_sense(sv["positions"])
    E, A = T.Encoder(25, 6), T.Actor(25, 6, 18, state_dependent=True); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"]); P = T.HostPolicy(E, A); P.refresh()
    share = np.array(([p for p in plans if p["step"] <= step] or plans[:1])[-1]["share"]); share /= share.sum()
    life, truth = roll(P, sense, envs[:25], True, share, 10 * step + 1), roll(P, sense, envs[:NT], False, share, 10 * step + 500001)
    hit = truth["broke"].any(0); at = np.where(hit, truth["broke"].argmax(0), 1000); before = np.arange(1000)[:, None] < at
    g = (truth["rew"] * before).sum() / before.sum()
    print(f"{run} {step}: broken {hit.sum()}/{NT}, hazard {hit.sum()/before.sum()*1e4:.2f}e-4, pay per step before a break {g:.1f}, unbroken return "
          f"{truth['rew'].sum(0)[~hit].mean() if (~hit).any() else float('nan'):.0f}; first break median t {np.median(at[hit]) if hit.any() else -1:.0f}; lived breaks {life['broke'].sum()} in 25k; "
          f"ratio before a break: 99.9% {np.quantile(truth['ratio'][before],.999):.3f} max {truth['ratio'][before].max():.3f}", flush=True)
    np.savez(f"{OUT}/{run}_{step}.npz", **{f"life_{k}": v for k, v in life.items()}, **{f"truth_{k}": v for k, v in truth.items()})
