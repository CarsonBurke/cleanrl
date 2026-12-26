"""Can the reading of solved_offline.py (job 47741) tell critics apart, and how much of the agreement comes from the start of the solve, the keys and the first acts of an episode?
Same three lives, same nets, same rows, same reading; every 25k acts from 50k to 200k, so 21 judged episodes. Run from the repo root through mlq."""
import glob, numpy as np, torch
from cleanrl.shared.td7_solved import SolvedArm, SolvedTD7
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

T, GAMMA, AT = 1000, .99, range(50, 201, 25)
torch.manual_seed(1); L = SolvedTD7([SolvedArm(solve="today")], [initial_networks(1, 25, 6, 18)], 25, 6, 18, 201_000, T, compile=False)
own_layer = SolvedTD7.own_last_layer; out, facts = {}, {}
def put(name, x): out.setdefault(name, []).append(x)
def note(name, x): facts.setdefault(name, []).append(float(x))
def togo(pay):
    a = pay.double().clone()
    for t in range(T - 2, -1, -1): a[t] += GAMMA * a[t + 1]
    return a[:700]
def score(claim, ahead):
    m = claim - ahead; r = torch.corrcoef(torch.stack([claim, ahead]))[0, 1]
    late = slice(100, 700); ml, al = m[late], ahead[late]; rl = torch.corrcoef(torch.stack([claim[late], al]))[0, 1]
    return [float(x) for x in ((m - m.mean()).square().mean() / ahead.var(), 1 - r * r, (ml - ml.mean()).square().mean() / al.var(), 1 - rl * rl, claim.mean() / ahead.mean())]
def load(run, c):
    s = torch.load(f"{run}/pay_{c * T}.cleanrl_model", map_location="cpu", weights_only=False)
    for net in ("actor", "encoder", "fixed_encoder", "critic"): L._write(net, 0, s[net])
    return s
def prior(w): L.own_last_layer = (lambda ks: own_layer(L, ks)) if w is None else (lambda ks: w)
for run in [sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_control_{n}__1__*"))[-1] for n in (301, 302, 303)]:
    x = np.load(f"{run}/steps.npy", mmap_mode="r")[:206_000]; obs = x["obs"].astype(np.float64); after = obs + x["change"]; go = x["episode"][1:] == x["episode"][:-1]; after[:-1][go] = obs[1:][go]
    see = lambda o: np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1)
    rows = torch.from_numpy(np.concatenate([see(obs), x["action"], see(after), x["change"], x["pay"][:, None], 1. - x["broke"][:, None]], 1).astype(np.float32)).cuda()
    for c in AT:
        now = rows[c * T:(c + 1) * T][None]; state, act = now[..., :25], now[..., 25:31]; ahead = togo(now[0, :, -2]); last = togo(rows[(c - 1) * T:c * T, -2])
        load(run, c - 25); oldw = own_layer(L, [0]); say = lambda k, w: torch.einsum("jnd,jd->n", k[0].double(), w[0])[:700] / 2
        put("older nets, whole (25k acts before)", score(say(L.keys([0], state, act), oldw), ahead))
        s = load(run, c); own = own_layer(L, [0]); prior(None); L.rows[0, :201_000] = rows[:201_000]; L.size[0] = c * T
        mean = L.policy([0], state); here, bare = L.keys([0], state, act), L.keys([0], state, mean)
        note("rms of act lived less this policy's", (act - mean).square().mean().sqrt()); prev = rows[(c - 1) * T:c * T][None]; note("same for the episode before", (prev[..., 25:31] - L.policy([0], prev[..., :25])).square().mean().sqrt())
        note("fixed encoder equals encoder", all(torch.equal(s["fixed_encoder"][k], s["encoder"][k]) for k in s["encoder"]))
        note("share of the episode's variance that goes with the first 100 acts", 1 - ahead[100:].var() / ahead.var()); note("claim spread over what came", say(here, own).std() / ahead.std())
        put("TD7's own", score(say(here, own), ahead)); put("same act of the last episode", score(last, ahead))
        put("today's keys, layer 25k acts old", score(say(here, oldw), ahead))
        g = torch.Generator("cuda").manual_seed(c); rnd = lambda: torch.randn(own.shape, generator=g, device="cuda", dtype=torch.float64) * own.norm() / own.numel() ** .5
        R = [score(say(here, rnd()), ahead) for _ in range(20)]; put("random layer of TD7's size, median of 20", list(np.median(R, 0)))
        put("forward speed alone (state 17th number)", score(state[0, :700, 16].double(), ahead))
        mix = own + rnd(); put("TD7's layer plus noise of its own size", score(say(here, mix), ahead)); mix = own + .1 * rnd(); put("TD7's layer plus noise of a tenth", score(say(here, mix), ahead))
        read = L.read([0], "today")
        H = [read[0][0, j].double().T @ read[0][0, j].double() for j in range(2)]
        for ridge in (1., 100., 1e4):
            hold = ridge * np.mean([float(h.diagonal().sum()) for h in H]) / (c * T) / 257; note(f"directions of 257 with more weight from the record than from the start, ridge {ridge:g}", np.mean([float((torch.linalg.eigvalsh(h) > hold).sum()) for h in H]))
        def solved(name, w0, ridge, rounds=2, read=read):
            prior(w0); w = L.solve([0], "today", "instrument", ridge, rounds, read)[0]; prior(None); put(name, score(say(here, w), ahead)); return w
        W = {r: solved(f"solved, from TD7's layer, ridge {r:g}", None, r) for r in (1., 100., 1e4)}
        for r in (1., 100., 1e4): solved(f"solved, from 0, ridge {r:g}", torch.zeros_like(own), r, 4)
        for r in (1., 100., 1e4): solved(f"solved, from a random layer, ridge {r:g}", rnd(), r, 4)
        solved("solved, from the layer 25k acts old, ridge 100", oldw, 100., 4)
        for n in (5, 25):
            cut = tuple(z[..., (c - n) * T:c * T, :] if z.dim() == 4 else z[:, (c - n) * T:c * T] for z in read); pad = -(n * T) % 2048
            cut = tuple(torch.nn.functional.pad(z, (0, 0, 0, pad)) if z.dim() == 4 else torch.nn.functional.pad(z, (0, pad)) for z in cut)
            solved(f"solved on the last {n}k rows, from TD7's layer, ridge 100", None, 100., 2, cut)
        # the best layer for these keys: fitted to what came, on the five episodes before (none judged)
        X, Y = [], []
        for e in range(c - 5, c): z = rows[e * T:(e + 1) * T][None]; X.append(L.keys([0], z[..., :25], z[..., 25:31])[0, :, :700].double()); Y.append(togo(z[0, :, -2]))
        X, Y = torch.cat(X, 1), torch.cat(Y); w = torch.stack([torch.linalg.solve(q.T @ q + 1e-3 * q.square().mean() * len(q) * torch.eye(257, device="cuda", dtype=torch.float64), q.T @ Y) for q in X])[None]
        put("returns of the last 5 episodes fitted on these keys", score(say(here, w), ahead))
        a, b = say(here, own), say(here, W[100.]); note("correlation of TD7's and the solved claim (ridge 100)", torch.corrcoef(torch.stack([a, b]))[0, 1]); ea, eb = a - ahead, b - ahead; note("correlation of their errors", torch.corrcoef(torch.stack([ea, eb]))[0, 1])
        gr = []
        for w in (own, W[1.], W[100.], oldw, rnd()):
            m = mean.clone().requires_grad_(True); k = L.keys([0], state, m); gr.append(torch.autograd.grad(torch.einsum("jnd,jd->", k[0].double(), w[0]) / 2, m)[0][0, :700])
        cos = lambda p, q: torch.nn.functional.cosine_similarity(p, q, dim=1).mean()
        for n, q in zip(("solved ridge 1", "solved ridge 100", "layer 25k old", "random layer"), gr[1:]): note(f"cosine of the slope along the act with TD7's: {n}", cos(gr[0], q))
        for n, w in (("TD7", own), ("solved ridge 100", W[100.])):
            adv = say(here, w) - say(bare, w); rest = ahead - say(bare, w); note(f"slope of what came on the claimed worth of the act's own noise, {n} (1 if right)", ((adv - adv.mean()) * (rest - rest.mean())).sum() / (adv - adv.mean()).square().sum())
base = np.array(out["TD7's own"]); print("21 episodes. mean of: unexplained share | 1 - r^2 | unexplained, acts 100 to 700 | 1 - r^2 there | claim over what came || median of the first | the first less TD7's, mean (se), over episodes | episodes where it is lower")
for k, v in out.items():
    v = np.array(v); d = v[:, 0] - base[:, 0]; print(f"{k:58}", " ".join(f"{q:8.3f}" for q in v.mean(0)), f"|| {np.median(v[:, 0]):7.3f} | {d.mean():+.3f} ({d.std(ddof=1) / len(d) ** .5:.3f}) | {(d < 0).sum()}")
for k, v in facts.items(): print(f"{k:95} mean {np.mean(v):.3f} sd {np.std(v, ddof=1):.3f} min {np.min(v):.3f} max {np.max(v):.3f}")
for k in ("TD7's own", "solved, from TD7's layer, ridge 1", "solved, from TD7's layer, ridge 100", "same act of the last episode"): print(k, "by moment (3 lives):", *[" ".join(f"{out[k][l * 7 + i][0]:.2f}" for l in range(3)) for i in range(7)], sep=" | ")
