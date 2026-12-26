"""What the actor needs of a critic is which act is better, and solved_offline.py has no truth for that. The body has no chance and its record holds the whole state but the way made (which nothing reads),
so the truth can be had: from places of the judged episode, one act changed, then the saved policy without noise for 400 acts; gamma as TD7's.
Critics: TD7's own and layers solved as in the job. Changed acts: 12 drawn within .2 of the policy's, and a step of length .2 up each critic's own slope. Run from the repo root through mlq."""
import glob, numpy as np, torch, mujoco, gymnasium
from concurrent.futures import ThreadPoolExecutor
from mujoco import rollout
from cleanrl.shared.td7_solved import SolvedArm, SolvedTD7
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

T, G, H, P, D = 1000, .99, 400, 64, 12
torch.cuda.set_per_process_memory_fraction(.155); torch.manual_seed(1); L = SolvedTD7([SolvedArm(solve="today")], [initial_networks(1, 25, 6, 18)], 25, 6, 18, 201_000, T, compile=False); own_layer = SolvedTD7.own_last_layer
model = gymnasium.make("HalfCheetah-v4").unwrapped.model; threads = 4; pool = ThreadPoolExecutor(threads); data = [mujoco.MjData(model) for _ in range(threads)]
see = lambda o: np.concatenate([np.sin(o[..., :8]), np.cos(o[..., :8]), o[..., 8:]], -1)
to = lambda x: torch.from_numpy(np.asarray(x, np.float32)).cuda()
def step(full, a):
    c = np.repeat(a[:, None], 5, 1).astype(np.float64); cut = np.array_split(np.arange(len(a)), threads)
    new = np.concatenate(list(pool.map(lambda q: rollout.rollout(model, q[0], full[q[1]].copy(), c[q[1]].copy())[0][:, -1], zip(data, cut)))); return new, (new[:, 0] - full[:, 0]) / .05 - .1 * np.square(a).sum(1)
def full_of(o): return np.concatenate([np.zeros((len(o), 1)), o], 1)   # way made, the 8 other places, 9 speeds
rows_, err = [], []
for run in [sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_control_{n}__1__*"))[-1] for n in (301, 302, 303)]:
    x = np.load(f"{run}/steps.npy", mmap_mode="r")[:206_000]; obs = x["obs"].astype(np.float64); after = obs + x["change"]; go = x["episode"][1:] == x["episode"][:-1]; after[:-1][go] = obs[1:][go]
    rows = to(np.concatenate([see(obs), x["action"], see(after), x["change"], x["pay"][:, None], 1. - x["broke"][:, None]], 1))
    for c in range(50, 201, 25):
        s = torch.load(f"{run}/pay_{(c - 25) * T}.cleanrl_model", map_location="cpu", weights_only=False)
        for net in ("actor", "encoder", "fixed_encoder", "critic"): L._write(net, 0, s[net])
        old = own_layer(L, [0]); s = torch.load(f"{run}/pay_{c * T}.cleanrl_model", map_location="cpu", weights_only=False)
        for net in ("actor", "encoder", "fixed_encoder", "critic"): L._write(net, 0, s[net])
        L.rows[0, :201_000] = rows[:201_000]; L.size[0] = c * T; own = own_layer(L, [0]); L.own_last_layer = lambda ks: own_layer(L, ks); read = L.read([0], "today")
        W = {"TD7": own} | {f"solved, ridge {r:g}": L.solve([0], "today", "instrument", r, 2, read)[0] for r in (1., 100., 1e4)}
        W["solved, 'error', ridge 100"] = L.solve([0], "today", "error", 100., 2, read)[0]
        L.own_last_layer = lambda ks: torch.zeros_like(own); W["solved from 0, ridge 100"] = L.solve([0], "today", "instrument", 100., 4, read)[0]; L.own_last_layer = lambda ks: own_layer(L, ks)
        g = torch.Generator("cuda").manual_seed(c); W["layer 25k acts old"] = old; W["random layer"] = torch.randn(own.shape, generator=g, device="cuda", dtype=torch.float64) * own.norm() / own.numel() ** .5
        i = c * T + np.linspace(0, 699, P).astype(int); o = obs[i]; st = to(see(o))[None]
        one, pay = step(full_of(o), x["action"][i]); err.append((np.abs(one[:, 1:] - after[i]).max(), np.abs(pay - x["pay"][i]).max()))
        mean = L.policy([0], st); acts = [mean] + [(mean + .2 * (2 * torch.rand(mean.shape, generator=g, device="cuda") - 1)).clamp(-1, 1) for _ in range(D)]
        for w in W.values():
            m = mean.clone().requires_grad_(True); q = torch.autograd.grad(torch.einsum("jnd,jd->", L.keys([0], st, m)[0].double(), w[0]), m)[0]; acts.append((mean + .2 * q / q.norm(dim=2, keepdim=True).clamp(min=1e-12)).clamp(-1, 1))
        B = len(acts); A = torch.cat(acts, 1); S = st.repeat(1, B, 1); claims = {n: (torch.einsum("jnd,jd->n", L.keys([0], S, A)[0].double(), w[0]) / 2).view(B, P).cpu().numpy() for n, w in W.items()}
        full = np.tile(full_of(o), (B, 1)); a = A[0].double().cpu().numpy(); worth = np.zeros(B * P)
        for h in range(H):
            full, pay = step(full, a); worth += G ** h * pay
            with torch.no_grad(): a = L.policy([0], to(see(full[:, 1:]))[None])[0].double().cpu().numpy()
        worth = worth.reshape(B, P); true = worth - worth[0]; rows_.append((c, true, {n: v - v[0] for n, v in claims.items()}, worth[0].mean()))
print("replayed one act from the record: largest miss in state, in pay", np.max(err, 0)); names = list(rows_[0][2]); se = lambda v: f"{np.mean(v):+.3f} ({np.std(v, ddof=1) / len(v) ** .5:.3f})"
print("worth of a place", np.mean([r[3] for r in rows_]).round(1), "| true spread between the 12 drawn acts at one place", np.mean([r[1][1:1 + D].std(0).mean() for r in rows_]).round(2), "| best of the 12 over the policy's act", se([r[1][1:1 + D].max(0).mean() for r in rows_]), "| a drawn act over the policy's", se([r[1][1:1 + D].mean() for r in rows_]))
def rho(t, q): t, q = t - t.mean(0), q - q.mean(0); return ((t * q).sum(0) / np.sqrt((t ** 2).sum(0) * (q ** 2).sum(0) + 1e-30)).mean()
print("21 episodes, mean (se): correlation over the 12 acts at one place | slope of the truth on the claim | true gain of the act it likes best of the 12 | true gain of .2 up its slope, all | less TD7's | first half of moments | second half | median place | what it claims for that")
for j, n in enumerate(names):
    dr = [(r[1][1:1 + D], r[2][n][1:1 + D]) for r in rows_]; up = np.array([r[1][1 + D + j].mean() for r in rows_]); td = np.array([r[1][1 + D].mean() for r in rows_]); early = np.array([r[0] <= 100 for r in rows_])
    print(f"{n:28}", se([rho(*q) for q in dr]), "|", se([((t - t.mean(0)) * (q - q.mean(0))).sum() / ((q - q.mean(0)) ** 2).sum() for t, q in dr]), "|", se([np.take_along_axis(t, q.argmax(0)[None], 0).mean() for t, q in dr]), "|", se(up), "|", se(up - td), "|", se(up[early]), "|", se(up[~early]), "|", se([np.median(r[1][1 + D + j]) for r in rows_]), "|", se([r[2][n][1 + D + j].mean() for r in rows_]))
