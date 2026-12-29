"""Has the critic fitted the slope its own tape shows, or does it only lack fresh rows?

One-turn misses of the critic saved at 39 (and 49), on the life's own rows: miss = r + g V(s') - Q(s, a) with
V its mean over the act noise at the saved rule, less its mean in the window.  Slope still unlearnt along
d = rule 49 - rule 39, per whole move and episode: 1000 x mean of miss x z.d / .1, z the act noise as it was
drawn, had again from the life's own seed and checked against its acts at each save.
Windows of 5,000 rows: just before the save (trained on), older, and just after (not yet seen).  On fresh
episodes this is +313 at 39 and -371 at 49 (climb_in_the_misses, job 49622).  Rows saved only; no simulator.
A first run (job 49623) used a - m(s) for the noise; the rule's drift since (rms .26 against .1) drowned it,
so nothing was read from it.  The rows after 39 helped to make d, which leans that window upwards.

Guess fixed before running (lead, 28 Dec): on the rows just before the save the unlearnt slope is under half
of the fresh one at both ends (70%): the critic has fitted its tape and lacks news.
If it is as large as on fresh rows, the critic learns too slowly from what it already has.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG, dev = .1, torch.device("cuda")
WINDOWS = (("seen, last 5k", -5000, 5000), ("seen, last 10k", -10000, 10000), ("seen, 10-30k ago", -30000, 20000), ("unseen, next 5k", 0, 5000), ("unseen, next 10k", 0, 10000))
CHUNK = 500


def drawn_noise(a, turns):
    """The act noise of a life, row by row, by replaying its generator."""
    rng = torch.Generator(device=dev).manual_seed(a["seed"] + 100)
    out, k = [torch.randn(1, 6, device=dev, generator=rng)], a["u_q"] + a["u_act"]
    for _ in range(turns // CHUNK):
        torch.empty((CHUNK, k, a["batch_size"]), dtype=torch.int32, device=dev).random_(generator=rng)
        out.append(torch.empty((CHUNK, 6), device=dev).normal_(generator=rng))
        torch.empty((CHUNK, k, a["batch_size"], 6), device=dev).normal_(generator=rng)
    return torch.cat(out)[:turns]


@torch.no_grad()
def main():
    configure_runtime()
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        cks = [os.path.join(rd, f"ckpt_ep{e}.pt") for e in (49, 39)]
        if any(k in bn for k in SKIP) or not all(map(os.path.exists, cks)):
            continue
        D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D["ep_returns"], float)
        C = [torch.load(c, map_location=dev, weights_only=False) for c in cks]
        if len(er) < 95 or er[45:50].mean() < 2000 or C[0]["args"]["act_width"] != 128:
            continue
        nets = []
        for c in C:
            a = ActorNet(17, 6, 128).to(dev)
            a.load_state_dict(c["actor"])
            nets.append(a.net)
        qs = []
        for c in C:
            q = WorthNet(17, 6, c["args"]["q_width"]).to(dev)
            q.load_state_dict(c["worth"])
            qs.append(q.requires_grad_(False))
        n = [int(c["step"]) for c in C]
        lives.append(dict(name=short_life_name(bn), nets=nets, om=[c["obs_mean"].float() for c in C], os=[c["obs_std"].float() for c in C],
                          q=qs, n=n, g=C[0]["args"].get("gamma") or 1.0, rows=[D[k].float() for k in ("S", "A", "R", "Sn")] + [drawn_noise(C[0]["args"], 70000).cpu()]))
        L, off = lives[-1], []
        for c, net in zip(C, nets):
            w = slice(int(c["step"]), int(c["step"]) + 1)
            x, a, z = (L["rows"][k][w].to(dev) for k in (0, 1, 4))
            m = net(((x - c["obs_mean"].float().to(dev)) / c["obs_std"].float().to(dev)).clamp(-10, 10)).clamp(-1, 1)
            off.append((a - (m + SIG * z).clamp(-1, 1)).square().mean().sqrt().item())
        print(f"{L['name'][:18]:18s} act less rule and redrawn noise, rms at 49, 39: {off[0]:.3f} {off[1]:.3f}")
        if max(off) > .001:
            lives.pop()
    J = len(lives)
    one = lives[0]["nets"][0]
    P = [stack_module_state([L["nets"][i] for L in lives])[0] for i in (0, 1)]
    call = vmap(lambda p, x: functional_call(one, (p, {}), (x,)))
    om = [torch.stack([L["om"][i] for L in lives])[:, None] for i in (0, 1)]
    os_ = [torch.stack([L["os"][i] for L in lives])[:, None] for i in (0, 1)]
    norm = lambda s, i: ((s - om[i]) / os_[i]).clamp(-10, 10)
    rule = lambda s, i: call(P[i], norm(s, i)).clamp(-1, 1)

    oneq = lives[0]["q"][0].net
    PQ = [stack_module_state([L["q"][i].net for L in lives])[0] for i in (0, 1)]
    worth = vmap(lambda p, x: functional_call(oneq, (p, {}), (x,)))

    E = torch.randn(8, 1, 1, 6, device=dev) * SIG
    g = torch.tensor([L["g"] for L in lives], device=dev)[:, None]
    for i, end in ((1, "39"), (0, "49")):
        print(f"critic and rule saved at {end}: slope along the move still in the misses")
        for name, lag, size in WINDOWS:
            S, A, R, Sn, z = (torch.stack([L["rows"][k][L["n"][i] + lag : L["n"][i] + lag + size] for L in lives]).to(dev) for k in range(5))
            m, d = rule(S, i), rule(S, 0) - rule(S, 1)
            q = worth(PQ[i], torch.cat((norm(S, i), A.clamp(-1, 1)), 2))[..., 0]
            mn, sn = rule(Sn, i), norm(Sn, i)
            v = sum(worth(PQ[i], torch.cat((sn, (mn + e).clamp(-1, 1)), 2))[..., 0] for e in E) / 8
            u, line = (z * d).sum(2) / SIG, f"   {name:17s}"
            for tag, disc in (("undiscounted", 1.0), ("own discount", g)):
                miss = R.view(J, -1) + disc * v - q
                y = 1000 * (miss - miss.mean(1, True)) * u
                x = y.mean(1).cpu().numpy()
                own = (y.view(J, 25, -1).mean(2).std(1) / 5).median().item()
                line += f" {tag}: {x.mean():+5.0f} ± {x.std(ddof=1) / J ** .5:3.0f}, median {np.median(x):+5.0f}, up {(x > 0).sum():2d}/{J}, noise a life {own:3.0f}, miss {miss.std(1).mean():.2f} |"
            print(line)


if __name__ == "__main__":
    main()
