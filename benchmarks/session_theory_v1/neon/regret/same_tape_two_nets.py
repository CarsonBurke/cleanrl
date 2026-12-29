"""On one and the same tape, do TD7's networks judge acts not lived better than v5's?

Swapping only the networks nearly doubled late pay (belief/WHAT_IS_MISSING.md, one life each), but then the places met,
the taking of the updates and the carrying to other acts all change together.  Here the tape and the rule are held.
Each of 16 saved lives is cut at episode 10 and at 39.  On the rows before the cut a critic of the saved rule of that
age (act noise .1, discount .99, episode ends no ends) is taught from fresh, by the same lessons for every form: the
same rows in the same order, 15,000 updates of 256, Adam 3e-4, Huber, one critic, copies every 100 updates.  Forms:
  v5     v5's net on normalised places
  shape  TD7's critic without its encoder, raw places
  td7    TD7's critic with its encoder, taught to foretell the code of the next place, raw places
Graded in the simulator (a measurement; nothing of it goes back): at 128 places a tape, drawn from the last five
episodes before the cut before any net is taught, act x against the rule's own mean act a, then the saved rule for 400
turns under the same noise.  Y is the difference in discounted pay.  x is  far: drawn from the whole box;  mid: the
rule's act moved by .3 a joint;  lived: the act on the tape (its row was taught).
With c = q(s,x) - q(s,a) and b = (pay difference really had in the turn) + .99 (V at the landing of x - V at that of a),
V the critic's own mean over the rule's noisy act, c - Y = (c - b) + (b - Y): misread act, misread landing (Astra).
Score 2cY - c^2 (nought for no claim; the true contrast scores most), the same for b, E(c-b)^2, and twice the cross
term.  Lives are the units; differences between forms are paired, on the same Y.  Beside it the rms miss of one lesson
on the tape, and of the level q(s,a) against the pay had.
It compares forms given v5's tapes and rules.  It cannot say that a gap online is due to the places met (Astra).

Guesses fixed before running (lead, 29 Dec): cut 39, far: td7 above v5 in at least 12 of 16 lives (45%); that gain
larger in b than in c - b (60%); lived acts: td7 and v5 within two errors (65%); td7 above shape on far, two errors (45%).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mujoco import rollout
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, dev, GAMMA, SIG = "/var/tmp/oab/lead", torch.device("cuda"), .99, .1
CUTS, UPDATES, BATCH, COPY, PLACES, TURNS, THREADS = (10, 39), 15000, 256, 100, 128, 400, 8
KINDS = ("far", "mid", "lived")
l1 = lambda x: x / x.abs().mean(-1, keepdim=True).clamp(min=1e-8)


class Critic(nn.Module):
    def __init__(self, codes):
        super().__init__()
        self.q0, self.q1 = nn.Linear(23, 256), nn.Linear(256 + 2 * codes, 256)
        self.q2, self.q3 = nn.Linear(256, 256), nn.Linear(256, 1)

    def forward(self, s, a, *codes):
        h = l1(self.q0(torch.cat((s, a), -1)))
        return self.q3(F.elu(self.q2(F.elu(self.q1(torch.cat((h, *codes), -1))))))[..., 0]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.s = nn.Sequential(nn.Linear(17, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 256))
        self.a = nn.Sequential(nn.Linear(262, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 256))

    def forward(self, s, a):
        z = l1(self.s(s))
        return self.a(torch.cat((z, a), -1)), z


class V5(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = WorthNet(17, 6, 256).net

    def forward(self, s, a):
        return self.net(torch.cat((s, a), -1))[..., 0]


def stacked(make, m):
    nets = [make().to(dev) for _ in range(m)]
    P = {k: v.detach().clone().requires_grad_() for k, v in stack_module_state(nets)[0].items()}
    one = nets[0]
    return P, vmap(lambda p, *x: functional_call(one, p, x))


def main():
    configure_runtime()
    torch.cuda.set_per_process_memory_fraction(.12)
    began = time.time()
    lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
    tapes = [torch.load(f"{HOME}/{n}/life_rows.pt", weights_only=False, mmap=True) for n in lives]
    C = [torch.load(f"{HOME}/{n}/ckpt_ep{c:02d}.pt", map_location=dev, weights_only=False) for c in CUTS for n in lives]
    L, M = len(lives), len(C)
    ends = torch.tensor([c["step"] for c in C], device=dev)
    S, A, R, Sn = (torch.stack([t[k][:int(ends.max())] for t in tapes]).to(dev).repeat(len(CUTS), *[1] * (tapes[0][k].dim())) for k in ("S", "A", "R", "Sn"))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    heads = []
    for c in C:
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        heads.append(a.net)
    Pr, hd = stack_module_state(heads)[0], heads[0]
    act = vmap(lambda p, x: functional_call(hd, p, (x,)))
    rule = lambda s: act(Pr, norm(s)).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(77)
    every = torch.arange(M, device=dev)[:, None]

    # places and acts, before any net is taught
    row = ends[:, None] - 1 - torch.randint(0, 5000, (M, PLACES), device=dev, generator=gen)
    cluster = row // 1000
    s0 = S[every, row]
    with torch.no_grad():
        a0 = rule(s0)
    X = torch.stack((a0, torch.rand(M, PLACES, 6, device=dev, generator=gen) * 2 - 1,
                     (a0 + .3 * torch.randn(M, PLACES, 6, device=dev, generator=gen)).clamp(-1, 1), A[every, row]), 2)  # members, places, acts

    # the simulator
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__import__("gymnasium").__file__), "envs/mujoco/assets/half_cheetah.xml"))
    datas, k = [mujoco.MjData(model) for _ in range(THREADS)], 4
    B = M * PLACES * k
    state = np.zeros((B, model.nq + model.nv))
    state[:, 1:] = s0[:, :, None].expand(-1, -1, k, -1).reshape(B, 17).double().cpu().numpy()
    see = lambda st: torch.from_numpy(st[:, 1:].astype(np.float32)).to(dev).view(M, PLACES * k, 17)
    turn = lambda d, st, u: rollout.rollout(model, d, st, np.repeat(u[:, None], 5, 1))[0][:, -1]
    G, a = torch.zeros(B, device=dev, dtype=torch.float64), X.flatten(1, 2)
    with torch.no_grad(), ThreadPoolExecutor(THREADS) as pool:
        for t in range(TURNS):
            u = a.reshape(B, 6).double().cpu().numpy()
            x = state[:, 0].copy()
            state = np.concatenate(list(pool.map(turn, datas, np.array_split(state, THREADS), np.array_split(u, THREADS))))
            pay = (state[:, 0] - x) / (5 * model.opt.timestep) - .1 * (u ** 2).sum(1)
            pay = torch.from_numpy(pay).to(dev)
            G += GAMMA ** t * pay
            o = see(state)
            if t == 0:
                r1, s1 = pay.view(M, PLACES, k), o.view(M, PLACES, k, 17)
            z = torch.randn(M, PLACES, 1, 6, device=dev, generator=gen).expand(-1, -1, k, -1).flatten(1, 2)
            a = (rule(o) + SIG * z).clamp(-1, 1)
    G = G.view(M, PLACES, k)
    back = (s1[:, :, 3] - Sn[every, row]).abs().amax(-1)
    print(f"{L} lives, cuts {CUTS}, graded in {time.time() - began:.0f} s; the taped act lands where the tape says: median miss {back.median().item():.1e}, 99% {back.flatten().quantile(.99).item():.1e}; its pay off by {(r1[:, :, 3] - R[every, row]).abs().median().item():.1e}", flush=True)
    Y = G[:, :, 1:] - G[:, :, :1]

    res = {}
    for form in ("v5", "shape", "td7"):
        start = time.time()
        torch.manual_seed(1)
        P, q = stacked(V5 if form == "v5" else lambda: Critic(256 if form == "td7" else 0), M)
        view = norm if form == "v5" else (lambda s: s)
        groups, enc = list(P.values()), form == "td7"
        if enc:
            E, code = stacked(Encoder, M)
            groups += list(E.values())
            E1, E2 = ({n: v.detach().clone() for n, v in E.items()} for _ in range(2))
        T = {n: v.detach().clone() for n, v in P.items()}
        opt = torch.optim.Adam(groups, lr=3e-4, fused=True)

        def lesson(s, a, r, sn, an):
            with torch.no_grad():
                now, then = ((code(E1, s, a), code(E2, sn, an)) if enc else ((), ()))
                y = r + GAMMA * q(T, view(sn), an, *then)
            miss = q(P, view(s), a, *now) - y
            w = miss.abs()
            loss = torch.where(w < 1, .5 * miss.square(), w).mean(1).sum()
            if enc:
                with torch.no_grad():
                    goal = l1(vmap(lambda p, x: functional_call(codes, p, (x,)))({n[2:]: v for n, v in E.items() if n.startswith("s.")}, sn))
                loss = loss + (code(E, s, a)[0] - goal).square().mean((1, 2)).sum()
            return loss, miss.detach()
        codes = Encoder().to(dev).s
        fast = torch.compile(lesson)
        order, total = torch.Generator(device=dev).manual_seed(5), 0
        for i in range(UPDATES):
            ind = (torch.rand(M, BATCH, device=dev, generator=order) * ends[:, None]).long()
            s, a, r, sn = (v[every, ind] for v in (S, A, R, Sn))
            with torch.no_grad():
                an = (rule(sn) + SIG * torch.randn(a.shape, device=dev, generator=order)).clamp(-1, 1)
            loss, miss = fast(s, a, r, sn, an)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i >= UPDATES - COPY:
                total = total + miss.square().mean(1)
            elif (i + 1) % COPY == 0:
                with torch.no_grad():
                    torch._foreach_copy_(list(T.values()), list(P.values()))
                    if enc:
                        torch._foreach_copy_(list(E2.values()), list(E1.values()))
                        torch._foreach_copy_(list(E1.values()), list(E.values()))
        with torch.no_grad():
            read = lambda s, a: q(P, view(s), a, *(code(E1, s, a) if enc else ()))
            wide = lambda v: v.flatten(1, 2)
            Q = read(wide(s0[:, :, None].expand(-1, -1, k, -1)), wide(X)).view(M, PLACES, k).double()
            g2, V, m1 = torch.Generator(device=dev).manual_seed(9), 0, rule(wide(s1))
            for _ in range(32):
                z = SIG * torch.randn(M, PLACES, 1, 6, device=dev, generator=g2).expand(-1, -1, k, -1).flatten(1, 2)
                V = V + (read(wide(s1), (m1 + z).clamp(-1, 1)) + read(wide(s1), (m1 - z).clamp(-1, 1))).view(M, PLACES, k).double() / 64
            c, bb = Q[:, :, 1:] - Q[:, :, :1], r1 + GAMMA * V
            b = bb[:, :, 1:] - bb[:, :, :1]
        res[form] = {"score of c": 2 * c * Y - c ** 2, "score of b": 2 * b * Y - b ** 2, "E(c-b)^2": (c - b) ** 2, "2(c-b)(b-Y)": 2 * (c - b) * (b - Y),
                     "size of c^2": c ** 2, "cY": c * Y, "lesson": (total / COPY).sqrt(), "level": (Q[:, :, 0] - G[:, :, 0]).square().mean(1).sqrt(), "bias": (Q[:, :, 0] - G[:, :, 0]).mean(1)}
        print(f"  {form}: taught in {time.time() - start:.0f} s", flush=True)

    torch.save({"res": res, "Y": Y, "cluster": cluster, "lives": lives, "cuts": CUTS, "G": G, "X": X}, f"{HOME}/same_tape_two_nets.pt")
    say = lambda v: f"{v.mean().item():8.1f} ± {v.std().item() / L ** .5:5.1f} ({int((v > 0).sum())}/{L})"
    for j, cut in enumerate(CUTS):
        w = slice(j * L, j * L + L)
        print(f"\ncut at episode {cut}: pay of the rule {G[w, :, 0].mean().item():.0f} discounted")
        print("  one lesson's rms miss, level's rms miss, level's bias: " + " | ".join(f"{f} {res[f]['lesson'][w].mean().item():.2f}, {res[f]['level'][w].mean().item():.0f}, {res[f]['bias'][w].mean().item():+.0f}" for f in res))
        for i, kind in enumerate(KINDS):
            y = Y[w, :, i]
            print(f"  {kind}: Y mean {y.mean().item():.1f}, mean Y^2 {(y ** 2).mean().item():.0f}")
            for key in ("score of c", "score of b", "E(c-b)^2", "2(c-b)(b-Y)"):
                v = {f: res[f][key][w, :, i].mean(1) for f in res}
                print(f"    {key:12s} " + " | ".join(f"{f} {say(v[f])}" for f in res) + f" || td7 - v5 {say(v['td7'] - v['v5'])} | td7 - shape {say(v['td7'] - v['shape'])}")
            print("    best factor  " + " | ".join(f"{f} {(res[f]['cY'][w, :, i].mean() / res[f]['size of c^2'][w, :, i].mean()).item():.2f}" for f in res))
    print(f"\n{time.time() - began:.0f} s in all")


if __name__ == "__main__":
    main()
