"""Where does the all-ages fit lose the cost of a fall: on the lived rows themselves, or only away from them?

solved_at_all_ages.py, `trained`, prices a fall some six times too cheap with features that can hold the price (the fit
of the pay that followed holds it).  At 5 a turn its price is that of some 100 turns down, so perhaps the fit lets 1 part in
100 get up each turn.  Read here on the life's own rows, with a count beside the pay: C_h, the turns still to be spent down, solves the
same equation with 1 for a turn down in place of the pay.  For each spell down of 50 turns or more: the C claimed at the ages lived,
against the turns down that did follow in the episode; the mean signed miss of the equation; and Astra's test, that
sum over the spell of log(1 + 1/C) - log C_first is over log(1/delta) with chance at most delta if C is true.
Limits: C is claimed for today's rule, the spell was lived by the rules of then (last ten episodes apart); C is put at 1 at least.
Ridge 1e-7, the median pick there.  Guesses fixed before running (lead, 28 Dec): old lives, longest spells, the mean C
claimed is under a third of the turns that followed (70%); mean signed miss of the pay on down rows at 500 left within .5 a turn (65%);
the test passed by more than log(50,000/.05) in over half the old lives (60%).  Argument: natural or old.
"""
import os
import sys

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME, SIG, ROWS, dev = "/var/tmp/oab/lead", .1, 50000, torch.device("cuda")
RIDGE = 1e-7


@torch.no_grad()
def main():
    configure_runtime()
    K = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location=dev, weights_only=False)
    W, J = K["minds"][list(K["critics"]).index("saved")], len(K["lives"])
    C = [torch.load(f"{HOME}/{n}/ckpt_ep49.pt", map_location=dev, weights_only=False) for n in K["lives"]]
    assert all(int(c["step"]) == ROWS for c in C)
    nets = []
    for c in C:
        a = ActorNet(17, 6, 128).to(dev)
        a.load_state_dict(c["actor"])
        nets.append(a.net)
    P, one = stack_module_state(nets)[0], nets[0]
    trunk = WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net[:-1]
    body = {k: v for k, v in W.items() if not k.startswith("9.")}
    torch.manual_seed(1)
    new = stack_module_state([WorthNet(17, 6, C[0]["args"]["q_width"]).to(dev).net[:-1] for _ in C])[0]
    call, hidden = (vmap(lambda p, x, n=n: functional_call(n, (p, {}), (x,))) for n in (one, trunk))
    om, sd = (torch.stack([c[k].float() for c in C])[:, None] for k in ("obs_mean", "obs_std"))
    norm = lambda s: ((s - om) / sd).clamp(-10, 10)
    rule = lambda n: call(P, n).clamp(-1, 1)
    gen = torch.Generator(device=dev).manual_seed(321)

    def feats(s, a):
        """The saved critic's last hidden layer, then that of an untaught one."""
        x = torch.cat((norm(s), a), 2)
        return torch.cat((hidden(body, x), hidden(new, x)), 2)

    def home(s, draws=4):
        """Features at the rule's own act, over the act noise."""
        m, z = rule(norm(s)), [SIG * torch.randn(*s.shape[:2], 6, device=dev, generator=gen) for _ in range(draws // 2)]
        return sum(feats(s, (m + w * q).clamp(-1, 1)) for q in z for w in (1, -1)) / draws

    # the life's rows
    rows = [torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True) for n in K["lives"]]
    S, A, R, N = (torch.stack([r[k][:ROWS].float() for r in rows]).to(dev) for k in ("S", "A", "R", "Sn"))
    assert (S[:, 1:1000] - N[:, :999]).abs().max() < 1e-4
    turn = torch.arange(ROWS, device=dev) % 1000
    left = (1000 - turn).expand(J, -1)
    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    assert (S[:, 1000] - N[:, 999]).abs().max() > 1e-3  # the last landing of an episode is its own, not the next start
    F1 = torch.cat([home(N[:, i : i + 2500], 16) for i in range(0, ROWS, 2500)], 1)
    width = F0.shape[2] // 2
    lying = S[..., 1].abs() > 1.5
    say = lambda x: f"mean {np.mean(x):8.2f}, median {np.median(x):8.2f}"
    kept, misses = [], {h: [] for h in (100, 500, 900)}
    for j in range(J):
        one1 = torch.ones(ROWS, 1, device=dev, dtype=torch.double)
        X, Y = (torch.cat((f[j, :, :width].double(), one1), 1) for f in (F0, F1))
        y = torch.stack((R[j].double(), lying[j].double()), 1)
        M = X.mT @ X
        scale = M.diagonal() + 1e-9 * M.diagonal().max()
        L = torch.linalg.cholesky(M + (RIDGE * scale).diag_embed())
        step, c = torch.cholesky_solve(X.mT @ Y, L), torch.cholesky_solve(X.mT @ y, L)
        w = torch.zeros(1001, X.shape[1], 2, device=dev, dtype=torch.double)
        for h in range(1, 1001):
            w[h] = c + step @ w[h - 1]
        for h, box in misses.items():
            m = y + Y @ w[h - 1] - X @ w[h]
            if lying[j].sum() > 200:
                box.append([m[lying[j], 0].mean().item(), m[lying[j], 1].mean().item(), m[~lying[j], 0].mean().item(), m[~lying[j], 1].mean().item()])
        claim = (X[:, :, None] * w[left[j]]).sum(1).cpu().numpy()  # pay and turns down to come, at the age lived
        real = y.view(50, 1000, 2).flip(1).cumsum(1).flip(1).flatten(0, 1).cpu().numpy()
        for ep in range(50):
            edge = np.flatnonzero(np.diff(np.concatenate(([0], lying[j, ep * 1000 : ep * 1000 + 1000].cpu().numpy().astype(int), [0]))))
            for a, b in zip(edge[::2] + ep * 1000, edge[1::2] + ep * 1000):
                if b - a >= 50:
                    C = claim[a:b, 1].clip(1)
                    kept.append([j, ep, b - a, C.mean(), real[a:b, 1].mean(), claim[a:b, 0].mean(), real[a:b, 0].mean(), np.log1p(1 / C[1:]).sum() - np.log(C[0]), C[0], real[a, 1]])
    print(f"{sys.argv[1]}, {J} lives, {len(misses[500])} with over 200 rows down")
    for h, box in misses.items():
        x = np.array(box)
        print(f"  {h} left, mean signed miss a turn: down, pay {say(x[:, 0])}, count {np.median(x[:, 1]):+.4f}; upright, pay {say(x[:, 2])}, count {np.median(x[:, 3]):+.4f}")
    k = np.array(kept)
    longest = np.array([g[g[:, 2].argmax()] for g in (k[k[:, 0] == j] for j in np.unique(k[:, 0]))])
    bar = np.log(ROWS / .05)
    for name, x in (("all spells of 50 or more", k), ("the longest of each life", longest), ("of the last ten episodes", k[k[:, 1] >= 40])):
        if len(x):
            print(f"  {name}: {len(x)} in {len(np.unique(x[:, 0]))} lives, median length {np.median(x[:, 2]):.0f} | turns down to come along it, claimed {say(x[:, 3])}, lived {say(x[:, 4])} | at entry claimed {say(x[:, 8])}, lived {say(x[:, 9])} | pay to the end, claimed {say(x[:, 5])}, lived {say(x[:, 6])} | test {say(x[:, 7])}, over {bar:.1f} in {(x[:, 7] > bar).sum()}; claim under a third of the lived in {(x[:, 3] < x[:, 4] / 3).sum()}")


if __name__ == "__main__":
    main()
