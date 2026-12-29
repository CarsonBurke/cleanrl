"""Down, does the fit think well of any act not lived there, or only of those today's rule picked?

leak_by_act_or_row.py: on the lived rows down, the all-ages fit loses the price of a fall in the claim that today's rule would do
better there than the act lived, by 4 to 5 a turn.  Today's rule was made by climbing a critic on these same features, so it may
sit where their errors flatter (the best of many noisy claims is claimed too high).  Or the fit may flatter every act far from the lived.
Same fit, same rows down (spells of 50 turns or more), claims at the age lived, each less the claim for the act lived there:
  rule    today's rule's acts        other   an act lived at another row down of the same life, drawn at random
  box     an act drawn evenly        turned  today's rule's mean act with its way from the lived act reversed, kept in the box
Guesses fixed before running (lead, 28 Dec), old lives, longest spells, medians: `other` under a third of `rule` (60%), `box` under half of
it (50%), `turned` under a third (60%).  Natural lives, all three as said (30%).  Argument: natural or old.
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
RIDGE = tuple(10.0 ** k for k in range(-8, 1))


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
    def rule_of(j, S):
        return functional_call(one, ({k: v[j] for k, v in P.items()}, {}), (((S[j] - om[j]) / sd[j]).clamp(-10, 10),)).clamp(-1, 1)[None]

    def trunk_of(j, S, a):
        return functional_call(trunk, ({k: v[j] for k, v in body.items()}, {}), (torch.cat((((S[j] - om[j]) / sd[j]).clamp(-10, 10), a[0]), 1),)).double()

    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    assert (S[:, 1000] - N[:, 999]).abs().max() > 1e-3  # the last landing of an episode is its own, not the next start
    F1 = torch.cat([home(N[:, i : i + 2500], 16) for i in range(0, ROWS, 2500)], 1)
    width = F0.shape[2] // 2
    lying = S[..., 1].abs() > 1.5
    fold, sizes = (torch.arange(ROWS, device=dev) // 1000) % 4, torch.tensor(RIDGE, device=dev, dtype=torch.double)
    kept = []
    for j in range(J):
        one1 = torch.ones(ROWS, 1, device=dev, dtype=torch.double)
        X, Y = (torch.cat((f[j, :, :width].double(), one1), 1) for f in (F0, F1))
        y = torch.stack((R[j].double(), lying[j].double()), 1)
        d = X.shape[1]
        z = torch.cat((y, Y, X), 1)
        M = torch.stack([z[fold == i].mT @ z[fold == i] for i in range(4)])
        scale = M.sum(0).diagonal()[2 + d :]
        scale = scale + 1e-9 * scale.max()

        def ages(M, sizes):
            """Weights of pay and count, sizes x 1001 x d x 2."""
            L = torch.linalg.cholesky(M[2 + d :, 2 + d :] + (sizes[:, None] * scale).diag_embed())
            step = torch.cholesky_solve(M[2 + d :, : 2 + d].expand(len(sizes), -1, -1), L)
            w = torch.zeros(len(sizes), 1001, d, 2, device=dev, dtype=torch.double)
            for h in range(1, 1001):
                w[:, h] = step[:, :, :2] + step[:, :, 2:] @ w[:, h - 1]
            return w

        off = 0
        for i in range(4):
            w = ages(M.sum(0) - M[i], sizes)[..., 0]
            v = torch.cat((torch.ones_like(w[:, 1:, :1]), 0 * w[:, 1:, :1], w[:, :-1], -w[:, 1:]), 2)
            off = off + ((v @ M[i]) * v).sum((1, 2)).nan_to_num(torch.inf, torch.inf)
        k = int(off.argmin())
        w = ages(M.sum(0), sizes[k : k + 1])[0]
        idx = torch.nonzero(lying[j])[:, 0]
        if not len(idx):
            continue
        lived, m = A[j : j + 1], rule_of(j, S)
        tries = {"rule": [(m + SIG * torch.randn(m.shape, device=dev, generator=gen)).clamp(-1, 1) for _ in range(8)],
                 "other": [lived[:, idx[torch.randint(0, len(idx), (ROWS,), device=dev, generator=gen)]] for _ in range(8)],
                 "box": [torch.rand(m.shape, device=dev, generator=gen) * 2 - 1 for _ in range(8)], "turned": [(2 * lived - m).clamp(-1, 1)]}
        at = lambda a: (torch.cat((trunk_of(j, S, a), one1), 1) * w[left[j], :, 0]).sum(1)
        base = at(lived)
        lift = [torch.stack([at(a) - base for a in v]).mean(0).cpu().numpy() for v in tries.values()]
        away = [torch.stack([(a - lived).norm(dim=2)[0] / SIG for a in v]).mean(0).cpu().numpy() for v in tries.values()]
        for ep in range(50):
            edge = np.flatnonzero(np.diff(np.concatenate(([0], lying[j, ep * 1000 : ep * 1000 + 1000].cpu().numpy().astype(int), [0]))))
            for a, b in zip(edge[::2] + ep * 1000, edge[1::2] + ep * 1000):
                if b - a >= 50:
                    kept.append([j, ep, b - a, *(x[a:b].mean() for x in lift), *(x[a:b].mean() for x in away), np.log10(RIDGE[k])])
    print(f"{sys.argv[1]}, {J} lives")
    k = np.array(kept)
    longest = np.array([g[g[:, 2].argmax()] for g in (k[k[:, 0] == j] for j in np.unique(k[:, 0]))])
    for name, x in (("all spells of 50 or more", k), ("the longest of each life", longest), ("of the last ten episodes", k[k[:, 1] >= 40])):
        if len(x):
            say = lambda c: f"{np.median(x[:, c]):+.3f} ({np.quantile(x[:, c], .25):+.3f} to {np.quantile(x[:, c], .75):+.3f})"
            print(f"  {name}: {len(x)} in {len(np.unique(x[:, 0]))} lives; medians (quarters): length {say(2)}, ridge {say(11)}")
            for i, n in enumerate(("rule", "other", "box", "turned")):
                print(f"     {n:6s} claimed over the act lived {say(3 + i)}, units of noise away {say(7 + i)}" + ("" if i == 0 else f" | over the rule's {np.median(x[:, 3 + i] / x[:, 3]):+.2f}, higher than it in {(x[:, 3 + i] > x[:, 3]).sum()}"))


if __name__ == "__main__":
    main()
