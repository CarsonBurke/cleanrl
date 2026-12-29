"""Is the cost of a fall lost in misses of the lived rows, or in what the fit claims for acts not lived there?

where_the_leak_is.py, old lives (49804): along the longest spells the all-ages fit claims a median of +2,032 to the end where -179 followed,
though its pay equation misses by only -.06 a turn on down rows.  Row by row that can be split with nothing over.  With
  gap_i  = (mean over today's rule's acts of Q at s_(i+1)) - Q(s_(i+1), a_(i+1)),   miss_i = pay_i + mean Q at s_(i+1) - Q(s_i, a_i),
  Q(first) - Q(last) - pay between = sum gap - sum miss.
A gap is a claim that today's rule's acts would do better there than the act lived; it is read off the features at an act not lived.
It may be true: whether it is, for today's rule, the marked real episodes have said (down costs 600 to 3,400).
Same for the count of turns down.  Also how far the lived act was from today's rule, in units of the act noise.
Ridge by held-out episodes over all ages, as solved_at_all_ages.py; at 1e-7 for all, some natural lives had blown up.
Guesses fixed before running (lead, 28 Dec): old, longest spells, medians: the pay's gap over 3 a turn (75%) and over ten times
the miss (70%); natural the same sign, gap over 2 a turn (60%).  Argument: natural or old.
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
    F0 = torch.cat([feats(S[:, i : i + 5000], A[:, i : i + 5000]) for i in range(0, ROWS, 5000)], 1)
    assert (S[:, 1000] - N[:, 999]).abs().max() > 1e-3  # the last landing of an episode is its own, not the next start
    F1 = torch.cat([home(N[:, i : i + 2500], 16) for i in range(0, ROWS, 2500)], 1)
    width = F0.shape[2] // 2
    lying = S[..., 1].abs() > 1.5
    fold, sizes = (torch.arange(ROWS, device=dev) // 1000) % 4, torch.tensor(RIDGE, device=dev, dtype=torch.double)
    far = torch.cat([(A[:, i : i + 5000] - rule(norm(S[:, i : i + 5000]))).norm(dim=2) / SIG for i in range(0, ROWS, 5000)], 1)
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
        claim = (X[:, :, None] * w[left[j]]).sum(1).cpu().numpy()  # pay and turns down to come, at the age lived
        after = (Y[:, :, None] * w[left[j] - 1]).sum(1).cpu().numpy()
        pay = y.cpu().numpy()
        real = y.view(50, 1000, 2).flip(1).cumsum(1).flip(1).flatten(0, 1).cpu().numpy()
        for ep in range(50):
            edge = np.flatnonzero(np.diff(np.concatenate(([0], lying[j, ep * 1000 : ep * 1000 + 1000].cpu().numpy().astype(int), [0]))))
            for a, b in zip(edge[::2] + ep * 1000, edge[1::2] + ep * 1000):
                if b - a >= 50:
                    gap, miss = after[a : b - 1] - claim[a + 1 : b], pay[a : b - 1] + after[a : b - 1] - claim[a : b - 1]
                    over = claim[a] - claim[b - 1] - pay[a : b - 1].sum(0) - gap.sum(0) + miss.sum(0)
                    assert np.abs(over).max() < 1e-5 * (1 + np.abs(claim[a:b]).max()), over
                    kept.append([j, ep, b - a, *gap.mean(0), *miss.mean(0), claim[a:b, 0].mean(), real[a:b, 0].mean(), claim[a:b, 1].mean(), real[a:b, 1].mean(), far[j, a:b].mean().item(), np.log10(RIDGE[k])])
    print(f"{sys.argv[1]}, {J} lives")
    k = np.array(kept)
    longest = np.array([g[g[:, 2].argmax()] for g in (k[k[:, 0] == j] for j in np.unique(k[:, 0]))])
    for name, x in (("all spells of 50 or more", k), ("the longest of each life", longest), ("of the last ten episodes", k[k[:, 1] >= 40])):
        if len(x):
            say = lambda c: f"{np.median(x[:, c]):+.3f} ({np.quantile(x[:, c], .25):+.3f} to {np.quantile(x[:, c], .75):+.3f})"
            print(f"  {name}: {len(x)} in {len(np.unique(x[:, 0]))} lives; medians (quarters): length {say(2)}\n     a turn, pay: gap {say(3)}, miss {say(5)} | count: gap {say(4)}, miss {say(6)}\n     to the end, pay claimed {say(7)}, lived {say(8)} | turns down claimed {say(9)}, lived {say(10)}\n     lived act from today's rule {say(11)} units of noise (2.4 by the noise alone) | gap over 2 a turn in {(x[:, 3] > 2).sum()} | power of the ridge {say(12)}")


if __name__ == "__main__":
    main()
