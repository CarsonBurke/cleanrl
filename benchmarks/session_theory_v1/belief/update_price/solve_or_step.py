# Like for like: is a Gaussian solve better than gradient steps on episodes to come? One twin, encoder and actor held, one set of 12,000 rows (24 past episodes, every second turn; the last 6 left out).
# Test: "next", 6 episodes lived after the life was kept, unseen by all; "latest", the last 6 lived, unseen by the fits here but not by the kept critic and hence not by its features.
# held: miss against y = r + g Q_kept(s', mu); own: r + g Q(s', mu) - Q(s, a) of the critic itself. The solve that scored 8 was judged by its own miss, the refits by the held one.
# Solves are linear in the kept critic's gradients: "line" reads them so, "net" puts the solved weights into the network. Prior spread = size of each block's weights, about nought (birth) or about the kept weights.
# solve held fits y with phi; solve own fits r with psi = phi - g phi'. steps held / own: Adam 3e-4, batches of 256, squared miss, target held / of the critic as it then stands (no slope through it).
import sys, numpy as np, torch
argv, sys.argv = sys.argv, sys.argv[:1]
sys.path[:0] = [".", "benchmarks/session_theory_v1/belief/update_price"]
import exact_doubt as X
from cleanrl.shared.td7_stack import critic_net, zs_net, zsa_net
dev, G, dd = "cuda", .99, torch.double
n = int(argv[1]); shares = [float(x) for x in argv[2].split(",")]; later = {30000: 100000, 100000: 300000}.get(n)
following = torch.load(f"/var/tmp/oab/leak/kept_{later}.pt", weights_only=False)["rows"] if later else None
for life in range(2):
    kept, net, _ = X.load(n, life); rows = kept["rows"][life].to(dev).double(); critic, enc = net["critic"], net["fixed_encoder"]; dice = np.random.default_rng(7); H = critic[1].shape[-1]
    sizes = [x.square().mean().sqrt().item() for x in critic]; sizes[7] = critic[7][..., :1].square().mean().sqrt().item()
    turns = lambda e, k: torch.tensor((np.asarray(e)[:, None] * 1000 + np.arange(0, 1000, k)).ravel(), device=dev)
    def prepare(r):
        s, a, s2 = r[:, :17], r[:, 17:23], r[:, 23:40]
        with torch.no_grad(): a2 = X.acting(net, s2); one = lambda s, a: (s, a, zsa_net(enc, zs_net(enc, s[None]), a[None])[0], zs_net(enc, s[None])[0]); return one(s, a), one(s2, a2), r[:, -2]
    def q(p, x):
        with torch.no_grad(): return torch.cat([critic_net(p, *(y[i][None] for y in x), X.want.to(p[0].dtype).expand(1, len(i), -1))[0, 0, :, 0] for i in torch.arange(len(x[0]), device=dev).split(20000)])
    fit = rows[turns(dice.permutation(n // 1000 - 6)[:24], 2)]; tests = dict(latest=rows[n - 6000 : n : 2]) | (dict(next=following[life][n : n + 6000 : 2].to(dev).double()) if later else {})
    data = {k: prepare(r) for k, r in dict(fit=fit, **tests).items()}; held = {k: x[2] + G * q(critic, x[1]) for k, x in data.items()}
    def tell(name, values):
        print(f"   {name}: " + " | ".join(f"{k} held {(held[k] - a).square().mean():.3g} own {(data[k][2] + G * b - a).square().mean():.3g}" for k, (a, b) in values.items()), flush=True)
    of = lambda p: {k: (q(p, x[0]), q(p, x[1])) for k, x in data.items()}
    print(f"{n} life {life}", flush=True); tell("kept critic", of(critic))
    single = lambda x: [y.float() for y in x]
    full = prepare(rows[: n - 6000]); full_held = full[2] + G * q(critic, full[1])
    for name, own, all_rows in (("steps held", 0, 0), ("steps held, all past rows", 0, 1), ("steps own", 1, 0), ("steps own, all past rows", 1, 1)):
        x, y = (full, full_held) if all_rows else (data["fit"], held["fit"]); here, there, pay, y = single(x[0]), single(x[1]), x[2].float(), y.float()
        p = [z.float().clone().requires_grad_() for z in critic]; opt = torch.optim.Adam(p, lr=3e-4, fused=True); g = torch.Generator(dev).manual_seed(1); W = X.want.float().expand(1, 256, -1)
        read = lambda x, i: critic_net(p, *(z[i][None] for z in x), W)[0, 0, :, 0]
        for t in range(1, 10001):
            i = torch.randint(0, len(pay), (256,), device=dev, generator=g)
            if own:
                with torch.no_grad(): goal = pay[i] + G * read(there, i)
            else: goal = y[i]
            loss = (read(here, i) - goal).square().mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if t in (1000, 10000): tell(f"{name} {t}", of([z.detach().double() for z in p]))
    # the solves
    T = {k: [[(1., X.table(net, x[i][0], x[i][1]))] for i in (0, 1)] for k, x in data.items()}
    def flat(T):
        out = 0
        for (xs, d), at in zip(T, X.PLACE):
            for x, k in zip(xs, at): W = critic[k][0]; out = out + ((x @ (W[:, :H] if k in (0, 4) else W[:, :1] if k >= 7 else W)) * d).sum(1)
        return out
    kern = lambda A, B: torch.cat([X.pairs([(s, X.cut(t, i)) for s, t in A], B, sizes) for i in torch.arange(len(A[0][1][0][1]), device=dev).split(1500)])
    phi, phi2 = T["fit"]; psi = [phi[0], (-G, phi2[0][1])]; now = {k: (q(critic, x[0]), q(critic, x[1])) for k, x in data.items()}; line = {k: (flat(t[0][0][1]), flat(t[1][0][1])) for k, t in T.items()}
    noise = (held["fit"] - now["fit"][0]).square().mean().item() * shares[life]; eye = torch.eye(len(fit), device=dev, dtype=dd)
    for name, basis, miss in (("solve held", phi, held["fit"] - now["fit"][0]), ("solve own", psi, held["fit"] - now["fit"][0])):
        L = torch.linalg.cholesky(kern(basis, basis) + noise * eye); cross = {k: [kern(t[i], basis) for i in (0, 1)] for k, t in T.items()}
        for prior in ("birth", "kept"):
            back = 0. if prior == "kept" else line["fit"][0] - (G * line["fit"][1] if basis is psi else 0.)
            alpha = torch.cholesky_solve((miss + back)[:, None], L)[:, 0]
            tell(f"{name}, prior about {prior}, v {noise:.3g}, line", {k: tuple(now[k][i] - (line[k][i] if prior == "birth" else 0.) + cross[k][i] @ alpha for i in (0, 1)) for k in data})
            p = [z.clone().requires_grad_() for z in critic]; total = 0.
            for sign, part in ((1., 0),) + (((-G, 1),) if basis is psi else ()):
                x = data["fit"][part]; total = total + sign * (critic_net(p, *(z[None] for z in x), X.want.expand(1, len(fit), -1))[0, 0, :, 0] * alpha).sum()
            slopes = torch.autograd.grad(total, p)
            new = [(0. if prior == "birth" else z) + g * size ** 2 for z, g, size in zip(critic, slopes, sizes)]
            for k, z in enumerate(new):  # what this value doesn't read stays as it was: other wants' columns
                if k >= 7: z[..., 1:] = critic[k][..., 1:]
            tell("      in the net", of([z.detach() for z in new]))
        del L, cross
    del T, eye, full; torch.cuda.empty_cache()
