# cleanrl/shared/td7_whole_life.py: (1) the bend of the best reply against differences of E max, hills and valleys; (2) the sweep on Astra's one
# revisited place, where the bend left at lambda = turns / noise is sqrt(1 - 2 lambda); (3) with telling kept out of the acts, the smooth price against
# the exact sum over later turns.
import sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "cleanrl")
from cleanrl.shared.td7_whole_life import clock, memories, omega, price, reply_bend
from td7_whole_life_v3 import best_reply
torch.set_default_dtype(torch.double); torch.manual_seed(0)
u = torch.linspace(-9, 9, 20001); pdf = torch.exp(-u * u / 2); pdf /= pdf.sum()
for m, s, a, k in ((.3, .5, .2, 1.), (.1, .4, -.6, .05), (.2, .3, .5, -.7), (-.1, .8, .1, -.01)):
    z = torch.linspace(-1 - a, 1 - a, 4001)
    H = lambda m: (torch.cat([(g[:, None] * z - k * z * z / 2).max(1)[0] for g in (m + s * u).split(1000)]) * pdf).sum()
    h = .02; t = lambda x: torch.tensor(x)
    print("bend %5.2f: closed %.5f, by differences %.5f" % (k, reply_bend(t(m), t(s), t(a), t(k)), (H(m + h) - 2 * H(m) + H(m - h)) / h**2))
one = torch.ones(1, 1, 1)
for lam in (.1, .3, .4, .45):
    n, v = 1000., 1000.; T = lam * v; row = []
    for steps in (4, 8, 32):
        mid, length = clock(n, T, steps)
        O = omega(one, one[None].expand(steps, 1, 1, 1), torch.tensor(length), one * 0, one[..., None], one * 0, one * 0, one * 0, one, torch.tensor([v]))
        row.append((1 - 2 * O / v).item())
    print("lambda %.2f: bend left with 4, 8, 32 steps %s, exact %.4f" % (lam, [round(x, 4) for x in row], (1 - 2 * lam) ** .5))
D, H, A, P = 5, 2, 3, 4
for n, left in ((1000, 9000), (20000, 380000)):
    R = torch.randn(H, 50, D) * torch.tensor([1, 1, .3, .01, 0.]); v, p = torch.tensor([.5, 2.]), torch.tensor([70., 130.])
    info = R.mT @ R / 50 / v[:, None, None]
    J, m = torch.randn(H, P, A, D), torch.randn(H, P, A) * .3; a0 = torch.rand(H, P, A) * 2 - 1; K = torch.tensor([1.5, .4])[:, None, None].expand(H, P, A)
    psi = torch.randn(H, 6, D); now = memories(info, p, n, [0.])[0]; out = torch.zeros(6)
    for part in torch.arange(left).split(5000):
        Cs = memories(info, p, n, part.double()); jc = torch.einsum("hpad,shde->shpae", J, Cs)
        b = (torch.einsum("hpad,hde,hpae->hpa", J, now, J)[None] - (jc * J).sum(-1)).clamp(min=1e-30)[:, :, None]
        t2 = torch.einsum("shpae,hne->shnpa", jc, psi).pow(2) / (v[:, None] + torch.einsum("hnd,shde,hne->shn", psi, Cs, psi))[..., None, None]
        args = m[None, :, None], a0[None, :, None], K[None, :, None]
        out += (best_reply(args[0], (b + t2).sqrt(), args[1], args[2]) - best_reply(args[0], b.sqrt(), args[1], args[2])).sum((0, 1, 3, 4)) / H / P
    for steps in (6, 8, 32):
        mid, length = clock(n, left, steps)
        # noise in the sweep set huge: the acts climb pay alone, as in the exact sum
        O = omega(now, memories(info, p, n, mid), torch.tensor(length), info, J, torch.zeros(H, P, D), m, a0, K, v * 1e12)
        print("n %d, %d steps: smooth over exact" % (n, steps), (price(psi, dict(omega=O, miss=v, doubt=now))[0] / out).numpy().round(3))
# Astra's tie: valley, act and slope at nought, a row that moves the slope by .01, met once: exact .01 sqrt(2 / pi)
v = 1e-4 / .01**2; tie = omega(one, one[None], torch.tensor([1.]), one / v, one[..., None], one * 0, one * 0, one * 0, -one, torch.tensor([v]))
print("a tie: price %.5f, exact %.5f" % (tie.item() / v, (1 / v) ** .5 * (2 / torch.pi) ** .5 ))
