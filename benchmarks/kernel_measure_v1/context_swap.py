"""Does KDA context shape the kernel? Policy-consistent version of the context swap in measure.py.
Re-scoring one context's actions under another leaves a nonzero mean score, which alone makes every K entry look alike. Here
each context gets actions drawn from its OWN policy at the recorded inputs, coupled by quantile: u = F_own(a), a' = F_swap^-1(u).
"Context" is the recurrent state handed in every 200 steps; it rebuilds from the recorded inputs inside each window."""
import pathlib
from scipy.special import betainc, betaincinv
src = pathlib.Path(__file__).with_name("measure.py").read_text(); exec(compile(src[:src.index("G = table(); U =")], "measure.py", "exec"))
off = ~torch.eye(M, dtype=torch.bool, device=dev); cos = lambda G: (lambda Q: (Q @ Q.T)[off])(G / G.norm(dim=1, keepdim=True))
ab = lambda lo: (1 + F.softplus(lo.double())).chunk(2, -1)
@torch.no_grad()
def logits(s): return torch.cat([out(params, i, st=s)[0] for i in torch.arange(M, device=dev).split(64)])
own_act = act; u = betainc(*(x.cpu().numpy() for x in ab(lo0)), own_act.double().cpu().numpy()).clip(1e-9, 1 - 1e-9); fresh = np.random.default_rng(5).uniform(1e-9, 1 - 1e-9, u.shape)
def at(s, q): lo = logits(s); return lo, torch.as_tensor(betaincinv(*(x.cpu().numpy() for x in ab(lo)), q), device=dev).float().clamp(1e-6, 1 - 1e-6)
roll = lambda s, e, n: s.view(E, N, *s.shape[1:]).roll((e, n), (0, 1)).flatten(0, 1)
base = cos(table()); say(f"own context: rms cosine {base.square().mean().sqrt():.4f} mean {base.mean():.4f}")
arms = {"own context, independent noise (floor)": (st, fresh), "same stream, other episode": ([roll(s, 1, 0) for s in st], u), "other stream": ([roll(s, 0, 17) for s in st], u), "blank context": ([torch.zeros_like(s) for s in st], u)}
res = {}; g = torch.Generator(device=dev).manual_seed(0); I = torch.arange(M, device=dev); full = torch.zeros(M, M, device=dev)
for k, (s, q) in arms.items():
    lo, act = at(s, q); kl = torch.distributions.kl_divergence(Beta(*ab(lo0), validate_args=False), Beta(*ab(lo), validate_args=False)).sum(-1).mean().item()
    c = cos(table(st=s)); r = torch.corrcoef(torch.stack((base, c)))[0, 1].item(); A, Bm = full.clone(), full.clone(); A[off], Bm[off] = base, c; bs = []
    for _ in range(500):
        i = torch.randint(M, (M,), device=dev, generator=g); ne = i[:, None] != i[None]; bs.append(torch.corrcoef(torch.stack((A[i][:, i][ne], Bm[i][:, i][ne])))[0, 1])
    lohi = torch.stack(bs).quantile(torch.tensor([.025, .975], device=dev)).tolist(); res[k] = dict(kl=kl, corr=r, ci=lohi, rms=c.square().mean().sqrt().item(), mean=c.mean().item())
    say(f"{k:40s} KL from own {kl:.4f}  corr of K entries {r:+.3f} [{lohi[0]:+.3f},{lohi[1]:+.3f}]  rms {res[k]['rms']:.4f} mean {res[k]['mean']:+.4f}")
pathlib.Path(__file__).with_name(f"context_{o.policy.replace(':','_')}.json").write_text(json.dumps(res)); say("done", f"peak {torch.cuda.max_memory_reserved()/2**30:.1f} GiB")
