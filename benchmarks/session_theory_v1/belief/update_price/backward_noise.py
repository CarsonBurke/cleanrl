"""Is the backward pass too noisy to use within one life?  Saved rows only, no simulator (Astra's AstraHeldSlopeTest.md, first check).

20 held episodes under the frozen v5 rule at 50k turns. d = the v5 critic's act slope at the mean act, .02 rms a joint.
A   : backward pass on each episode, critic weights, doubt P and miss variance fitted on the other 19, all cross-fitted
P=0 : same fitted critic with no doubt, so only the next turn is read;  plain: score times the rest of the pay
Spread: delete one whole episode and redo everything. Passes needed to tell .02 a turn from nothing at 80% power.
"""
import sys, math, time, torch
sys.path.insert(0, ".")
from cleanrl.one_life_neural_v5 import ActorNet, WorthNet
torch.set_default_dtype(torch.float64); dev = torch.device("cuda"); H, E, SD = 1000, 20, .1
N01 = torch.distributions.Normal(torch.zeros((), device=dev), torch.ones((), device=dev))
from torch.utils.tensorboard import SummaryWriter

for life in range(4):
    root = f"/var/tmp/oab/lead/one_life_neural_v5_lives_v5_g99_nudge{life}_s1_std0.1"
    C = torch.load(f"{root}/ckpt_ep49.pt", map_location=dev, weights_only=False)
    S = torch.load(f"{root}/life_rows.pt", map_location="cpu", weights_only=False)["S"][:50_000].to(dev).double()
    Q = torch.load(f"/var/tmp/oab/lead/held_gap/rows_{life}.pt", map_location=dev); X, U, R = Q["X"].double(), Q["U"].double(), Q["P"].double()
    om, os_ = C["obs_mean"].double(), C["obs_std"].double()
    act = ActorNet(17, 6, C["args"]["act_width"]).to(dev).double(); act.load_state_dict(C["actor"]); act.requires_grad_(False)
    q = WorthNet(17, 6, C["args"]["q_width"]).to(dev).double(); q.load_state_dict(C["worth"]); q.requires_grad_(False)
    nz = lambda s: ((s-om)/os_).clamp(-10, 10)
    def slope(s, a):
        a = a.clone().requires_grad_(True); return torch.autograd.grad(q.net(torch.cat([nz(s), a], 1)).sum(), a)[0]
    M = act(X, om, os_); eta = .02/slope(S, act(S, om, os_)).square().mean().sqrt(); d = eta*slope(X, M)
    assert (M-Q["M"]).abs().max() < .02; M = Q["M"].double()                          # as issued then, in the fast engine's lower precision
    lo, hi, z = (-1-M)/SD, (1-M)/SD, (U-M)/SD
    ratio = lambda t: torch.exp(N01.log_prob(t)-torch.special.log_ndtr(-t))          # density over upper tail
    sc = torch.where(U >= 1, ratio(hi), torch.where(U <= -1, -ratio(-lo), z))/SD
    s = (sc*d).sum(1).reshape(E, H)
    v5 = ((U.abs() < 1)*slope(X, U)*d).sum(1).reshape(E, H).mean(1)
    F = q.net[:-1](torch.cat([nz(X), M], 1)).reshape(E, H, -1); R = R.reshape(E, H); G = R.flip(1).cumsum(1).flip(1)
    w, V = torch.linalg.eigh(torch.einsum("eip,eiq->pq", F-F.mean(0), F-F.mean(0)))   # well-scaled coordinates; the fit does not depend on them
    keep = w > w.max()*1e-13; F = F@(V[:, keep]/w[keep].sqrt()); n = F.shape[2]
    GG = torch.einsum("eip,fiq->efpq", F, F); FG = torch.einsum("eip,fi->efp", F, G)
    def fit(sets):                                                                    # sets: (b, E) 0/1, least squares after centring by age
        k = sets.sum(1); pair = sets[:, :, None]*sets[:, None]; wt = torch.diag_embed(sets)-pair/k[:, None, None]
        return torch.cat([torch.linalg.lstsq(torch.einsum("bef,efpq->bpq", a, GG), torch.einsum("bef,efp->bp", a, FG)[..., None]).solution[..., 0] for a in wt.split(128)])
    I = torch.eye(E, device=dev)
    jobs = [(o, e) for o in [None, *range(E)] for e in range(E) if e != o]            # o left out of everything, e graded
    cal = torch.stack([1-I[e]-(I[o] if o is not None else 0) for o, e in jobs]); th = fit(cal)
    rows, cols = cal.nonzero(as_tuple=True); sub = fit(cal[rows]-I[cols]); K = torch.zeros(len(jobs), E, n, device=dev); K[rows, cols] = sub
    k = cal.sum(1)[:, None]; mean = K.sum(1)/k; L = (K-mean[:, None])*cal[..., None]*((k-1)/k).sqrt()[..., None]   # P = L'L
    tot = R.sum(1); tm = cal@tot/k[:, 0]; S2 = ((tot[None]-tm[:, None]).square()*cal).sum(1)/(k[:, 0]-1)/H
    e = torch.tensor([j[1] for j in jobs], device=dev)
    cf = F[e]-torch.einsum("be,eip->bip", cal, F)/k[..., None]; cr = R[e]-cal@R/k; cg = G[e]-cal@G/k; sb = s[e]; base = torch.einsum("bip,bp->bi", cf, th)
    b, A, y0 = th.clone(), 0, 0; zero = torch.zeros(len(jobs), n, device=dev)
    for i in range(H-1, -1, -1):
        nx = cf[:, i+1] if i < H-1 else zero; x = cf[:, i]
        y = cr[:, i]+(nx*b).sum(1); A = A+sb[:, i]*(y-base[:, i]); y0 = y0+sb[:, i]*(cr[:, i]+(nx*th).sum(1)-base[:, i])
        Px = torch.einsum("bep,be->bp", L, torch.einsum("bep,bp->be", L, x)); b = b+Px*((y-(x*b).sum(1))/(S2+(x*Px).sum(1)))[:, None]
    l, ZZ, T2 = zero, 0, 0                                                            # forward form: energy, and a check on the pass
    for i in range(H):
        nx = cf[:, i+1] if i < H-1 else zero; Pl = torch.einsum("bep,be->bp", L, torch.einsum("bep,bp->be", L, l))
        Z = sb[:, i]+(cf[:, i]*Pl).sum(1)/S2; ZZ = ZZ+Z*Z; T2 = T2+Z*(cr[:, i]+(nx*th).sum(1)-base[:, i])
        Pn = torch.einsum("bep,be->bp", L, torch.einsum("bep,bp->be", L, nx)); l = l+nx*((S2*Z-(nx*Pl).sum(1))/(S2+(nx*Pn).sum(1)))[:, None]
    err = float(((A-T2).abs()/(1+A.abs())).max()); assert err < 1e-6, err
    plain = (sb*(cg-base)).sum(1)
    def report(name, t):                                                              # t: per job; first E jobs keep all episodes
        full = t[:E].mean()/H; out = t[E:].reshape(E, E-1).mean(1)/H; v = (E-1)/E*(out-out.mean()).square().sum()
        need = E*v*(2.80/.02)**2; w_.add_scalar(f"noise/{name}_need", float(need), 0); w_.add_scalar(f"noise/{name}_se", float(v.sqrt()), 0)
        return f"{name} {float(full):+.4f} (se {float(v.sqrt()):.4f}, one episode {float(t[:E].std()/H):.3f}, needs {float(need):6.1f})"
    w_ = SummaryWriter(f"runs/HalfCheetah-v4__backward_noise_v1_nudge{life}__1__{int(time.time())}")
    I0 = float((s*s).sum(1).mean()); Fr = float(ZZ[:E].mean())/I0
    print(f"life {life}: rank {n}/256, step on held places {float(d.square().mean().sqrt()):.4f}, I {I0:.0f}, F {Fr:.2f}, S {float(S2[:E].mean().sqrt()):.2f}, planned one-pass spread {float(S2[:E].mean().sqrt())*math.sqrt(I0*Fr)/H:.4f}, pass check {err:.1e}, share of doubt used {float((torch.einsum('bep,bip->bei', L[:E], cf[:E]).square().sum(1)/S2[:E, None]).mean()):.3f}")
    print("   ", report("A", A), "|", report("P=0", y0), "|", report("plain", plain), f"| v5 {float(v5.mean()):+.4f} (se {float(v5.std()/E**.5):.4f})", flush=True)
