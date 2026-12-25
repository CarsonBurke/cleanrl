"""DIAGNOSTIC, frozen policies. Can a head trained only on what a run had lived up to step t tell which states and which policies break?
Head C(s, a) for the pay self of checkpoint q: discounted chance of a break, targets b + (1 - b) gamma C'(s', pi_q(s') + smoothing), BCE, target
copied every 50 updates, trained on the lives up to t only. Breaks are rare, so each batch is 512 uniform rows plus 64 breaking rows
weighted by their true share (the same expectation as a uniform batch).
The head starts at a constant: one break in the life so far, seen through the discount.
Tests on lives.py's noiseless episodes, never trained on:
  states    AUC of C for "breaks within 100 steps", among steps of one policy
  policies  rank correlation of mean C(s, pi_q(s)) with the true mean discounted chance over q; own = states q visits, lived = states lived up to t
Usage: break_head.py TRAIN_RUN TEST_RUN UPDATES T,T,... Q,Q,... """
import sys, glob, importlib.util, math, numpy as np, torch, torch.nn.functional as F
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, "."); from cleanrl.shared.runtime import configure_runtime
src, tst, U = sys.argv[1], sys.argv[2], int(sys.argv[3]); TS, QS = ([int(x) * 1000 for x in a.split(",")] for a in sys.argv[4:6]); G = 0.99
both = tst == "both"; runs = ["v7", "v8"] if both else [tst]; QS = [(rr, q) for rr in runs for q in QS if glob.glob(f"/var/tmp/practice/lives/{rr}_{q}.npz")]
configure_runtime(); torch.manual_seed(1); dev = "cuda"; L = "/var/tmp/practice/lives"
def mod(r):
    s = importlib.util.spec_from_file_location("t" + r, f"cleanrl/td7/selves/td7_practice_value_{r}.py"); m = importlib.util.module_from_spec(s); sys.modules["t" + r] = m; s.loader.exec_module(m); return m
T = mod("v8"); sense = T.make_sense(list(range(8))); pay = np.eye(18, dtype=np.float32)[0]
def same_time_auc(z, p, when):
    """AUC over pairs of steps at the same time of the episode: being up to speed no longer counts as foresight."""
    tot = w = 0.0
    for c in np.unique(when[p]):
        k = when == c; a, b = z[k & p], z[k & ~p]
        if len(b): tot += auc(a, b) * len(a) * len(b); w += len(a) * len(b)
    return tot / w
def partial(x, y, c):
    """Rank correlation of x and y with the ranks of c taken out of both."""
    x, y, c = (rankdata(v) for v in (x, y, c)); res = lambda v: v - np.polyval(np.polyfit(c, v, 1), c); return np.corrcoef(res(x), res(y))[0, 1]
def policy(run, q):
    sv = torch.load(f"{glob.glob(f'runs/*practice_value_{run}__1__*')[0]}/pay_{q}.cleanrl_model", map_location=dev, weights_only=False)
    E, A = T.Encoder(25, 6).to(dev), T.Actor(25, 6, 18, state_dependent=True).to(dev); E.load_state_dict(sv["fixed_encoder"]); A.load_state_dict(sv["actor"])
    w = torch.tensor(pay, device=dev)
    @torch.no_grad()
    def f(x): return torch.cat([A(c, E.zs(c), w.expand(len(c), -1))[0] for c in x.split(65536)])
    return f
def auc(p, n): r = rankdata(np.concatenate([p, n])); return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
import re
have = sorted(int(re.search(r"_(\d+)\.", f).group(1)) for f in glob.glob(f"{L}/{src}_*.npz"))
S, A_, N_, B, W = [], [], [], [], []
for c in have:
    if c > max(TS): continue
    d = np.load(f"{L}/{src}_{c}.npz"); f = lambda k: d["life_" + k].reshape((-1,) + d["life_" + k].shape[2:])
    S.append(sense(f("obs"))); A_.append(f("act")); N_.append(np.nan_to_num(sense(np.clip(f("nxt"), -1e4, 1e4)))); B.append(f("broke")); W.append(np.full(len(f("broke")), c))
S, A_, N_, B = (torch.tensor(np.concatenate(x), device=dev, dtype=torch.float32) for x in (S, A_, N_, B)); W = np.concatenate(W)
N_ = torch.where(B[:, None] > 0, S, N_)
upto = [int((W <= t).sum()) for t in TS]; nb = [int(B[:n].sum()) for n in upto]
truth = {}
for q in QS:
    d = np.load(f"{L}/{q[0]}_{q[1]}.npz"); br = d["truth_broke"]; H, n = br.shape; hit = br.any(0); at = np.where(hit, br.argmax(0), H); t = np.arange(H)[:, None]
    m = (t <= at) & (t % 5 == 0) & (t < H); ahead = np.where(hit, at - t, 10**6); x = torch.tensor(sense(d["truth_obs"][m]), device=dev)
    full = m & (t < H - 200)
    truth[q] = (x, torch.tensor(d["truth_act"][m], device=dev), ahead[m], (t < H - 200).repeat(n, 1)[m], hit.mean(), float((G ** ahead[full].astype(float)).mean()), np.repeat(t, n, 1)[m], float((d["truth_rew"] * (t < at)).sum() / (t < at).sum()))
pis = {q: policy(*q) for q in QS}; NEXT = torch.stack([pis[q](N_) for q in QS]); 
members = [(i, j) for i in range(len(TS)) for j in range(len(QS))]; M = len(members); mt = torch.tensor([m[0] for m in members], device=dev); mq = torch.tensor([m[1] for m in members], device=dev)
Nt, Nb = torch.tensor(upto, device=dev)[mt], torch.tensor(nb, device=dev)[mt]
bidx = torch.nonzero(B)[:, 0]; mean, std = S.mean(0), S.std(0).clamp(min=1e-3)
prior = torch.logit((1 / (Nt.float() * (1 - G))).clamp(max=0.5))[:, None, None]  # one break per life so far, seen through the discount
def net():
    P = []
    for i, o in ((31, 256), (256, 256), (256, 1)):
        b = i ** -0.5; P += [(torch.rand(M, i, o, device=dev) * 2 - 1) * b * (o > 1), torch.zeros(M, 1, o, device=dev)]
    return P
def C(P, s, a):
    h = torch.cat([(s - mean) / std, a], -1)
    h = F.elu(F.layer_norm(torch.baddbmm(P[1], h, P[0]), (256,))); h = F.elu(torch.baddbmm(P[3], h, P[2])); return torch.baddbmm(P[5], h, P[4]) + prior
P = [p.requires_grad_() for p in net()]; Q = [p.detach().clone() for p in P]; opt = torch.optim.AdamW(P, lr=3e-4, weight_decay=0, fused=True)
def loss_fn(s, a, n2, an, b, wt):
    with torch.no_grad(): y = b + (1 - b) * G * torch.sigmoid(C(Q, n2, an))
    return (F.binary_cross_entropy_with_logits(C(P, s, a), y, reduction="none") * wt).sum()
loss_c = torch.compile(loss_fn); arange = torch.arange(M, device=dev)[:, None]
def report(u):
    print(f"\n--- {src} lived up to t -> {tst} policies, after {u} updates"); own, lived = np.zeros((2, len(TS), len(QS))); au = np.full((len(TS), len(QS)), np.nan); same = au.copy()
    with torch.no_grad():
        for j, q in enumerate(QS):
            x, a, ahead, use, _, _, when, _ = truth[q]; v = torch.sigmoid(torch.cat([C(P, x[k:k+20000].expand(M, -1, -1), a[k:k+20000].expand(M, -1, -1)) for k in range(0, len(x), 20000)], 1))[:, :, 0].cpu().numpy()
            for i in range(len(TS)):
                z = v[members.index((i, j))]; own[i, j] = z[use].mean(); p = ahead < 100
                if p.sum() > 100: au[i, j] = auc(z[p], z[~p]); same[i, j] = same_time_auc(z, p, when)
        r = torch.randint(0, 2**40, (4096,), device=dev)
        idx = torch.stack([(r % n) for n in Nt]); a = torch.stack([pis[QS[j]](S[idx[m]]) for m, (i, j) in enumerate(members)])
        v = torch.sigmoid(C(P, S[idx], a))[:, :, 0].mean(1).cpu().numpy()
        for m, (i, j) in enumerate(members): lived[i, j] = v[m]
    true = np.array([truth[q][5] for q in QS]); print("policy q         " + "".join(f"{q[0] + chr(58) + str(q[1]//1000):>8s}" for q in QS) + "   rank corr"); print("broken fraction  " + "".join(f"{truth[q][4]:8.2f}" for q in QS)); print("true mean chance " + "".join(f"{x:8.4f}" for x in true))
    pays = np.array([truth[q][7] for q in QS]); print("pay per step     " + "".join(f"{x:8.1f}" for x in pays) + f"   {spearmanr(pays, true)[0]:.2f} with the true chance")
    print("pitch rate, same-time AUC " + " ".join(f"{same_time_auc(truth[q][0][:, 8 + 8 + 2].abs().cpu().numpy(), truth[q][2] < 100, truth[q][6]):.2f}" if (truth[q][2] < 100).sum() > 100 else "nan" for q in QS))
    for i, t in enumerate(TS):
        print(f"t={t//1000:4d} breaks {nb[i]:3d} own  " + "".join(f"{x:8.4f}" for x in own[i]) + f"   {spearmanr(own[i], true)[0]:.2f}"); print("               lived  " + "".join(f"{x:8.4f}" for x in lived[i]) + f"   {spearmanr(lived[i], true)[0]:.2f}"); print("               AUC    " + "".join(f"{x:8.2f}" for x in au[i])); print("               same t " + "".join(f"{x:8.2f}" for x in same[i]) + f"   chance at equal pay: rank corr own {partial(own[i], true, pays):.2f} lived {partial(lived[i], true, pays):.2f}")
    sys.stdout.flush()
for u in range(1, U + 1):
    r = torch.randint(0, 2**40, (M, 512), device=dev) % Nt[:, None]; k = torch.randint(0, 2**40, (M, 64), device=dev) % Nb.clamp(min=1)[:, None]
    i = torch.cat([r, bidx[k]], 1); b = B[i]; wt = torch.cat([(1 - b[:, :512]) / 512, (Nb / Nt)[:, None].expand(M, 64) / 64], 1)[:, :, None]
    an = (NEXT[mq[:, None], i] + (torch.randn(M, 576, 6, device=dev) * 0.2).clamp(-.5, .5)).clamp(-1, 1)
    opt.zero_grad(set_to_none=False); loss_c(S[i], A_[i], N_[i], an, b[:, :, None], wt).backward(); opt.step()
    if u % 50 == 0: torch._foreach_copy_(Q, [p.detach() for p in P])
    if u in (U // 4, U): report(u)
