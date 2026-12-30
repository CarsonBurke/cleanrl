"""Causal split-half ceiling check for belief_points_v9's exact D=4 body on ONE life.
Fits on rows 0..n of life l (seed 4, lives 0..3) and scores ONLY on rows n..2n of that SAME life l
(carrying m causally from row 0 through 2n), for n in {300, 1000, 3000, 10000}.
Runs BOTH (1) raw MLE (exact class_ceiling_v1.py objective) and (2) prior-MAP using v9's own Gaussian
birth prior (A_o ~ N(I, 0.3^2), c_o, R, b ~ N(0, 1.0^2), log B ~ N(log 2, 1.0^2)), paired on identical starts.
Usage: causal_ceiling_v1.py BODY D N_ROWS [ITERS]"""
import sys, math, time
import numpy as np, torch

body = sys.argv[1]
D = int(sys.argv[2])
n_rows = int(sys.argv[3])
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
mode_arg = sys.argv[5] if len(sys.argv) > 5 else 'both'
W, dev, K, L_eval = 9, 'cuda', 16, 4
H = min(64, n_rows)
P = int(sys.argv[6]) if len(sys.argv) > 6 else (8 if n_rows <= 300 else 16)

torch.manual_seed(1)
torch.backends.cuda.matmul.allow_tf32 = True

def load(s):
    with open(f'/var/tmp/oab/neon/stream_{body}_s{s}.bin', 'rb') as f:
        L, T = np.fromfile(f, 'i4', 2)
        n = L * T
        a = np.fromfile(f, 'u1', n).reshape(L, T).astype('i8')
        w = np.fromfile(f, 'u1', n).reshape(L, T).astype('i8')
        r = np.fromfile(f, 'u1', n).reshape(L, T).astype('i8')
        tl = np.fromfile(f, 'f8', n).reshape(L, T)
    return a, w, r, tl

a_np, w_np, r_np, tl_np = load(4)
a_all = torch.tensor(a_np[:L_eval, :2 * n_rows], device=dev)
w_all = torch.tensor(w_np[:L_eval, :2 * n_rows], device=dev)
r_all = torch.tensor(r_np[:L_eval, :2 * n_rows], device=dev)
tl_all = torch.tensor(tl_np[:L_eval, :2 * n_rows], device=dev)

# Modes: 'both' (MLE+MAP), 'mle', or 'map'
modes = ['RAW_MLE', 'PRIOR_MAP'] if mode_arg == 'both' else (['RAW_MLE'] if mode_arg == 'mle' else ['PRIOR_MAP'])
M_modes = len(modes)
G = M_modes * L_eval * K
eyeD = torch.eye(D, device=dev)
base_A = eyeD.repeat(L_eval * K, W + 4, 1, 1) * 0.8 + 0.3 * torch.randn(L_eval * K, W + 4, D, D, device=dev)
base_c = 0.5 * torch.randn(L_eval * K, W + 4, D, device=dev)
base_R = 0.5 * torch.randn(L_eval * K, W + 4, D, device=dev)
base_b = torch.zeros(L_eval * K, W + 4, device=dev)
base_lB = torch.linspace(0.0, math.log(8.0), K, device=dev).repeat(L_eval)

A = torch.nn.Parameter(torch.cat([base_A] * M_modes, dim=0).clone())
c = torch.nn.Parameter(torch.cat([base_c] * M_modes, dim=0).clone())
R = torch.nn.Parameter(torch.cat([base_R] * M_modes, dim=0).clone())
b = torch.nn.Parameter(torch.cat([base_b] * M_modes, dim=0).clone())
lB = torch.nn.Parameter(torch.cat([base_lB] * M_modes, dim=0).clone())
with torch.no_grad():
    A[:, W + 3] = 0.0
    c[:, W + 3] = 0.0

ps = [A, c, R, b, lB]
hs = math.sqrt(math.pi) / 2.0

is_map = torch.zeros(G, device=dev)
for mi, mname in enumerate(modes):
    if mname == 'PRIOR_MAP':
        is_map[mi * L_eval * K:(mi + 1) * L_eval * K] = 1.0
A_prior_mean = eyeD.view(1, 1, D, D).expand(1, W + 3, D, D)
SA, S1 = 0.3, 1.0

def prior_nll_nats():
    # Sum of 0.5 * ((theta - mu)/sigma)^2 over active weights (symbols 0..W+2, readout 0..W+3)
    pA = 0.5 * ((A[:, :W + 3] - A_prior_mean) / SA).pow(2).sum((1, 2, 3))
    pc = 0.5 * (c[:, :W + 3] / S1).pow(2).sum((1, 2))
    pR = 0.5 * (R / S1).pow(2).sum((1, 2))
    pb = 0.5 * (b / S1).pow(2).sum(1)
    plB = 0.5 * ((lB - math.log(2.0)) / 1.0).pow(2)
    return pA + pc + pR + pb + plB

def move(m, o, B):
    # m: (G, P, D), o: (G, P)
    g_idx = torch.arange(G, device=dev)[:, None]
    Ao = A[g_idx, o]  # (G, P, D, D)
    co = c[g_idx, o]  # (G, P, D)
    u = torch.einsum('gpij,gpj->gpi', Ao, m) + co
    return B * torch.erf((hs / B) * u)

def run_batch(m, a_b, w_b, r_b, last):
    # a_b, w_b, r_b: (G, P, H_cur), last: (G, P)
    B = lB.exp()[:, None, None]
    H_cur = a_b.shape[2]
    sy = torch.where(a_b == 1, w_b, torch.full_like(w_b, W))
    ms, mr = [], []
    for t in range(H_cur):
        m = move(m, last, B)
        ms.append(m)
        m = move(m, sy[:, :, t], B)
        mr.append(m)
        last = W + 1 + r_b[:, :, t]
    M = torch.stack(ms, 2)  # (G, P, H_cur, D)
    U = torch.stack(mr, 2)
    # word log-prob
    lw_all = (torch.einsum('gjd,gphd->gphj', R[:, :W], M) + b[:, None, None, :W]).log_softmax(-1)
    lw = lw_all.gather(-1, w_b[..., None])[..., 0]
    # reply log-prob
    z = torch.einsum('gjd,gphd->gphj', R[:, W:], U) + b[:, None, None, W:]
    z = torch.where(a_b[..., None] == 1, z[..., 2:], z[..., :2])
    lr = z.log_softmax(-1).gather(-1, r_b[..., None])[..., 0]
    return m, last, a_b * lw + lr

# Map each model g in 0..G-1 to its life l in 0..L_eval-1
life_of_g = torch.arange(L_eval, device=dev).repeat_interleave(K).repeat(M_modes)  # (G,)

opt = torch.optim.Adam(ps, lr=1e-2, betas=(0.9, 0.99))
m = torch.zeros(G, P, D, device=dev)
last = torch.full((G, P), W + 3, dtype=torch.long, device=dev)
max_start = max(1, n_rows - H + 1)
pos = torch.randint(0, max_start, (G, P), device=dev)
if n_rows == H:
    pos.zero_()
t0 = time.time()
keep_obj = []
h_ar = torch.arange(H, device=dev)[None, None, :]

for it in range(iters):
    lr_cur = 1e-2 * (1.0 - it / iters) + 1e-5
    for pg in opt.param_groups:
        pg['lr'] = lr_cur
    ix = pos[:, :, None] + h_ar  # (G, P, H)
    li = life_of_g[:, None, None].expand(G, P, H)
    a_b = a_all[li, ix]
    w_b = w_all[li, ix]
    r_b = r_all[li, ix]
    tl_b = tl_all[li, ix]

    m, last, lp = run_batch(m.detach(), a_b, w_b, r_b, last)
    # Per-row negative log-likelihood over truth in bits (mean over P, H)
    data_nll_bits = (tl_b - lp).mean((1, 2)) / math.log(2.0)
    # Exact per-row MAP penalty: (prior_nll_nats / n_rows) / ln(2)
    pen_bits = is_map * (prior_nll_nats() / n_rows) / math.log(2.0)
    obj = data_nll_bits + pen_bits

    opt.zero_grad()
    obj.sum().backward()
    A.grad[:, W + 3] = 0.0
    c.grad[:, W + 3] = 0.0
    for p in ps:
        q = p.grad.reshape(G, -1)
        q *= (1.0 / q.norm(dim=1, keepdim=True).clamp(min=1.0))
    opt.step()

    pos = pos + H
    over = pos > (n_rows - H)
    if n_rows == H:
        pos.zero_()
        m = torch.zeros_like(m)
        last.fill_(W + 3)
    else:
        pos = torch.where(over, torch.randint(0, max_start, (G, P), device=dev), pos)
        m = torch.where(over[:, :, None], 0.0, m.detach())
        last = torch.where(over, W + 3, last)
    if it >= iters - max(1, iters // 10):
        keep_obj.append(obj.detach())
    if it % max(1, iters // 5) == 0:
        msg = [f'it {it:4d} | train bits/1k (best-K mean):']
        for mi, mname in enumerate(modes):
            vm = data_nll_bits[mi * L_eval * K:(mi + 1) * L_eval * K].reshape(L_eval, K).min(1).values.mean().item() * 1000
            msg.append(f'{mname} {vm:6.1f}')
        msg.append(f'| {time.time()-t0:.0f}s')
        print(' '.join(msg), flush=True)

# Exact full-sequence evaluation on 0..n (train) and n..2n (causal held-out) carrying m continuously from 0!
with torch.no_grad():
    m_ev = torch.zeros(G, 1, D, device=dev)
    last_ev = torch.full((G, 1), W + 3, dtype=torch.long, device=dev)
    li1 = life_of_g[:, None]  # (G, 1)
    tr_lp_sum = torch.zeros(G, device=dev)
    tr_tl_sum = torch.zeros(G, device=dev)
    te_lp_all = []
    te_tl_all = []
    chunk = 500
    for s in range(0, 2 * n_rows, chunk):
        e = min(2 * n_rows, s + chunk)
        # Split cleanly at n_rows so train and test boundaries are exact
        if s < n_rows < e:
            segs = [(s, n_rows), (n_rows, e)]
        else:
            segs = [(s, e)]
        for a0, b0 in segs:
            ab = a_all[li1, a0:b0]
            wb = w_all[li1, a0:b0]
            rb = r_all[li1, a0:b0]
            tlb = tl_all[li1, a0:b0]
            m_ev, last_ev, lp = run_batch(m_ev, ab, wb, rb, last_ev)
            if b0 <= n_rows:
                tr_lp_sum += lp[:, 0].sum(1)
                tr_tl_sum += tlb[:, 0].sum(1)
            else:
                te_lp_all.append(lp[:, 0])   # (G, seg_len)
                te_tl_all.append(tlb[:, 0])  # (G, seg_len)
    te_lp = torch.cat(te_lp_all, dim=1)  # (G, n_rows)
    te_tl = torch.cat(te_tl_all, dim=1)  # (G, n_rows)
    tr_nll_bits = (tr_tl_sum - tr_lp_sum) / math.log(2.0)  # total bits on 0..n
    pen_tot_bits = is_map * prior_nll_nats() / math.log(2.0)
    sel_score = tr_nll_bits + pen_tot_bits  # EXACT full-sequence train NLL (MLE) or neg log-posterior (MAP)
    te_bits = (te_tl - te_lp).sum(1) / math.log(2.0)       # total bits on n..2n

    # Reshape to (2, L_eval, K)
    sel_score = sel_score.reshape(M_modes, L_eval, K)
    tr_nll_bits = tr_nll_bits.reshape(M_modes, L_eval, K)
    te_bits = te_bits.reshape(M_modes, L_eval, K)
    te_lp_r = te_lp.reshape(M_modes, L_eval, K, n_rows)
    te_tl_r = te_tl.reshape(M_modes, L_eval, K, n_rows)
    B_vals = lB.exp().reshape(M_modes, L_eval, K)

    scale10k = 10000.0 / n_rows
    print(f'\n=== CAUSAL SPLIT-HALF CEILING: {body} D={D} fit 0..{n_rows} -> score {n_rows}..{2*n_rows} ({time.time()-t0:.1f}s) ===')
    for mi, mname in enumerate(modes):
        best1_10k, top4_mix_10k, all16_mix_10k, tr_best_10k = [], [], [], []
        best1_raw = []
        for l in range(L_eval):
            ord_k = sel_score[mi, l].argsort()
            k0 = ord_k[0].item()
            b1 = te_bits[mi, l, k0].item()
            tr1 = tr_nll_bits[mi, l, k0].item()
            # Predictive mixture over top-4 restarts selected ONLY by 0..n score (exact log-mean-exp per row, causal!)
            top4 = ord_k[:4]
            # Sequential predictive mixture: weight each restart by cumulative causal likelihood on n..t (or equal-weight mixture of top4)
            # Wait: equal-weight mixture of top-4 trajectories = log(1/4 sum_k exp(sum_{t=n}^{2n-1} lp_k(t)))!
            # Exact log P_mix(y_{n..2n-1}) = logsumexp_k(sum_t lp_k(t)) - log(4)
            mix4_lp = torch.logsumexp(te_lp_r[mi, l, top4].sum(1), dim=0) - math.log(4.0)
            mix4_bits = (te_tl_r[mi, l, 0].sum() - mix4_lp).item() / math.log(2.0)
            # Also Bayes-weighted mixture over all K=16 weighted by 0..n score (exact exp(-sel_score*ln2) prior over restarts? Just equal top4 & uniform 16!)
            mix16_lp = torch.logsumexp(te_lp_r[mi, l].sum(1), dim=0) - math.log(K)
            mix16_bits = (te_tl_r[mi, l, 0].sum() - mix16_lp).item() / math.log(2.0)
            # Best-3 restarts individually on test (diagnostic)
            t3 = [te_bits[mi, l, ord_k[j].item()].item() * scale10k for j in range(3)]
            best1_10k.append(b1 * scale10k)
            best1_raw.append(b1)
            top4_mix_10k.append(mix4_bits * scale10k)
            all16_mix_10k.append(mix16_bits * scale10k)
            tr_best_10k.append(tr1 * scale10k)
            print(f'  {mname:9s} life {l} | train_best {tr1*scale10k:7.1f}/10k | test_best1 {b1*scale10k:7.1f}/10k ({b1:6.1f} bits) | top3_sel {[round(x,1) for x in t3]} | mix_top4 {mix4_bits*scale10k:7.1f}/10k | mix_all16 {mix16_bits*scale10k:7.1f}/10k | B={B_vals[mi,l,k0].item():.2f}')
        print(f'  >>> {mname:9s} MEAN(4 lives) n={n_rows:5d}: train {np.mean(tr_best_10k):7.1f}/10k | test_best1 {np.mean(best1_10k):7.1f}/10k (raw {np.mean(best1_raw):6.1f} bits) | mix_top4 {np.mean(top4_mix_10k):7.1f}/10k | mix_all16 {np.mean(all16_mix_10k):7.1f}/10k', flush=True)
