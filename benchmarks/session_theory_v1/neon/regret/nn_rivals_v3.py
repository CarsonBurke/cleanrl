"""Single-Setting General Recurrent Net v3: Two-Substep mLSTM + Carried Snapshot Replay + M=16 Bayes Mix (c669a348).

Built from first-principles diagnosis of nn_rivals_v2.py (tested ONLY on the 5 known streams; sealed pair is spent):
  1. Two-substep Multiplicative LSTM (mLSTM, Krause et al. 2016): feeds tok_{t-1} then nw_{t-1} through ONE shared
     cell with multiplicative input-state interaction m = (W_mx x + b_mx) * (W_mh h), giving every symbol a learned
     rank-d state transition matrix without discrete/reset assumptions (fixes age 0-2 loss after nw=1).
  2. True infinite-horizon carried state + snapshot-initialized S=128 replay (R2D2-style h_snap every 16 rows,
     16-step burn-in on non-zero starts, soft re-sync from h_snap 128 rows back every 64 rows): eliminates v2's
     64-step refresh_len lobotomy on long chains and slow regimes.
  3. Tight early online update cadence (U=2 for t<256, U=4 for t<2000, U=8 for t<8000, U=16 after): cuts 0-1k lag.
  4. ONE fixed M=16 sequential Bayes mixture in a single GPU bmm (4 LRs x 2 WDs x 2 seeds, warm-decay LR):
     zero per-body config picking, exact word/reply split, and age-stratified row-loss diagnostics.
"""
from dataclasses import dataclass
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

from cleanrl.shared.runtime import configure_runtime

DEV = torch.device("cuda")
F32 = torch.float32
F64 = torch.float64
LN2 = math.log(2.0)
SNAP_STRIDE = 16


@dataclass
class Args:
    body: str = "hybrid"         # 384 | swap | leaky | hybrid | wide8
    seed: int = 4                # 4 for ablations; 1, 2, 3 for scored 36-life eval
    arch: str = "mlstm2"         # mlstm2 (2-substep dmLSTM) | lstm1 (1-substep LSTM) | mlstm1 (1-substep dmLSTM)
    M: int = 8                   # single unified Bayes mixture (4 LRs x 2 WDs, matches v6 M=8!)
    d: int = 32
    lr_lo: float = 2.0e-3
    lr_hi: float = 1.6e-2
    wd_lo: float = 2.0e-2
    wd_hi: float = 8.0e-2
    t_half: float = 3000.0
    batch_b: int = 8
    seq_len: int = 96
    burn_in: int = 16
    carry_snap: bool = True      # True: carried h_cur + h_snap replay; False: v2 zero-init refresh=64 ablation
    fast_early: bool = True      # True: U=4 for t<1024, U=16 after; False: U=16
    opt: str = "adamw"           # adamw | mixed (half adamw, half muon!)
    tag: str = ""


def load_stream_bin(path: str):
    with open(path, "rb") as fp:
        hdr = np.fromfile(fp, dtype=np.int32, count=2)
        L, T = int(hdr[0]), int(hdr[1])
        N = L * T
        a = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        w = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        nw = np.fromfile(fp, dtype=np.uint8, count=N).reshape(L, T)
        tl = np.fromfile(fp, dtype=np.float64, count=N).reshape(L, T)
    return L, T, a, w, nw, tl


def body_vocab(body: str) -> int:
    return 27 if body == "wide8" else 9


def _init_w_multi(L: int, M: int, fi: int, fo: int, base_seed: int, scale: float = 1.0) -> nn.Parameter:
    ws = []
    for m in range(M):
        torch.manual_seed(base_seed + 1009 * m + 37 * fi + 13 * fo)
        ws.append(torch.randn(fi, fo, device=DEV, dtype=F32) * (scale / math.sqrt(fi)))
    W_m = torch.stack(ws, dim=0)
    return nn.Parameter(W_m[None].expand(L, M, fi, fo).reshape(L * M, fi, fo).clone())


def _init_b_multi(E: int, fo: int, val: float = 0.0) -> nn.Parameter:
    return nn.Parameter(torch.full((E, 1, fo), val, device=DEV, dtype=F32))


class MultiBatchedMLSTM(nn.Module):
    """Unified batched mLSTM supporting 2-substep (tok then nw) or 1-substep (additive) feeding."""

    def __init__(self, L: int, M: int, W_out: int, d: int, two_substep: bool = True, mult: bool = True, base_seed: int = 201):
        super().__init__()
        E = L * M; self.E = E; self.d = d; self.W_out = W_out
        self.two_substep = two_substep; self.mult = mult
        # Symbols: 0..W-1 words, W=passed, W+1=BOS_tok, W+2=nw0, W+3=nw1, W+4=BOS_nw
        V_sym = W_out + 5
        self.emb = _init_w_multi(L, M, V_sym, d, base_seed + 1, scale=0.25 * math.sqrt(V_sym))
        if mult:
            self.W_mx = _init_w_multi(L, M, d, d, base_seed + 2, scale=0.25)
            self.b_mx = _init_b_multi(E, d, val=1.0)
        self.W_ix = _init_w_multi(L, M, d, 4 * d, base_seed + 4)
        self.W_ih_m = _init_w_multi(L, M, d, 4 * d, base_seed + 5)
        self.b_g = _init_b_multi(E, 4 * d, val=0.0)
        with torch.no_grad():
            self.b_g[:, :, d:2 * d].fill_(1.5)  # strong retention bias at birth
        self.W_head = _init_w_multi(L, M, d, W_out + 2, base_seed + 6)
        self.b_head = _init_b_multi(E, W_out + 2, val=0.0)

    def _step(self, x_ix: torch.Tensor, x_mx: torch.Tensor | None, h: torch.Tensor, c: torch.Tensor):
        d = self.d
        m = (x_mx * h) if self.mult else h
        g = x_ix + torch.bmm(m, self.W_ih_m)
        i_g = torch.sigmoid(g[:, :, :d])
        f_g = torch.sigmoid(g[:, :, d:2 * d])
        o_g = torch.sigmoid(g[:, :, 2 * d:3 * d])
        n_g = torch.tanh(g[:, :, 3 * d:])
        c = f_g * c + i_g * n_g
        h = o_g * torch.tanh(c)
        return h, c

    def forward(self, tok: torch.Tensor, nw_sym: torch.Tensor, h0=None):
        # tok, nw_sym: (E, B, S) symbol indices into self.emb
        E, B, S = tok.shape; d = self.d
        if h0 is None:
            h = torch.zeros(E, B, d, device=tok.device, dtype=F32)
            c = torch.zeros(E, B, d, device=tok.device, dtype=F32)
        else:
            h, c = h0

        if self.two_substep:
            # Interleave [tok_0, nw_0, tok_1, nw_1, ...] -> (E, B, 2*S)
            seq = torch.stack([tok, nw_sym], dim=3).reshape(E, B * 2 * S, 1).expand(E, B * 2 * S, d)
            x = self.emb.gather(1, seq)                                # (E, B*2*S, d)
            x_ix = (torch.bmm(x, self.W_ix) + self.b_g).view(E, B, 2 * S, 4 * d)
            x_mx = (torch.bmm(x, self.W_mx) + self.b_mx).view(E, B, 2 * S, d) if self.mult else None
            hs = []
            for t in range(S):
                t2 = 2 * t
                h, c = self._step(x_ix[:, :, t2, :], x_mx[:, :, t2, :] if self.mult else None, h, c)
                h, c = self._step(x_ix[:, :, t2 + 1, :], x_mx[:, :, t2 + 1, :] if self.mult else None, h, c)
                hs.append(h)
        else:
            it = tok.reshape(E, B * S, 1).expand(E, B * S, d)
            inw = nw_sym.reshape(E, B * S, 1).expand(E, B * S, d)
            x = self.emb.gather(1, it) + self.emb.gather(1, inw)
            x_ix = (torch.bmm(x, self.W_ix) + self.b_g).view(E, B, S, 4 * d)
            x_mx = (torch.bmm(x, self.W_mx) + self.b_mx).view(E, B, S, d) if self.mult else None
            hs = []
            for t in range(S):
                h, c = self._step(x_ix[:, :, t, :], x_mx[:, :, t, :] if self.mult else None, h, c)
                hs.append(h)

        H = torch.stack(hs, dim=2).reshape(E, B * S, d)
        logits = (torch.bmm(H, self.W_head) + self.b_head).view(E, B, S, self.W_out + 2)
        return logits, (h, c)


def _newton_schulz5(G: torch.Tensor) -> torch.Tensor:
    trans = G.shape[-2] > G.shape[-1]
    X = G.transpose(-1, -2) if trans else G
    X = X / (X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7))
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X.transpose(-1, -2) if trans else X


class DiverseBayesOptimizer:
    """Per-member (lr_m, wd_m) AdamW with optional half-Muon diversity across M members in ONE bmm."""

    def __init__(self, named_params, lr_vec: torch.Tensor, wd_vec: torch.Tensor, muon_mask: torch.Tensor | None = None):
        self.params = list(named_params)
        self.lr_vec = lr_vec
        self.wd_vec = wd_vec
        self.muon_mask = muon_mask  # (E,) bool or None
        self.step_num = 0
        self.m1 = [torch.zeros_like(p) for _, p in self.params]
        self.m2 = [torch.zeros_like(p) for _, p in self.params]
        self.is_mat = [
            (p.ndim == 3) and (p.shape[1] >= 4) and (p.shape[2] >= 4) and ("emb" not in n)
            for n, p in self.params
        ]

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0):
        self.step_num += 1
        bc1 = 1.0 - 0.9 ** self.step_num
        bc2 = 1.0 - 0.999 ** self.step_num
        for idx, (_, p) in enumerate(self.params):
            g = p.grad
            if g is None:
                continue
            sh = (-1,) + (1,) * (p.ndim - 1)
            lr_p = (self.lr_vec * lr_scale).view(sh)
            wd_p = self.wd_vec.view(sh)
            m1 = self.m1[idx]; m2 = self.m2[idx]
            m1.mul_(0.9).add_(g, alpha=0.1)
            m2.mul_(0.999).addcmul_(g, g, value=0.001)
            adam_dir = (m1 / bc1) / ((m2 / bc2).sqrt() + 1e-8)
            if self.muon_mask is not None and self.is_mat[idx]:
                # Compute Muon direction for the Muon half of members
                orth = _newton_schulz5(g + 0.9 * (m1 / bc1))
                sc = math.sqrt(max(1.0, p.shape[1] / float(p.shape[2]))) * 0.25
                step_dir = torch.where(self.muon_mask.view(sh), orth * sc, adam_dir)
            else:
                step_dir = adam_dir
            p.mul_(1.0 - lr_p * wd_p).add_(step_dir * (-lr_p))


def run_v3(args: Args):
    W_out = body_vocab(args.body)
    path = f"/var/tmp/oab/neon/stream_{args.body}_s{args.seed}.bin"
    L, T, a_np, w_np, nw_np, tl_np = load_stream_bin(path)
    M = args.M; E = L * M; d = args.d

    tok_prev = np.where(a_np == 1, w_np, W_out)
    tok_in_np = np.empty((L, T), dtype=np.int64); tok_in_np[:, 0] = W_out + 1; tok_in_np[:, 1:] = tok_prev[:, :-1]
    nw_sym_np = np.empty((L, T), dtype=np.int64); nw_sym_np[:, 0] = W_out + 4; nw_sym_np[:, 1:] = W_out + 2 + nw_np[:, :-1]

    tok_l = torch.as_tensor(tok_in_np, device=DEV, dtype=torch.long)
    nws_l = torch.as_tensor(nw_sym_np, device=DEV, dtype=torch.long)
    a_l = torch.as_tensor(a_np, device=DEV, dtype=torch.long)
    w_l = torch.as_tensor(w_np, device=DEV, dtype=torch.long)
    nw_l = torch.as_tensor(nw_np, device=DEV, dtype=F32)

    tok_e = tok_l[:, None].expand(L, M, T).reshape(E, T)
    nws_e = nws_l[:, None].expand(L, M, T).reshape(E, T)
    a_e = a_l[:, None].expand(L, M, T).reshape(E, T)
    w_e = w_l[:, None].expand(L, M, T).reshape(E, T)
    nw_e = nw_l[:, None].expand(L, M, T).reshape(E, T)

    two_sub = (args.arch == "mlstm2")
    mult = (args.arch in ("mlstm2", "mlstm1"))
    model = MultiBatchedMLSTM(L, M, W_out, d, two_substep=two_sub, mult=mult, base_seed=201)

    # Fixed M-member grid across (lr, wd, [opt], init): ZERO per-body tuning!
    if M == 1:
        lr_m = torch.tensor([math.sqrt(args.lr_lo * args.lr_hi)], device=DEV, dtype=F32)
        wd_m = torch.tensor([math.sqrt(args.wd_lo * args.wd_hi)], device=DEV, dtype=F32)
        mu_m = torch.zeros(1, device=DEV, dtype=torch.bool)
    else:
        n_lr = 4 if M >= 8 else M
        lrs = torch.exp(torch.linspace(math.log(args.lr_lo), math.log(args.lr_hi), n_lr, device=DEV, dtype=F32))
        wds = torch.tensor([args.wd_lo, args.wd_hi], device=DEV, dtype=F32)
        lr_m = torch.empty(M, device=DEV, dtype=F32)
        wd_m = torch.empty(M, device=DEV, dtype=F32)
        mu_m = torch.zeros(M, device=DEV, dtype=torch.bool)
        for m in range(M):
            lr_m[m] = lrs[m % n_lr]
            wd_m[m] = wds[(m // n_lr) % 2]
            if args.opt == "mixed" and (m >= M // 2):
                mu_m[m] = True
    lr_vec = lr_m[None].expand(L, M).reshape(E)
    wd_vec = wd_m[None].expand(L, M).reshape(E)
    mu_vec = mu_m[None].expand(L, M).reshape(E) if args.opt == "mixed" else None
    optim = DiverseBayesOptimizer(model.named_parameters(), lr_vec, wd_vec, muon_mask=mu_vec)

    # Snapshot buffer every SNAP_STRIDE=16 rows for infinite-horizon carried state!
    n_snaps = T // SNAP_STRIDE + 2
    h_snap = torch.zeros(E, n_snaps, d, device=DEV, dtype=F32)
    c_snap = torch.zeros(E, n_snaps, d, device=DEV, dtype=F32)

    S = args.seq_len
    B = args.batch_b
    ar_s = torch.arange(S, device=DEV)
    rng_g = torch.Generator(device=DEV).manual_seed(12345 + args.seed)
    lw_mix = torch.zeros(L, M, device=DEV, dtype=F64)
    lp_tot_trace = np.zeros((L, T), dtype=np.float64)
    lp_nw_trace = np.zeros((L, T), dtype=np.float64)
    marks = (1000, 3000, 10000, 30000)

    h_cur = torch.zeros(E, 1, d, device=DEV, dtype=F32)
    c_cur = torch.zeros(E, 1, d, device=DEV, dtype=F32)

    t0 = time.perf_counter()
    pos = 0
    while pos < T:
        if pos % SNAP_STRIDE == 0:
            h_snap[:, pos // SNAP_STRIDE, :] = h_cur[:, 0, :]
            c_snap[:, pos // SNAP_STRIDE, :] = c_cur[:, 0, :]

        if args.fast_early:
            u_now = 4 if pos < 1024 else 16
        else:
            u_now = 16
        nxt = min(T, pos + u_now)
        # Keep snapshot grid aligned on multiples of 16 once pos >= 16
        nxt_snap = ((pos // SNAP_STRIDE) + 1) * SNAP_STRIDE
        if pos < nxt_snap < nxt:
            nxt = nxt_snap
        for mk in marks:
            if pos < mk < nxt:
                nxt = mk
                break
        clen = nxt - pos

        # --- 1. STRICTLY PRE-UPDATE CAUSAL SCORING ---
        with torch.no_grad():
            logits_all, (h_next, c_next) = model(tok_e[:, pos:nxt][:, None, :], nws_e[:, pos:nxt][:, None, :], (h_cur, c_cur))
            logits_all = logits_all[:, 0, :, :]
            lw_log = logits_all[..., :W_out].to(F64).view(L, M, clen, W_out)
            lnw_all = logits_all[..., W_out:W_out + 2].to(F64).view(L, M, clen, 2)
            a_c = a_l[:, None, pos:nxt].expand(L, M, clen)
            w_c = w_l[:, None, pos:nxt].expand(L, M, clen)
            nw_c = nw_l[:, None, pos:nxt].to(F64).expand(L, M, clen)

            lp_w = F.log_softmax(lw_log, dim=-1).gather(-1, w_c[..., None])[..., 0] * a_c.to(F64)
            lnw = lnw_all.gather(-1, a_c[..., None])[..., 0]
            lp_nw = -F.softplus(-lnw) * nw_c - F.softplus(lnw) * (1.0 - nw_c)
            lp_tot = lp_w + lp_nw

            lp_row = torch.empty((L, clen), device=DEV, dtype=F64)
            lp_nw_row = torch.empty((L, clen), device=DEV, dtype=F64)
            for k in range(clen):
                z0 = torch.logsumexp(lw_mix, dim=1)
                wk = torch.softmax(lw_mix, dim=1)
                lp_nw_row[:, k] = torch.logsumexp(torch.log(wk.clamp(min=1e-300)) + lp_nw[:, :, k], dim=1)
                lw_mix = lw_mix + lp_tot[:, :, k]
                lp_row[:, k] = torch.logsumexp(lw_mix, dim=1) - z0
            lp_tot_trace[:, pos:nxt] = lp_row.cpu().numpy()
            lp_nw_trace[:, pos:nxt] = lp_nw_row.cpu().numpy()
            h_cur = h_next.detach(); c_cur = c_next.detach()

        # --- 2. LEARN FROM PAST ROWS [0, nxt) WITH SNAPSHOT-INITIALIZED REPLAY ---
        win_len = min(S, nxt)
        if nxt <= S:
            # Exact prefix [0, nxt) starting from h0=0, zero padding waste!
            tok_b = tok_e[:, :nxt][:, None, :]
            nws_b = nws_e[:, :nxt][:, None, :]
            a_b = a_e[:, :nxt][:, None, :]
            w_b = w_e[:, :nxt][:, None, :]
            nw_b = nw_e[:, :nxt][:, None, :]
            mask_b = torch.ones((E, 1, nxt), device=DEV, dtype=F32)
            h0_b = None
        else:
            # Align window starts to SNAP_STRIDE multiples so h_snap is exact!
            max_st = (nxt - S) // SNAP_STRIDE
            if max_st <= 0:
                st_idx = torch.zeros(B, device=DEV, dtype=torch.long)
            else:
                st_idx = torch.randint(0, max_st + 1, (B,), device=DEV, generator=rng_g)
                st_idx[0] = max_st  # always include most recent aligned window!
                if B >= 2:
                    rec_lo = max(0, max_st - 128)  # mild recency slot (last ~2048 rows)
                    st_idx[1] = torch.randint(rec_lo, max_st + 1, (1,), device=DEV, generator=rng_g)[0]
            starts = st_idx * SNAP_STRIDE
            idx = starts[:, None] + ar_s[None, :]                      # (B, S)
            tok_b = tok_e[:, idx]; nws_b = nws_e[:, idx]
            a_b = a_e[:, idx]; w_b = w_e[:, idx]; nw_b = nw_e[:, idx]
            mask_b = torch.ones((E, B, S), device=DEV, dtype=F32)
            if args.carry_snap:
                h0_b = (h_snap[:, st_idx, :], c_snap[:, st_idx, :])
                if args.burn_in > 0:
                    nz = (st_idx > 0).to(F32)[None, :, None]
                    mask_b[:, :, :args.burn_in] = 1.0 - nz
            else:
                h0_b = None

        model.zero_grad(set_to_none=True)
        logits_b, _ = model(tok_b, nws_b, h0_b)
        lw_b = logits_b[..., :W_out]
        lnw_b = logits_b[..., W_out:W_out + 2].gather(-1, a_b[..., None])[..., 0]
        logp_wb = F.log_softmax(lw_b, dim=-1).gather(-1, w_b[..., None])[..., 0]
        nll = (-logp_wb * a_b.to(F32) + F.binary_cross_entropy_with_logits(lnw_b, nw_b, reduction="none")) * mask_b
        loss = (nll.sum(dim=(1, 2)) / mask_b.sum(dim=(1, 2)).clamp(min=1.0)).sum()
        loss.backward()
        with torch.no_grad():
            sq = torch.zeros(E, device=DEV, dtype=F32)
            for p in model.parameters():
                if p.grad is not None:
                    sq += p.grad.pow(2).flatten(1).sum(dim=1)
            inv_n = 1.0 / sq.sqrt().clamp(min=1.0)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(inv_n.view((-1,) + (1,) * (p.ndim - 1)))
        lr_scale = 1.0 / math.sqrt(1.0 + nxt / args.t_half) if args.t_half > 0 else 1.0
        optim.step(lr_scale=lr_scale)

        # --- 3. STATE REFRESH ---
        if not args.carry_snap:
            with torch.no_grad():
                r_s = max(0, nxt - 64)
                _, (h_cur, c_cur) = model(tok_e[:, r_s:nxt][:, None, :], nws_e[:, r_s:nxt][:, None, :], None)
                h_cur = h_cur.detach(); c_cur = c_cur.detach()
        elif nxt % 128 == 0 and nxt >= 128:
            # Soft weight-freshness re-sync from carried snapshot 128 rows back (keeps infinite horizon!)
            with torch.no_grad():
                r_s = nxt - 128
                si = r_s // SNAP_STRIDE
                h0_r = (h_snap[:, si:si + 1, :], c_snap[:, si:si + 1, :])
                _, (h_cur, c_cur) = model(tok_e[:, r_s:nxt][:, None, :], nws_e[:, r_s:nxt][:, None, :], h0_r)
                h_cur = h_cur.detach(); c_cur = c_cur.detach()

        if nxt in (3000, 10000):
            b_now = ((tl_np[:, :nxt] - lp_tot_trace[:, :nxt]) / LN2).sum(axis=1).mean()
            print(f"  .. {args.arch} {args.body} s={args.seed} t={nxt} ({time.perf_counter()-t0:.1f}s) mean={b_now:.1f}", flush=True)

        pos = nxt

    torch.cuda.synchronize()
    elap = time.perf_counter() - t0
    rep_all = np.where(a_np == 1, 0.03, 0.02)
    tl_nw = np.log(np.where(nw_np == 1, rep_all, 1.0 - rep_all))
    tl_w = tl_np - tl_nw
    row_tot_b = (tl_np - lp_tot_trace) / LN2
    row_nw_b = (tl_nw - lp_nw_trace) / LN2
    row_w_b = row_tot_b - row_nw_b
    cum_b = np.cumsum(row_tot_b, axis=1)
    parts = [f"{mk//1000}k:{cum_b[:, mk-1].mean():.1f}/{np.median(cum_b[:, mk-1]):.1f}/{cum_b[:, mk-1].max():.1f}" for mk in marks]
    w_fin = torch.softmax(lw_mix, dim=1).mean(dim=0).cpu().numpy()
    top_m = int(np.argmax(w_fin))
    lives_str = " ".join(f"{v:.2f}" for v in cum_b[:, -1])
    print(
        f"[V3-{args.arch:6s} {args.body:6s} s={args.seed} M={M:2d} d={d} S={S:3d} cs={int(args.carry_snap)} fe={int(args.fast_early)} {args.opt:5s}{args.tag}] "
        f"{elap:5.1f}s ({1e6*elap/(L*T):5.1f} us/r, w={row_w_b.sum(1).mean():.1f} nw={row_nw_b.sum(1).mean():.1f}, topM={top_m}:{w_fin[top_m]:.2f}) | "
        + " ".join(parts) + f" | lives: {lives_str}",
        flush=True,
    )
    # Age-stratified late row diagnostic
    age = np.zeros((L, T), dtype=np.int32)
    for l in range(L):
        ag = 999
        for t in range(T):
            age[l, t] = ag
            ag = 0 if nw_np[l, t] == 1 else ag + 1
    m_a1 = (a_np == 1) & (np.arange(T)[None, :] >= 10000)
    age_str = []
    for lo, hi, lbl in ((0, 2, "0-2"), (3, 10, "3-10"), (11, 30, "11-30"), (31, 60, "31-60"), (61, 999999, "61+")):
        mk = m_a1 & (age >= lo) & (age <= hi)
        cnt = mk.sum() / L; s = row_w_b[mk].sum() / L
        age_str.append(f"age{lbl}:{s:.0f}b({s/max(cnt,1e-9):.3f}/r)")
    print(f"  [DIAG V3-{args.arch} {args.body} s={args.seed}] late_a1 {' '.join(age_str)}", flush=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    run_v3(tyro.cli(Args))
