"""Online Neural Rivals (GRU, LSTM, Causal Transformer) vs v16 in One Life (a89fb052).

Each of the L=12 lives has its OWN independent weights (ZERO cross-life weight sharing!), learning online
from that one life only with full replay access to past rows [0, t). Every row t is scored strictly BEFORE
learning from row t (bits behind truth = (tl_t - log P_hat(obs_t | hist_{<t}, a_t)) / ln 2).

Rivals:
  - gru  : Standard fused PyTorch nn.GRU (L=12 independent models), streaming TBPTT + optional past-row replay.
  - lstm : Standard fused PyTorch nn.LSTM (L=12 independent models), streaming TBPTT + optional past-row replay.
  - tf   : 2-layer Pre-LN Batched Causal Transformer (4 heads, SDPA is_causal=True, ctx up to 256).

Modes:
  --mode tune : Run the 8-config tuning grid on seed 4 for (--rival, --body), report all 8 configs & best.
  --mode eval : Run one specified config (from seed-4 tuning) on --seed (1, 2, or 3), reporting 1k/3k/10k/30k
                mean/median/worst bits behind truth and compute per row (us/row).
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
VOCAB = 21   # 2*(w in 0..8 or passed=9) + nw in {0,1} => 0..19; BOS = 20
LN2 = math.log(2.0)


@dataclass
class Args:
    mode: str = "tune"           # tune | eval
    rival: str = "gru"           # gru | lstm | tf
    body: str = "384"            # 384 | swap | leaky
    seed: int = 4                # 4 for tune; 1, 2, 3 for eval
    d: int = 16
    lr: float = 3e-3
    wd: float = 1e-2
    chunk_u: int = 16            # rows scored per pre-update chunk
    replay_r: int = 1            # Adam steps per chunk
    batch_b: int = 4             # replay windows per step (B=1 => pure online streaming TBPTT; B>1 => 1 newest + B-1 past)
    seq_len: int = 64            # replay window / context length
    n_layers: int = 1            # 1 or 2 for GRU/LSTM; 2 for Transformer
    compile: bool = True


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


def _batched_ln(x: torch.Tensor, g: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
    m = x.mean(dim=-1, keepdim=True)
    v = ((x - m) ** 2).mean(dim=-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + 1e-5) * g + bt


def _init_w(L: int, fi: int, fo: int, scale: float = 1.0) -> nn.Parameter:
    w = torch.randn(fi, fo, device=DEV, dtype=F32) * (scale / math.sqrt(fi))
    return nn.Parameter(w[None].expand(L, fi, fo).clone())


def _init_b(L: int, fo: int, val: float = 0.0) -> nn.Parameter:
    return nn.Parameter(torch.full((L, 1, fo), val, device=DEV, dtype=F32))


# ----------------------------------------------------------------------
# (a, b) Independent fused nn.GRU / nn.LSTM bank (L=12 independent lives, zero weight sharing!)
# ----------------------------------------------------------------------
class SingleRNN(nn.Module):
    def __init__(self, kind: str, d: int, n_layers: int = 1):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(VOCAB, d)
        nn.init.normal_(self.emb.weight, 0.0, 0.2)
        if kind == "gru":
            self.rnn = nn.GRU(d, d, num_layers=n_layers, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(d, d, num_layers=n_layers, batch_first=True)
            # Standard positive forget-gate bias (+1.0) so memory persists cleanly at birth
            for name, p in self.rnn.named_parameters():
                if "bias_ih" in name or "bias_hh" in name:
                    with torch.no_grad():
                        p[d:2 * d].fill_(0.5)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(d, 11)

    def forward(self, tok: torch.Tensor, h0=None):
        # tok: (B, S) -> logits (B, S, 11), h_last
        x = self.emb(tok)
        out, hn = self.rnn(x, h0)
        return self.head(out), hn


class RNNBank(nn.Module):
    """L=12 completely independent fused C++ nn.GRU / nn.LSTM models."""
    def __init__(self, kind: str, L: int, d: int, n_layers: int = 1, seed: int = 1):
        super().__init__()
        self.L = L; self.kind = kind
        models = []
        for _ in range(L):
            torch.manual_seed(seed)
            models.append(SingleRNN(kind, d, n_layers).to(DEV))
        self.models = nn.ModuleList(models)

    def forward(self, tok: torch.Tensor, h0_list=None):
        # tok: (L, B, S) -> logits (L, B, S, 11), h_list
        outs = []; hns = []
        for l in range(self.L):
            h_in = None if h0_list is None else h0_list[l]
            y, hn = self.models[l](tok[l], h_in)
            outs.append(y); hns.append(hn)
        return torch.stack(outs, dim=0), hns


# ----------------------------------------------------------------------
# (c) Batched 2-Layer Pre-LN Causal Transformer (SDPA is_causal=True)
# ----------------------------------------------------------------------
class _TFBlock(nn.Module):
    def __init__(self, L: int, d: int, n_heads: int = 4):
        super().__init__()
        self.d = d; self.nh = n_heads; self.dh = d // n_heads
        self.g1 = nn.Parameter(torch.ones(L, 1, d, device=DEV, dtype=F32))
        self.b1 = nn.Parameter(torch.zeros(L, 1, d, device=DEV, dtype=F32))
        self.Wqkv = _init_w(L, d, 3 * d)
        self.bqkv = _init_b(L, 3 * d)
        self.Wo = _init_w(L, d, d)
        self.bo = _init_b(L, d)

        self.g2 = nn.Parameter(torch.ones(L, 1, d, device=DEV, dtype=F32))
        self.b2 = nn.Parameter(torch.zeros(L, 1, d, device=DEV, dtype=F32))
        self.Wfc1 = _init_w(L, d, 2 * d)
        self.bfc1 = _init_b(L, 2 * d)
        self.Wfc2 = _init_w(L, 2 * d, d)
        self.bfc2 = _init_b(L, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L, B, S, d = x.shape
        xf = _batched_ln(x.reshape(L, B * S, d), self.g1, self.b1)
        qkv = (torch.bmm(xf, self.Wqkv) + self.bqkv).view(L * B, S, 3, self.nh, self.dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(L, B * S, d)
        x = x + (torch.bmm(att, self.Wo) + self.bo).view(L, B, S, d)
        xm = _batched_ln(x.reshape(L, B * S, d), self.g2, self.b2)
        m = F.silu(torch.bmm(xm, self.Wfc1) + self.bfc1)
        return x + (torch.bmm(m, self.Wfc2) + self.bfc2).view(L, B, S, d)


class BatchedTransformer(nn.Module):
    def __init__(self, L: int, d: int, max_ctx: int, n_heads: int = 4, n_layers: int = 2, seed: int = 1):
        super().__init__()
        self.L = L; self.d = d; self.max_ctx = max_ctx
        torch.manual_seed(seed)
        self.emb = nn.Parameter((torch.randn(VOCAB, d, device=DEV, dtype=F32) * 0.2)[None].expand(L, VOCAB, d).clone())
        self.pos = nn.Parameter((torch.randn(max_ctx, d, device=DEV, dtype=F32) * 0.05)[None, None].expand(L, 1, max_ctx, d).clone())
        self.blks = nn.ModuleList([_TFBlock(L, d, n_heads) for _ in range(n_layers)])
        self.gn = nn.Parameter(torch.ones(L, 1, d, device=DEV, dtype=F32))
        self.bn = nn.Parameter(torch.zeros(L, 1, d, device=DEV, dtype=F32))
        self.W_out = _init_w(L, d, 11)
        self.b_out = _init_b(L, 11)

    def forward(self, tok: torch.Tensor, h0=None):
        L, B, S = tok.shape; d = self.d
        idx = tok.reshape(L, B * S, 1).expand(L, B * S, d)
        x = self.emb.gather(1, idx).view(L, B, S, d) + self.pos[:, :, :S, :]
        for blk in self.blks:
            x = blk(x)
        xf = _batched_ln(x.reshape(L, B * S, d), self.gn, self.bn)
        logits = (torch.bmm(xf, self.W_out) + self.b_out).view(L, B, S, 11)
        return logits, None


def _detach_h(h_list):
    if h_list is None:
        return None
    out = []
    for h in h_list:
        if isinstance(h, tuple):
            out.append((h[0].detach(), h[1].detach()))
        else:
            out.append(h.detach())
    return out


def run_one_config(
    rival: str, body: str, seed: int, d: int, lr: float, wd: float, chunk_u: int, replay_r: int, batch_b: int,
    seq_len: int, n_layers: int = 1, use_compile: bool = True, tag: str = "",
):
    path = f"/var/tmp/oab/neon/stream_{body}_s{seed}.bin"
    L, T, a_np, w_np, nw_np, tl_np = load_stream_bin(path)

    # Exact causal inputs: tok_in[:, t] depends ONLY on rows 0..t-1!
    tok_prev = 2 * np.where(a_np == 1, w_np, 9) + nw_np
    tok_in_np = np.empty((L, T), dtype=np.int64)
    tok_in_np[:, 0] = 20  # BOS
    tok_in_np[:, 1:] = tok_prev[:, :-1]

    tok_in = torch.as_tensor(tok_in_np, device=DEV, dtype=torch.long)
    a_t = torch.as_tensor(a_np, device=DEV, dtype=torch.long)
    w_t = torch.as_tensor(w_np, device=DEV, dtype=torch.long)
    nw_t = torch.as_tensor(nw_np, device=DEV, dtype=F32)
    tl_t = torch.as_tensor(tl_np, device=DEV, dtype=F64)

    if rival in ("gru", "lstm"):
        model = RNNBank(rival, L, d, n_layers=n_layers, seed=1)
    elif rival == "tf":
        nh = 4 if (d % 4 == 0 and d >= 16) else 2
        model = BatchedTransformer(L, d, max_ctx=seq_len, n_heads=nh, n_layers=n_layers, seed=1)
    else:
        raise ValueError(rival)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, foreach=True)

    def _compute_loss(logits, a_b, w_b, nw_b, mask_b):
        lw = logits[..., :9]
        lnw_all = logits[..., 9:11]
        lnw = lnw_all.gather(-1, a_b[..., None])[..., 0]
        logp_w = F.log_softmax(lw, dim=-1).gather(-1, w_b[..., None])[..., 0]
        nll = (-logp_w * a_b.to(F32) + F.binary_cross_entropy_with_logits(lnw, nw_b, reduction="none")) * mask_b
        return (nll.sum(dim=(1, 2)) / mask_b.sum(dim=(1, 2)).clamp(min=1.0)).sum()

    def _upd_step(tok_b, a_b, w_b, nw_b, mask_b):
        logits, _ = model(tok_b, None)
        loss = _compute_loss(logits, a_b, w_b, nw_b, mask_b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    def _eval_ctx(tok_c):
        return model(tok_c, None)[0]

    # Compile TF (huge win on SDPA/bmm); keep fused C++ MIOpen GRU/LSTM uncompiled (zero compile hang!)
    upd_fn = torch.compile(_upd_step, mode="default") if (use_compile and rival == "tf") else _upd_step
    eval_fn = torch.compile(_eval_ctx, mode="default") if (use_compile and rival == "tf") else _eval_ctx

    pad_len = seq_len
    tok_pad = torch.cat([torch.full((L, pad_len), 20, device=DEV, dtype=torch.long), tok_in], dim=1)
    a_pad = torch.cat([torch.zeros((L, pad_len), device=DEV, dtype=torch.long), a_t], dim=1)
    w_pad = torch.cat([torch.zeros((L, pad_len), device=DEV, dtype=torch.long), w_t], dim=1)
    nw_pad = torch.cat([torch.zeros((L, pad_len), device=DEV, dtype=F32), nw_t], dim=1)
    valid_pad = torch.cat([torch.zeros(pad_len, device=DEV, dtype=F32), torch.ones(T, device=DEV, dtype=F32)], dim=0)
    ar_s = torch.arange(seq_len, device=DEV)

    if use_compile and rival == "tf":
        with torch.no_grad():
            _ = eval_fn(tok_pad[:, :seq_len][:, None, :])
        torch.cuda.synchronize()

    rng_g = torch.Generator(device=DEV).manual_seed(12345 + seed)
    cum_bits = torch.zeros(L, device=DEV, dtype=F64)
    marks = (1000, 3000, 10000, 30000)
    bits_at = {}
    h_cur = None
    refresh_len = min(128, max(seq_len, 64))

    t0_wall = time.perf_counter()
    pos = 0
    while pos < T:
        u_now = min(chunk_u, 8) if pos < 256 else chunk_u
        nxt = min(T, pos + u_now)
        for mk in marks:
            if pos < mk < nxt:
                nxt = mk
                break
        clen = nxt - pos

        # --- 1. STRICTLY PRE-UPDATE CAUSAL SCORING ON [pos, nxt) ---
        if rival in ("gru", "lstm") and batch_b == 1 and replay_r == 1:
            # Pure online streaming TBPTT: forward ONCE with grad, score pre-update, then step!
            logits_all, h_next = model(tok_in[:, pos:nxt][:, None, :], h_cur)
            with torch.no_grad():
                la = logits_all[:, 0, :, :]
                lw = la[..., :9].to(F64); lnw_all = la[..., 9:11].to(F64)
                a_c = a_t[:, pos:nxt]; w_c = w_t[:, pos:nxt]; nw_c = nw_t[:, pos:nxt].to(F64)
                lp_w = F.log_softmax(lw, dim=-1).gather(-1, w_c[..., None])[..., 0] * a_c.to(F64)
                lnw = lnw_all.gather(-1, a_c[..., None])[..., 0]
                lp_nw = -F.softplus(-lnw) * nw_c - F.softplus(lnw) * (1.0 - nw_c)
                cum_bits += ((tl_t[:, pos:nxt] - (lp_w + lp_nw)) / LN2).sum(dim=1)
            if nxt in marks:
                bits_at[nxt] = cum_bits.cpu().numpy().copy()
            # Update on this exact chunk (carrying h_cur across the entire 30k-row life!)
            m1 = torch.ones(L, 1, clen, device=DEV, dtype=F32)
            loss = _compute_loss(logits_all, a_t[:, pos:nxt][:, None, :], w_t[:, pos:nxt][:, None, :], nw_t[:, pos:nxt][:, None, :], m1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            h_cur = _detach_h(h_next)
            pos = nxt
            continue

        with torch.no_grad():
            if rival == "tf":
                win_tok = tok_pad[:, pad_len + nxt - seq_len : pad_len + nxt][:, None, :]
                logits_all = eval_fn(win_tok)[:, 0, -clen:, :]
            else:
                logits_all, h_cur = model(tok_in[:, pos:nxt][:, None, :], h_cur)
                logits_all = logits_all[:, 0, :, :]

            lw = logits_all[..., :9].to(F64)
            lnw_all = logits_all[..., 9:11].to(F64)
            a_c = a_t[:, pos:nxt]; w_c = w_t[:, pos:nxt]; nw_c = nw_t[:, pos:nxt].to(F64)
            lp_w = F.log_softmax(lw, dim=-1).gather(-1, w_c[..., None])[..., 0] * a_c.to(F64)
            lnw = lnw_all.gather(-1, a_c[..., None])[..., 0]
            lp_nw = -F.softplus(-lnw) * nw_c - F.softplus(lnw) * (1.0 - nw_c)
            cum_bits += ((tl_t[:, pos:nxt] - (lp_w + lp_nw)) / LN2).sum(dim=1)

        if nxt in marks:
            bits_at[nxt] = cum_bits.cpu().numpy().copy()

        # --- 2. LEARN FROM ALL PAST ROWS [0, nxt) (FULL REPLAY ACCESS!) ---
        n_steps = max(1, replay_r) if nxt >= 16 else 1
        for _ in range(n_steps):
            if nxt <= 1:
                ends = torch.ones(batch_b, device=DEV, dtype=torch.long)
            else:
                ends = torch.randint(1, nxt + 1, (batch_b,), device=DEV, generator=rng_g)
                ends[0] = nxt
            starts = pad_len + ends - seq_len
            idx = starts[:, None] + ar_s[None, :]
            mask_b = valid_pad[idx][None].expand(L, batch_b, seq_len)
            upd_fn(tok_pad[:, idx], a_pad[:, idx], w_pad[:, idx], nw_pad[:, idx], mask_b)

        # --- 3. REFRESH RECURRENT HIDDEN STATE ON LAST refresh_len ROWS ---
        if rival != "tf":
            with torch.no_grad():
                r_s = max(0, nxt - refresh_len)
                _, h_cur = model(tok_in[:, r_s:nxt][:, None, :], None)
                h_cur = _detach_h(h_cur)

        pos = nxt

    torch.cuda.synchronize()
    elap = time.perf_counter() - t0_wall
    us_row = 1e6 * elap / (L * T)
    parts = []
    for mk in marks:
        arr = bits_at[mk]
        parts.append(f"{mk//1000}k:{arr.mean():.1f}/{np.median(arr):.1f}/{arr.max():.1f}")
    print(
        f"[{rival:4s} {body:5s} s={seed} d={d:2d} L={n_layers} lr={lr:.0e} wd={wd:.0e} U={chunk_u:2d} R={replay_r} B={batch_b:2d} S={seq_len:3d}{tag}] "
        f"{elap:5.1f}s ({us_row:6.1f} us/row) | bits mean/med/max: " + " ".join(parts),
        flush=True,
    )
    return float(bits_at[30000].mean()), elap


def get_tuning_grid(rival: str):
    """8 diverse, well-regularized configs per rival (size, lr, wd, pure online vs light/medium replay, context)."""
    if rival in ("gru", "lstm"):
        # (d, n_layers, lr, wd, U, R, B, S)
        return [
            (16, 1, 1e-2, 1e-2, 16, 1, 1,  64),   # cfg0: pure online streaming TBPTT (zero replay overfitting!)
            (16, 1, 3e-3, 1e-2, 16, 1, 1,  64),   # cfg1: pure online slower lr
            (32, 1, 3e-3, 1e-2, 16, 1, 1,  64),   # cfg2: wider pure online
            (16, 1, 3e-3, 1e-2, 16, 1, 4,  64),   # cfg3: light replay (B=4, R=1)
            (16, 1, 3e-3, 3e-2, 16, 1, 8,  64),   # cfg4: moderate replay + stronger wd
            (32, 1, 3e-3, 3e-2, 32, 1, 8,  64),   # cfg5: wider + chunk 32 light replay
            (16, 1, 1e-3, 1e-2, 16, 2, 8, 128),   # cfg6: longer BPTT 128 + R=2
            (16, 2, 3e-3, 3e-2, 16, 1, 4,  64),   # cfg7: 2-layer light replay
        ]
    elif rival == "tf":
        # (d, n_layers, lr, wd, U, R, B, S)
        return [
            (16, 2, 3e-3, 1e-2, 16, 1, 4, 128),   # cfg0: small d=16, light replay, ctx=128
            (16, 2, 3e-3, 3e-2, 16, 1, 8, 128),   # cfg1: d=16, B=8, strong wd
            (16, 2, 1e-2, 3e-2, 32, 1, 4, 128),   # cfg2: fast lr, very light replay (U=32, B=4)
            (16, 2, 3e-3, 3e-2, 32, 1, 8, 256),   # cfg3: long ctx=256!
            (32, 2, 3e-3, 3e-2, 32, 1, 8, 128),   # cfg4: d=32, strong wd, light replay
            (32, 2, 1e-3, 3e-2, 16, 1, 8, 128),   # cfg5: d=32, slower lr
            (16, 1, 3e-3, 1e-2, 16, 1, 4, 128),   # cfg6: 1-layer tiny TF (least overfitting!)
            (16, 2, 3e-3, 1e-2, 16, 1, 4,  64),   # cfg7: shorter ctx=64
        ]
    raise ValueError(rival)


def get_tuning_grid2(rival: str):
    """4 refined configs around the first-round seed-4 winners (total 12 settings tried per rival)."""
    if rival in ("gru", "lstm"):
        return [
            (32, 1, 3e-3, 3e-2, 16, 1,  8, 64),   # cfg8: 2x more frequent updates than cfg5
            (32, 1, 6e-3, 3e-2, 16, 1,  8, 64),   # cfg9: faster lr + U=16
            (32, 1, 3e-3, 5e-2, 16, 1, 16, 64),   # cfg10: bigger batch + stronger wd
            (64, 1, 3e-3, 5e-2, 32, 1,  8, 64),   # cfg11: d=64 with strong wd + light replay
        ]
    elif rival == "tf":
        return [
            (16, 2, 3e-3, 3e-2, 16, 1,  8,  64),  # cfg8: cfg1 + S=64
            (16, 2, 6e-3, 5e-2, 16, 1,  8,  64),  # cfg9: faster lr + stronger wd + S=64
            (16, 2, 3e-3, 5e-2, 16, 1, 16, 128),  # cfg10: B=16 + stronger wd + S=128
            (32, 2, 3e-3, 5e-2, 16, 1,  8,  64),  # cfg11: d=32 + S=64 + strong wd
        ]
    raise ValueError(rival)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode in ("tune", "tune2"):
        grid = get_tuning_grid(args.rival) if args.mode == "tune" else get_tuning_grid2(args.rival)
        off = 0 if args.mode == "tune" else 8
        print(f"=== SEED-4 {args.mode.upper()} ({args.rival} on {args.body}, {len(grid)} settings) ===", flush=True)
        best_val = 1e30; best_cfg = None
        for i, (d, nl, lr, wd, U, R, B, S) in enumerate(grid):
            v, _ = run_one_config(args.rival, args.body, args.seed, d, lr, wd, U, R, B, S, n_layers=nl, use_compile=args.compile, tag=f" cfg{off+i}")
            if v < best_val:
                best_val = v; best_cfg = (off + i, d, nl, lr, wd, U, R, B, S)
        print(
            f"BEST ON SEED 4 ({args.rival} {args.body} {args.mode}): cfg{best_cfg[0]} "
            f"--d {best_cfg[1]} --n-layers {best_cfg[2]} --lr {best_cfg[3]} --wd {best_cfg[4]} "
            f"--chunk-u {best_cfg[5]} --replay-r {best_cfg[6]} --batch-b {best_cfg[7]} --seq-len {best_cfg[8]} "
            f"-> 30k mean={best_val:.1f} bits",
            flush=True,
        )
    elif args.mode == "eval":
        run_one_config(
            args.rival, args.body, args.seed, args.d, args.lr, args.wd, args.chunk_u, args.replay_r, args.batch_b,
            args.seq_len, n_layers=args.n_layers, use_compile=args.compile,
        )
    else:
        raise ValueError(args.mode)
