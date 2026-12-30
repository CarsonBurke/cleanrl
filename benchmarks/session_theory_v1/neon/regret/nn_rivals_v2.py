"""Upgraded One-Life Neural Rivals v2: Factorized Inputs + M=8 Bayes Mixture + Warm-Decay LR + Muon (cd3f6050).

Designed to give online neural nets their strongest, fairest shot against belief_bounded_v1 on both the
original streams (384, swap, leaky; W=9) and the two harder streams (wide8 W=27; hybrid W=9):
  1. Factorized inputs: emb_tok(tok) + emb_nw(nw) (matches belief_bounded_v1's factorized symbol feed!).
  2. M=8 independent nets per life (L*M=96 models batched in ONE GPU bmm, ZERO cross-life weight sharing!),
     combined strictly causally by exact sequential Bayes weighting lw_m += log P_m(obs_t | hist_{<t}).
     Optional log-spaced lr_spread across the M members lets fast early nets dominate early and steady
     nets dominate late via pure forecast evidence!
  3. Warm-decaying step size lr(t) = lr_0 / sqrt(1 + t / t_half) + fast early update cadence (U=4 for t<512).
  4. Second-order / spectral optimizer option (--opt muon: 5-step Newton-Schulz polar orthogonalization on
     all 2-D weight matrices, equivalent to spectral Shampoo, <0.1ms/step) alongside --opt adamw.
  5. Also logs exact nw-only bits vs Jeffreys Beta(1/2,1/2) to quantify belief_bounded_v1's hardcoded nw head.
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


@dataclass
class Args:
    mode: str = "tune"           # tune | eval
    rival: str = "gru"           # gru | lstm | tf
    body: str = "384"            # 384 | swap | leaky | wide8 | hybrid
    seed: int = 4                # 4 for tune; 1, 2, 3 for eval
    M: int = 8                   # Bayes-weighted ensemble size per life (matches belief_bounded_v1 M=8!)
    d: int = 32
    opt: str = "adamw"           # adamw | muon
    lr: float = 1e-2
    t_half: float = 2000.0       # lr(t) = lr / sqrt(1 + t / t_half); 0 => constant lr
    lr_spread: float = 2.0       # geometric factor across M members (1.0 = identical lr; 2.0 = [lr/2 .. 2*lr])
    wd: float = 3e-2
    chunk_u: int = 16
    batch_b: int = 12
    seq_len: int = 64
    n_layers: int = 1
    compile: bool = True
    cfg_start: int = 0
    cfg_end: int = 99
    diag_rows: bool = False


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
    return {"wide8": 27, "blind1": 12, "blind2": 16}.get(body, 9)


def _batched_ln(x: torch.Tensor, g: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
    m = x.mean(dim=-1, keepdim=True)
    v = ((x - m) ** 2).mean(dim=-1, keepdim=True)
    return (x - m) * torch.rsqrt(v + 1e-5) * g + bt


def _init_w_multi(L: int, M: int, fi: int, fo: int, base_seed: int = 101, scale: float = 1.0) -> nn.Parameter:
    """Each ensemble member m=0..M-1 gets its OWN independent random init (shared across lives l=0..L-1)."""
    ws = []
    for m in range(M):
        torch.manual_seed(base_seed + 1009 * m + 37 * fi + 13 * fo)
        ws.append(torch.randn(fi, fo, device=DEV, dtype=F32) * (scale / math.sqrt(fi)))
    W_m = torch.stack(ws, dim=0)                                       # (M, fi, fo)
    return nn.Parameter(W_m[None].expand(L, M, fi, fo).reshape(L * M, fi, fo).clone())


def _init_b_multi(E: int, fo: int, val: float = 0.0) -> nn.Parameter:
    return nn.Parameter(torch.full((E, 1, fo), val, device=DEV, dtype=F32))


def _embed_factorized(emb_tok: torch.Tensor, emb_nw: torch.Tensor, tok: torch.Tensor, nw_prev: torch.Tensor) -> torch.Tensor:
    # emb_tok: (E, V_tok, d), emb_nw: (E, 3, d), tok/nw_prev: (E, B, S) -> (E, B, S, d)
    E, B, S = tok.shape; d = emb_tok.shape[-1]
    it = tok.reshape(E, B * S, 1).expand(E, B * S, d)
    inw = nw_prev.reshape(E, B * S, 1).expand(E, B * S, d)
    return (emb_tok.gather(1, it) + emb_nw.gather(1, inw)).view(E, B, S, d)


def _gru_scan(x_ih: torch.Tensor, W_hh: torch.Tensor, b_hh: torch.Tensor, h: torch.Tensor):
    S = x_ih.shape[2]
    d = h.shape[2]
    hs = []
    for t in range(S):
        xt = x_ih[:, :, t, :]
        ht = torch.bmm(h, W_hh) + b_hh
        r = torch.sigmoid(xt[:, :, :d] + ht[:, :, :d])
        z = torch.sigmoid(xt[:, :, d:2 * d] + ht[:, :, d:2 * d])
        n = torch.tanh(xt[:, :, 2 * d:] + r * ht[:, :, 2 * d:])
        h = (1.0 - z) * h + z * n
        hs.append(h)
    return torch.stack(hs, dim=2), h


def _lstm_scan(x_ih: torch.Tensor, W_hh: torch.Tensor, b_hh: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
    S = x_ih.shape[2]
    d = h.shape[2]
    hs = []
    for t in range(S):
        g = x_ih[:, :, t, :] + torch.bmm(h, W_hh) + b_hh
        i_g = torch.sigmoid(g[:, :, :d])
        f_g = torch.sigmoid(g[:, :, d:2 * d])
        o_g = torch.sigmoid(g[:, :, 2 * d:3 * d])
        n_g = torch.tanh(g[:, :, 3 * d:])
        c = f_g * c + i_g * n_g
        h = o_g * torch.tanh(c)
        hs.append(h)
    return torch.stack(hs, dim=2), h, c


# ----------------------------------------------------------------------
# Batched GRU (E = L * M independent models in ONE GPU bmm!)
# ----------------------------------------------------------------------
class MultiBatchedGRU(nn.Module):
    def __init__(self, L: int, M: int, W_out: int, d: int, base_seed: int = 101):
        super().__init__()
        E = L * M; self.E = E; self.d = d; self.W_out = W_out
        V_tok = W_out + 2  # 0..W-1 words, W=passed, W+1=BOS
        self.emb_tok = _init_w_multi(L, M, V_tok, d, base_seed + 1, scale=0.2 * math.sqrt(V_tok))
        self.emb_nw = _init_w_multi(L, M, 3, d, base_seed + 2, scale=0.2 * math.sqrt(3))
        self.W_ih = _init_w_multi(L, M, d, 3 * d, base_seed + 3)
        self.b_ih = _init_b_multi(E, 3 * d)
        self.W_hh = _init_w_multi(L, M, d, 3 * d, base_seed + 4)
        self.b_hh = _init_b_multi(E, 3 * d)
        with torch.no_grad():
            self.b_ih[:, :, d:2 * d].fill_(-1.0)  # bias toward keeping memory at birth
        self.W_head = _init_w_multi(L, M, d, W_out + 2, base_seed + 5)
        self.b_head = _init_b_multi(E, W_out + 2)

    def forward(self, tok: torch.Tensor, nw_prev: torch.Tensor, h0=None):
        E, B, S = tok.shape; d = self.d
        x = _embed_factorized(self.emb_tok, self.emb_nw, tok, nw_prev).reshape(E, B * S, d)
        x_ih = (torch.bmm(x, self.W_ih) + self.b_ih).view(E, B, S, 3 * d)
        h = torch.zeros(E, B, d, device=tok.device, dtype=F32) if h0 is None else h0
        H_seq, h = _gru_scan(x_ih, self.W_hh, self.b_hh, h)
        H = H_seq.reshape(E, B * S, d)
        logits = (torch.bmm(H, self.W_head) + self.b_head).view(E, B, S, self.W_out + 2)
        return logits, h


# ----------------------------------------------------------------------
# Batched LSTM (E = L * M independent models in ONE GPU bmm!)
# ----------------------------------------------------------------------
class MultiBatchedLSTM(nn.Module):
    def __init__(self, L: int, M: int, W_out: int, d: int, base_seed: int = 101):
        super().__init__()
        E = L * M; self.E = E; self.d = d; self.W_out = W_out
        V_tok = W_out + 2
        self.emb_tok = _init_w_multi(L, M, V_tok, d, base_seed + 1, scale=0.2 * math.sqrt(V_tok))
        self.emb_nw = _init_w_multi(L, M, 3, d, base_seed + 2, scale=0.2 * math.sqrt(3))
        self.W_ih = _init_w_multi(L, M, d, 4 * d, base_seed + 3)
        self.b_ih = _init_b_multi(E, 4 * d)
        self.W_hh = _init_w_multi(L, M, d, 4 * d, base_seed + 4)
        self.b_hh = _init_b_multi(E, 4 * d)
        with torch.no_grad():
            self.b_ih[:, :, d:2 * d].fill_(1.0)  # standard +1 forget-gate bias
        self.W_head = _init_w_multi(L, M, d, W_out + 2, base_seed + 5)
        self.b_head = _init_b_multi(E, W_out + 2)

    def forward(self, tok: torch.Tensor, nw_prev: torch.Tensor, h0=None):
        E, B, S = tok.shape; d = self.d
        x = _embed_factorized(self.emb_tok, self.emb_nw, tok, nw_prev).reshape(E, B * S, d)
        x_ih = (torch.bmm(x, self.W_ih) + self.b_ih).view(E, B, S, 4 * d)
        if h0 is None:
            h = torch.zeros(E, B, d, device=tok.device, dtype=F32)
            c = torch.zeros(E, B, d, device=tok.device, dtype=F32)
        else:
            h, c = h0
        H_seq, h, c = _lstm_scan(x_ih, self.W_hh, self.b_hh, h, c)
        H = H_seq.reshape(E, B * S, d)
        logits = (torch.bmm(H, self.W_head) + self.b_head).view(E, B, S, self.W_out + 2)
        return logits, (h, c)


# ----------------------------------------------------------------------
# Batched 2-Layer Pre-LN Causal Transformer (E = L * M independent models!)
# ----------------------------------------------------------------------
class _TFBlockMulti(nn.Module):
    def __init__(self, L: int, M: int, d: int, n_heads: int, base_seed: int):
        super().__init__()
        E = L * M; self.d = d; self.nh = n_heads; self.dh = d // n_heads
        self.g1 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.b1 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.Wqkv = _init_w_multi(L, M, d, 3 * d, base_seed + 10)
        self.bqkv = _init_b_multi(E, 3 * d)
        self.Wo = _init_w_multi(L, M, d, d, base_seed + 11)
        self.bo = _init_b_multi(E, d)
        self.g2 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.b2 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.Wfc1 = _init_w_multi(L, M, d, 2 * d, base_seed + 12)
        self.bfc1 = _init_b_multi(E, 2 * d)
        self.Wfc2 = _init_w_multi(L, M, 2 * d, d, base_seed + 13)
        self.bfc2 = _init_b_multi(E, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        E, B, S, d = x.shape
        xf = _batched_ln(x.reshape(E, B * S, d), self.g1, self.b1)
        qkv = (torch.bmm(xf, self.Wqkv) + self.bqkv).view(E * B, S, 3, self.nh, self.dh)
        att = F.scaled_dot_product_attention(
            qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2), is_causal=True
        ).transpose(1, 2).reshape(E, B * S, d)
        x = x + (torch.bmm(att, self.Wo) + self.bo).view(E, B, S, d)
        xm = _batched_ln(x.reshape(E, B * S, d), self.g2, self.b2)
        m = F.silu(torch.bmm(xm, self.Wfc1) + self.bfc1)
        return x + (torch.bmm(m, self.Wfc2) + self.bfc2).view(E, B, S, d)


class MultiBatchedTransformer(nn.Module):
    def __init__(self, L: int, M: int, W_out: int, d: int, max_ctx: int, n_layers: int = 2, base_seed: int = 101):
        super().__init__()
        E = L * M; self.E = E; self.d = d; self.W_out = W_out
        V_tok = W_out + 2
        nh = 4 if (d % 4 == 0 and d >= 16) else 2
        self.emb_tok = _init_w_multi(L, M, V_tok, d, base_seed + 1, scale=0.2 * math.sqrt(V_tok))
        self.emb_nw = _init_w_multi(L, M, 3, d, base_seed + 2, scale=0.2 * math.sqrt(3))
        self.pos = nn.Parameter(_init_w_multi(L, M, max_ctx, d, base_seed + 3, scale=0.05 * math.sqrt(max_ctx)).detach()[:, None, :, :].clone())
        self.blks = nn.ModuleList([_TFBlockMulti(L, M, d, nh, base_seed + 50 * k) for k in range(n_layers)])
        self.gn = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bn = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.W_head = _init_w_multi(L, M, d, W_out + 2, base_seed + 5)
        self.b_head = _init_b_multi(E, W_out + 2)

    def forward(self, tok: torch.Tensor, nw_prev: torch.Tensor, h0=None):
        E, B, S = tok.shape; d = self.d
        x = _embed_factorized(self.emb_tok, self.emb_nw, tok, nw_prev) + self.pos[:, :, :S, :]
        for blk in self.blks:
            x = blk(x)
        xf = _batched_ln(x.reshape(E, B * S, d), self.gn, self.bn)
        logits = (torch.bmm(xf, self.W_head) + self.b_head).view(E, B, S, self.W_out + 2)
        return logits, None


# ----------------------------------------------------------------------
# Per-member vector-LR AdamW & Newton-Schulz Muon (cheap spectral 2nd-order!)
# ----------------------------------------------------------------------
def _newton_schulz5(G: torch.Tensor) -> torch.Tensor:
    """5-step batched Newton-Schulz polar orthogonalization on (E, r, c) -> (G G')^{-1/2} G."""
    trans = G.shape[-2] > G.shape[-1]
    X = G.transpose(-1, -2) if trans else G
    X = X / (X.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-7))
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X.transpose(-1, -2) if trans else X


class MultiMemberOptimizer:
    """Supports per-member learning rates (for multi-LR Bayes ensembles!) + AdamW or Muon (2nd-order NS5)."""

    def __init__(self, named_params, lr_vec: torch.Tensor, wd: float, opt_kind: str = "adamw"):
        # lr_vec: (E,) per-model base learning rate
        self.params = list(named_params)
        self.lr_vec = lr_vec
        self.wd = wd
        self.opt_kind = opt_kind
        self.step_num = 0
        self.m1 = [torch.zeros_like(p) for _, p in self.params]
        self.m2 = [torch.zeros_like(p) for _, p in self.params]
        # Apply Muon orthogonalization to 2-D matrix params (E, r, c) excluding embeddings & 1-D biases/LN
        self.is_muon = [
            (opt_kind == "muon") and (p.ndim == 3) and (p.shape[1] >= 4) and (p.shape[2] >= 4) and ("emb" not in n) and ("pos" not in n)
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
            # Per-model gradient norm clip to 1.0 (keeps each life & member strictly independent!)
            lr_p = (self.lr_vec * lr_scale).view((-1,) + (1,) * (p.ndim - 1))
            if self.is_muon[idx]:
                # Muon: Nesterov momentum + 5-step Newton-Schulz polar factor, scaled by sqrt(max(1, r/c))
                buf = self.m1[idx]
                buf.mul_(0.9).add_(g)
                u = g + 0.9 * buf
                orth = _newton_schulz5(u)
                r, c = p.shape[1], p.shape[2]
                sc = math.sqrt(max(1.0, r / float(c))) * 0.25  # standard Muon RMS-to-AdamW step match
                p.mul_(1.0 - lr_p * self.wd).add_(orth * (-lr_p * sc))
            else:
                m1 = self.m1[idx]; m2 = self.m2[idx]
                m1.mul_(0.9).add_(g, alpha=0.1)
                m2.mul_(0.999).addcmul_(g, g, value=0.001)
                step_dir = (m1 / bc1) / ((m2 / bc2).sqrt() + 1e-8)
                p.mul_(1.0 - lr_p * self.wd).add_(step_dir * (-lr_p))


def _detach_h(h):
    if h is None:
        return None
    return (h[0].detach(), h[1].detach()) if isinstance(h, tuple) else h.detach()


def run_one_config(
    rival: str, body: str, seed: int, M: int, d: int, opt_kind: str, lr: float, t_half: float, lr_spread: float,
    wd: float, chunk_u: int, batch_b: int, seq_len: int, n_layers: int = 1, use_compile: bool = True, tag: str = "",
    diag_rows: bool = False,
):
    W_out = body_vocab(body)
    path = f"/var/tmp/oab/neon/stream_{body}_s{seed}.bin"
    L, T, a_np, w_np, nw_np, tl_np = load_stream_bin(path)
    E = L * M

    # Exact causal factorized inputs: (tok_in[:, t], nw_in[:, t]) depend ONLY on rows < t!
    tok_prev = np.where(a_np == 1, w_np, W_out)
    tok_in_np = np.empty((L, T), dtype=np.int64); tok_in_np[:, 0] = W_out + 1; tok_in_np[:, 1:] = tok_prev[:, :-1]
    nw_in_np = np.empty((L, T), dtype=np.int64); nw_in_np[:, 0] = 2; nw_in_np[:, 1:] = nw_np[:, :-1]

    tok_l = torch.as_tensor(tok_in_np, device=DEV, dtype=torch.long)
    nw_in_l = torch.as_tensor(nw_in_np, device=DEV, dtype=torch.long)
    a_l = torch.as_tensor(a_np, device=DEV, dtype=torch.long)
    w_l = torch.as_tensor(w_np, device=DEV, dtype=torch.long)
    nw_l = torch.as_tensor(nw_np, device=DEV, dtype=F32)
    tl_l = torch.as_tensor(tl_np, device=DEV, dtype=F64)

    # Expand across M ensemble members: (L, T) -> (L*M, T)
    tok_e = tok_l[:, None].expand(L, M, T).reshape(E, T)
    nw_in_e = nw_in_l[:, None].expand(L, M, T).reshape(E, T)
    a_e = a_l[:, None].expand(L, M, T).reshape(E, T)
    w_e = w_l[:, None].expand(L, M, T).reshape(E, T)
    nw_e = nw_l[:, None].expand(L, M, T).reshape(E, T)

    if rival == "gru":
        model = MultiBatchedGRU(L, M, W_out, d, base_seed=101)
    elif rival == "lstm":
        model = MultiBatchedLSTM(L, M, W_out, d, base_seed=101)
    elif rival == "tf":
        model = MultiBatchedTransformer(L, M, W_out, d, max_ctx=seq_len, n_layers=n_layers, base_seed=101)
    else:
        raise ValueError(rival)

    # Per-member geometric LR ladder if lr_spread > 1 (same for all L lives!)
    if M == 1 or lr_spread <= 1.0 + 1e-6:
        lr_m = torch.full((M,), lr, device=DEV, dtype=F32)
    else:
        exps = torch.linspace(-1.0, 1.0, M, device=DEV, dtype=F32)
        lr_m = lr * (lr_spread ** exps)
    lr_vec = lr_m[None].expand(L, M).reshape(E)
    optim = MultiMemberOptimizer(model.named_parameters(), lr_vec, wd, opt_kind=opt_kind)

    def _forward_loss(tok_b, nwi_b, a_b, w_b, nw_b, mask_b):
        logits, _ = model(tok_b, nwi_b, None)
        lw = logits[..., :W_out]
        lnw = logits[..., W_out:W_out + 2].gather(-1, a_b[..., None])[..., 0]
        logp_w = F.log_softmax(lw, dim=-1).gather(-1, w_b[..., None])[..., 0]
        nll = (-logp_w * a_b.to(F32) + F.binary_cross_entropy_with_logits(lnw, nw_b, reduction="none")) * mask_b
        return (nll.sum(dim=(1, 2)) / mask_b.sum(dim=(1, 2)).clamp(min=1.0)).sum()

    fwd_loss_fn = torch.compile(_forward_loss, mode="default") if (use_compile and rival == "tf") else _forward_loss
    eval_tf_fn = torch.compile(lambda tk, nwi: model(tk, nwi, None)[0], mode="default") if (use_compile and rival == "tf") else None

    # Pre-padded views for static-shape replay slicing
    pad_len = seq_len
    tok_pad = torch.cat([torch.full((E, pad_len), W_out + 1, device=DEV, dtype=torch.long), tok_e], dim=1)
    nwi_pad = torch.cat([torch.full((E, pad_len), 2, device=DEV, dtype=torch.long), nw_in_e], dim=1)
    a_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=torch.long), a_e], dim=1)
    w_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=torch.long), w_e], dim=1)
    nw_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=F32), nw_e], dim=1)
    valid_pad = torch.cat([torch.zeros(pad_len, device=DEV, dtype=F32), torch.ones(T, device=DEV, dtype=F32)], dim=0)
    ar_s = torch.arange(seq_len, device=DEV)

    if use_compile and rival == "tf":
        with torch.no_grad():
            _ = eval_tf_fn(tok_pad[:, :seq_len][:, None, :], nwi_pad[:, :seq_len][:, None, :])
        torch.cuda.synchronize()

    rng_g = torch.Generator(device=DEV).manual_seed(12345 + seed)
    # Exact sequential Bayes log-weights per (life, member)
    lw_mix = torch.zeros(L, M, device=DEV, dtype=F64)
    cum_bits = torch.zeros(L, device=DEV, dtype=F64)
    cum_nw_bits_net = torch.zeros(L, device=DEV, dtype=F64)
    cum_nw_bits_true = torch.zeros(L, device=DEV, dtype=F64)
    cum_nw_bits_beta = torch.zeros(L, device=DEV, dtype=F64)
    # Separate Jeffreys Beta(1/2,1/2) measurement ONLY (NOT used by the net!)
    b_n1 = torch.zeros(L, 2, device=DEV, dtype=F64); b_nk = torch.zeros(L, 2, device=DEV, dtype=F64)
    row_bits_all = np.zeros((L, T), dtype=np.float32) if diag_rows else None
    row_nw_bits_all = np.zeros((L, T), dtype=np.float32) if diag_rows else None

    marks = (1000, 3000, 10000, 30000)
    bits_at = {}
    h_cur = None
    refresh_len = seq_len

    t0_wall = time.perf_counter()
    pos = 0
    while pos < T:
        # Fast early update cadence (U=4 for t<512) -> eliminates early cold-start lag!
        u_now = min(chunk_u, 4) if pos < 512 else chunk_u
        nxt = min(T, pos + u_now)
        for mk in marks:
            if pos < mk < nxt:
                nxt = mk
                break
        clen = nxt - pos

        # --- 1. STRICTLY PRE-UPDATE CAUSAL SCORING + SEQUENTIAL BAYES MIXTURE ---
        with torch.no_grad():
            if rival == "tf":
                win_tok = tok_pad[:, pad_len + nxt - seq_len : pad_len + nxt][:, None, :]
                win_nwi = nwi_pad[:, pad_len + nxt - seq_len : pad_len + nxt][:, None, :]
                logits_all = eval_tf_fn(win_tok, win_nwi)[:, 0, -clen:, :]
            else:
                logits_all, h_cur = model(tok_e[:, pos:nxt][:, None, :], nw_in_e[:, pos:nxt][:, None, :], h_cur)
                logits_all = logits_all[:, 0, :, :]

            lw_log = logits_all[..., :W_out].to(F64).view(L, M, clen, W_out)
            lnw_all = logits_all[..., W_out:W_out + 2].to(F64).view(L, M, clen, 2)
            a_c = a_l[:, None, pos:nxt].expand(L, M, clen)
            w_c = w_l[:, None, pos:nxt].expand(L, M, clen)
            nw_c = nw_l[:, None, pos:nxt].to(F64).expand(L, M, clen)

            lp_w = F.log_softmax(lw_log, dim=-1).gather(-1, w_c[..., None])[..., 0] * a_c.to(F64)
            lnw = lnw_all.gather(-1, a_c[..., None])[..., 0]
            lp_nw = -F.softplus(-lnw) * nw_c - F.softplus(lnw) * (1.0 - nw_c)
            lp_tot = lp_w + lp_nw                                      # (L, M, clen)

            # Exact row-by-row sequential Bayes mixture across M members (identical to belief_bounded_v1!)
            if diag_rows:
                # Track exact per-row mixture log-prob for row-level loss attribution
                lp_row_mix = torch.empty((L, clen), device=DEV, dtype=F64)
                lp_nw_row_mix = torch.empty((L, clen), device=DEV, dtype=F64)
                for k in range(clen):
                    zk0 = torch.logsumexp(lw_mix, dim=1)
                    wk = torch.softmax(lw_mix, dim=1)
                    lp_nw_row_mix[:, k] = torch.logsumexp(torch.log(wk.clamp(min=1e-300)) + lp_nw[:, :, k], dim=1)
                    lw_mix = lw_mix + lp_tot[:, :, k]
                    lp_row_mix[:, k] = torch.logsumexp(lw_mix, dim=1) - zk0
                lp_chunk_mix = lp_row_mix.sum(dim=1)
                lp_nw_mix = lp_nw_row_mix
                row_bits_all[:, pos:nxt] = ((tl_l[:, pos:nxt] - lp_row_mix) / LN2).cpu().numpy()
                rep_c = torch.where(a_l[:, pos:nxt] == 1, 0.03, 0.02).to(F64)
                tl_nw_c = torch.log(torch.where(nw_l[:, pos:nxt] > 0.5, rep_c, 1.0 - rep_c))
                row_nw_bits_all[:, pos:nxt] = ((tl_nw_c - lp_nw_row_mix) / LN2).cpu().numpy()
            else:
                z0 = torch.logsumexp(lw_mix, dim=1)                    # (L,)
                w_pre = torch.softmax(lw_mix, dim=1)                   # (L, M)
                lp_nw_mix = torch.logsumexp(torch.log(w_pre.clamp(min=1e-300))[:, :, None] + lp_nw, dim=1)
                lw_mix = lw_mix + lp_tot.sum(dim=2)
                z1 = torch.logsumexp(lw_mix, dim=1)                    # (L,)
                lp_chunk_mix = z1 - z0                                 # exact sum of pre-row mixture log-probs!
            cum_bits += (tl_l[:, pos:nxt].sum(dim=1) - lp_chunk_mix) / LN2

            # Measure nw-only bits (exact against true REP={0.02, 0.03}) and gap vs Beta(1/2,1/2)
            a_raw = a_l[:, pos:nxt]; nw_raw = nw_l[:, pos:nxt].to(F64)
            rep_c = torch.where(a_raw == 1, 0.03, 0.02).to(F64)
            tl_nw_c = torch.log(torch.where(nw_raw > 0.5, rep_c, 1.0 - rep_c))
            cum_nw_bits_true += -tl_nw_c.sum(dim=1) / LN2
            for k in range(clen):
                ak = a_raw[:, k]; nwk = nw_raw[:, k]
                idx_l = torch.arange(L, device=DEV)
                p_beta = torch.where(nwk > 0.5, b_nk[idx_l, ak] + 0.5, b_n1[idx_l, ak] - b_nk[idx_l, ak] + 0.5) / (b_n1[idx_l, ak] + 1.0)
                cum_nw_bits_beta += -torch.log(p_beta) / LN2
                cum_nw_bits_net += -lp_nw_mix[:, k] / LN2
                b_n1[idx_l, ak] += 1.0; b_nk[idx_l, ak] += nwk

        if nxt in marks:
            bits_at[nxt] = cum_bits.cpu().numpy().copy()

        # --- 2. LEARN FROM ALL PAST ROWS [0, nxt) WITH WARM-DECAYING STEP SIZE ---
        if nxt <= 1:
            ends = torch.ones(batch_b, device=DEV, dtype=torch.long)
        else:
            ends = torch.randint(1, nxt + 1, (batch_b,), device=DEV, generator=rng_g)
            ends[0] = nxt
        starts = pad_len + ends - seq_len
        idx = starts[:, None] + ar_s[None, :]
        mask_b = valid_pad[idx][None].expand(E, batch_b, seq_len)

        model.zero_grad(set_to_none=True)
        loss = fwd_loss_fn(tok_pad[:, idx], nwi_pad[:, idx], a_pad[:, idx], w_pad[:, idx], nw_pad[:, idx], mask_b)
        loss.backward()
        # Independent per-model gradient clipping (keeps every life & member 100% decoupled!)
        with torch.no_grad():
            sq_per_e = torch.zeros(E, device=DEV, dtype=F32)
            for p in model.parameters():
                if p.grad is not None:
                    sq_per_e += p.grad.pow(2).flatten(1).sum(dim=1)
            inv_n = (1.0 / sq_per_e.sqrt().clamp(min=1.0))
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(inv_n.view((-1,) + (1,) * (p.ndim - 1)))
        lr_scale = 1.0 / math.sqrt(1.0 + nxt / t_half) if t_half > 0 else 1.0
        optim.step(lr_scale=lr_scale)

        # --- 3. REFRESH RECURRENT HIDDEN STATE ---
        if rival != "tf":
            with torch.no_grad():
                r_s = max(0, nxt - refresh_len)
                _, h_cur = model(tok_e[:, r_s:nxt][:, None, :], nw_in_e[:, r_s:nxt][:, None, :], None)
                h_cur = _detach_h(h_cur)

        pos = nxt

    torch.cuda.synchronize()
    elap = time.perf_counter() - t0_wall
    us_row = 1e6 * elap / (L * T)
    nw_bits_l = (cum_nw_bits_net - cum_nw_bits_true).cpu().numpy()
    tot_bits_l = bits_at[30000]
    w_bits_l = tot_bits_l - nw_bits_l
    nw_gap = float((cum_nw_bits_net - cum_nw_bits_beta).mean().item())
    parts = []
    for mk in marks:
        arr = bits_at[mk]
        parts.append(f"{mk//1000}k:{arr.mean():.1f}/{np.median(arr):.1f}/{arr.max():.1f}")
    lives_str = " ".join(f"{v:.2f}" for v in tot_bits_l)
    print(
        f"[{rival:4s}v2 {body:6s} s={seed} M={M} d={d:2d} {opt_kind:5s} lr={lr:.0e} th={int(t_half):4d} sp={lr_spread:.1f} wd={wd:.0e} U={chunk_u:2d} B={batch_b:2d} S={seq_len:3d}{tag}] "
        f"{elap:5.1f}s ({us_row:6.1f} us/row, w={w_bits_l.mean():.1f} nw={nw_bits_l.mean():.1f} gap={nw_gap:+.1f}) | "
        + " ".join(parts) + f" | lives: {lives_str}",
        flush=True,
    )
    if diag_rows:
        # Row-level attribution of loss (averaged over L lives)
        rep_all = np.where(a_np == 1, 0.03, 0.02)
        tl_nw_all = np.log(np.where(nw_np == 1, rep_all, 1.0 - rep_all))
        tl_w_all = tl_np - tl_nw_all
        rw_bits = row_bits_all - row_nw_bits_all
        age = np.zeros((L, T), dtype=np.int32)
        for l in range(L):
            ag = 999
            for t in range(T):
                age[l, t] = ag
                ag = 0 if nw_np[l, t] == 1 else ag + 1
        late = np.arange(T)[None, :] >= 10000
        m_a1 = (a_np == 1) & late
        b_early = row_bits_all[:, :3000].sum(axis=1).mean()
        b_mid = row_bits_all[:, 3000:10000].sum(axis=1).mean()
        b_late = row_bits_all[:, 10000:].sum(axis=1).mean()
        b_nw_tot = row_nw_bits_all.sum(axis=1).mean()
        b_w_tot = rw_bits.sum(axis=1).mean()
        # Late word bits by age since last nw=1 (bits/life and mean bits/row)
        age_str = []
        for lo, hi, lbl in ((0, 2, "0-2"), (3, 10, "3-10"), (11, 30, "11-30"), (31, 999999, "31+")):
            mk = m_a1 & (age >= lo) & (age <= hi)
            cnt = mk.sum() / L
            s = rw_bits[mk].sum() / L
            age_str.append(f"age{lbl}:{s:.0f}b({s/max(cnt,1e-9):.3f}/r)")
        # Late word bits by true word predictability (tl_w > -1.0 sharp vs <= -1.0 flat)
        mk_hi = m_a1 & (tl_w_all > -1.0); mk_lo = m_a1 & (tl_w_all <= -1.0)
        s_hi = rw_bits[mk_hi].sum() / L; r_hi = s_hi / max(mk_hi.sum() / L, 1e-9)
        s_lo = rw_bits[mk_lo].sum() / L; r_lo = s_lo / max(mk_lo.sum() / L, 1e-9)
        print(
            f"  [DIAG {rival} {body} s={seed}] word={b_w_tot:.1f} nw={b_nw_tot:.1f} | "
            f"0-3k:{b_early:.0f} 3-10k:{b_mid:.0f} 10-30k:{b_late:.0f} | "
            f"late_a1 {' '.join(age_str)} | sharp(p>.37):{s_hi:.0f}b({r_hi:.3f}/r) flat:{s_lo:.0f}b({r_lo:.3f}/r)",
            flush=True,
        )
    return float(bits_at[30000].mean()), elap


def run_one_config_trace(
    rival: str, body: str, seed: int, M: int, d: int, opt_kind: str, lr: float, t_half: float, lr_spread: float,
    wd: float, chunk_u: int, batch_b: int, seq_len: int, n_layers: int = 1, use_compile: bool = True, tag: str = "",
):
    """Exact same runner as run_one_config, also returning per-row exact mixture log-probs (total & nw) for exact Bayes portfolio combination."""
    W_out = body_vocab(body)
    path = f"/var/tmp/oab/neon/stream_{body}_s{seed}.bin"
    L, T, a_np, w_np, nw_np, tl_np = load_stream_bin(path)
    E = L * M

    tok_prev = np.where(a_np == 1, w_np, W_out)
    tok_in_np = np.empty((L, T), dtype=np.int64); tok_in_np[:, 0] = W_out + 1; tok_in_np[:, 1:] = tok_prev[:, :-1]
    nw_in_np = np.empty((L, T), dtype=np.int64); nw_in_np[:, 0] = 2; nw_in_np[:, 1:] = nw_np[:, :-1]

    tok_l = torch.as_tensor(tok_in_np, device=DEV, dtype=torch.long)
    nw_in_l = torch.as_tensor(nw_in_np, device=DEV, dtype=torch.long)
    a_l = torch.as_tensor(a_np, device=DEV, dtype=torch.long)
    w_l = torch.as_tensor(w_np, device=DEV, dtype=torch.long)
    nw_l = torch.as_tensor(nw_np, device=DEV, dtype=F32)
    tl_l = torch.as_tensor(tl_np, device=DEV, dtype=F64)

    tok_e = tok_l[:, None].expand(L, M, T).reshape(E, T)
    nw_in_e = nw_in_l[:, None].expand(L, M, T).reshape(E, T)
    a_e = a_l[:, None].expand(L, M, T).reshape(E, T)
    w_e = w_l[:, None].expand(L, M, T).reshape(E, T)
    nw_e = nw_l[:, None].expand(L, M, T).reshape(E, T)

    if rival == "gru":
        model = MultiBatchedGRU(L, M, W_out, d, base_seed=101)
    elif rival == "lstm":
        model = MultiBatchedLSTM(L, M, W_out, d, base_seed=101)
    elif rival == "tf":
        model = MultiBatchedTransformer(L, M, W_out, d, max_ctx=seq_len, n_layers=n_layers, base_seed=101)
    else:
        raise ValueError(rival)

    if M == 1 or lr_spread <= 1.0 + 1e-6:
        lr_m = torch.full((M,), lr, device=DEV, dtype=F32)
    else:
        exps = torch.linspace(-1.0, 1.0, M, device=DEV, dtype=F32)
        lr_m = lr * (lr_spread ** exps)
    lr_vec = lr_m[None].expand(L, M).reshape(E)
    optim = MultiMemberOptimizer(model.named_parameters(), lr_vec, wd, opt_kind=opt_kind)

    def _forward_loss(tok_b, nwi_b, a_b, w_b, nw_b, mask_b):
        logits, _ = model(tok_b, nwi_b, None)
        lw = logits[..., :W_out]
        lnw = logits[..., W_out:W_out + 2].gather(-1, a_b[..., None])[..., 0]
        logp_w = F.log_softmax(lw, dim=-1).gather(-1, w_b[..., None])[..., 0]
        nll = (-logp_w * a_b.to(F32) + F.binary_cross_entropy_with_logits(lnw, nw_b, reduction="none")) * mask_b
        return (nll.sum(dim=(1, 2)) / mask_b.sum(dim=(1, 2)).clamp(min=1.0)).sum()

    fwd_loss_fn = torch.compile(_forward_loss, mode="default") if (use_compile and rival == "tf") else _forward_loss
    eval_tf_fn = torch.compile(lambda tk, nwi: model(tk, nwi, None)[0], mode="default") if (use_compile and rival == "tf") else None

    pad_len = seq_len
    tok_pad = torch.cat([torch.full((E, pad_len), W_out + 1, device=DEV, dtype=torch.long), tok_e], dim=1)
    nwi_pad = torch.cat([torch.full((E, pad_len), 2, device=DEV, dtype=torch.long), nw_in_e], dim=1)
    a_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=torch.long), a_e], dim=1)
    w_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=torch.long), w_e], dim=1)
    nw_pad = torch.cat([torch.zeros((E, pad_len), device=DEV, dtype=F32), nw_e], dim=1)
    valid_pad = torch.cat([torch.zeros(pad_len, device=DEV, dtype=F32), torch.ones(T, device=DEV, dtype=F32)], dim=0)
    ar_s = torch.arange(seq_len, device=DEV)

    if use_compile and rival == "tf":
        with torch.no_grad():
            _ = eval_tf_fn(tok_pad[:, :seq_len][:, None, :], nwi_pad[:, :seq_len][:, None, :])
        torch.cuda.synchronize()

    rng_g = torch.Generator(device=DEV).manual_seed(12345 + seed)
    lw_mix = torch.zeros(L, M, device=DEV, dtype=F64)
    lp_tot_trace = np.zeros((L, T), dtype=np.float64)
    lp_nw_trace = np.zeros((L, T), dtype=np.float64)
    marks = (1000, 3000, 10000, 30000)
    h_cur = None
    refresh_len = seq_len

    t0_wall = time.perf_counter()
    pos = 0
    while pos < T:
        u_now = min(chunk_u, 4) if pos < 512 else chunk_u
        nxt = min(T, pos + u_now)
        for mk in marks:
            if pos < mk < nxt:
                nxt = mk
                break
        clen = nxt - pos

        with torch.no_grad():
            if rival == "tf":
                win_tok = tok_pad[:, pad_len + nxt - seq_len : pad_len + nxt][:, None, :]
                win_nwi = nwi_pad[:, pad_len + nxt - seq_len : pad_len + nxt][:, None, :]
                logits_all = eval_tf_fn(win_tok, win_nwi)[:, 0, -clen:, :]
            else:
                logits_all, h_cur = model(tok_e[:, pos:nxt][:, None, :], nw_in_e[:, pos:nxt][:, None, :], h_cur)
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

        if nxt <= 1:
            ends = torch.ones(batch_b, device=DEV, dtype=torch.long)
        else:
            ends = torch.randint(1, nxt + 1, (batch_b,), device=DEV, generator=rng_g)
            ends[0] = nxt
        starts = pad_len + ends - seq_len
        idx = starts[:, None] + ar_s[None, :]
        mask_b = valid_pad[idx][None].expand(E, batch_b, seq_len)

        model.zero_grad(set_to_none=True)
        loss = fwd_loss_fn(tok_pad[:, idx], nwi_pad[:, idx], a_pad[:, idx], w_pad[:, idx], nw_pad[:, idx], mask_b)
        loss.backward()
        with torch.no_grad():
            sq_per_e = torch.zeros(E, device=DEV, dtype=F32)
            for p in model.parameters():
                if p.grad is not None:
                    sq_per_e += p.grad.pow(2).flatten(1).sum(dim=1)
            inv_n = (1.0 / sq_per_e.sqrt().clamp(min=1.0))
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(inv_n.view((-1,) + (1,) * (p.ndim - 1)))
        lr_scale = 1.0 / math.sqrt(1.0 + nxt / t_half) if t_half > 0 else 1.0
        optim.step(lr_scale=lr_scale)

        if rival != "tf":
            with torch.no_grad():
                r_s = max(0, nxt - refresh_len)
                _, h_cur = model(tok_e[:, r_s:nxt][:, None, :], nw_in_e[:, r_s:nxt][:, None, :], None)
                h_cur = _detach_h(h_cur)

        pos = nxt

    torch.cuda.synchronize()
    elap = time.perf_counter() - t0_wall
    rep_all = np.where(a_np == 1, 0.03, 0.02)
    tl_nw = np.log(np.where(nw_np == 1, rep_all, 1.0 - rep_all))
    row_tot_b = (tl_np - lp_tot_trace) / LN2
    row_nw_b = (tl_nw - lp_nw_trace) / LN2
    cum_b = np.cumsum(row_tot_b, axis=1)
    if body in ("blind1", "blind2"):
        nw_tag = f"nw_nll={(-lp_nw_trace / LN2).sum(1).mean():.1f}"
    else:
        w_fin = (row_tot_b - row_nw_b).sum(axis=1).mean()
        nw_fin = row_nw_b.sum(axis=1).mean()
        nw_tag = f"w={w_fin:.1f} nw={nw_fin:.1f}"
    parts = [f"{mk//1000}k:{cum_b[:, mk-1].mean():.1f}/{np.median(cum_b[:, mk-1]):.1f}/{cum_b[:, mk-1].max():.1f}" for mk in marks]
    print(
        f"  [{rival:4s} {body:6s} s={seed} M={M} d={d:2d} {opt_kind:5s} lr={lr:.0e} sp={lr_spread:.1f} S={seq_len:3d}{tag}] "
        f"{elap:5.1f}s ({1e6*elap/(L*T):5.1f} us/r, {nw_tag}) | " + " ".join(parts),
        flush=True,
    )
    return lp_tot_trace, lp_nw_trace, elap, (a_np, nw_np, tl_np)


def get_universal_portfolio(rival: str):
    """ONE fixed Bayes-weighed portfolio per rival across ALL 5 bodies (zero per-problem config picking!)."""
    if rival in ("gru", "lstm"):
        return [
            (8, 32, "adamw", 1.0e-2, 2000, 2.0, 3e-2, 16, 12, 64, 1),  # P0: fast discrete regime
            (8, 32, "adamw", 3.0e-3, 3000, 2.5, 3e-2, 16, 16, 64, 1),  # P1: steady continuous regime
            (8, 48, "adamw", 5.0e-3, 3000, 2.5, 5e-2, 16, 16, 64, 1),  # P2: wider d=48 (wide8/hybrid)
            (8, 32, "muon",  8.0e-3, 2500, 2.5, 3e-2, 16, 12, 64, 1),  # P3: 2nd-order Muon NS5
        ]
    elif rival == "tf":
        return [
            (8, 16, "adamw", 3.0e-3, 3000, 2.5, 3e-2, 16, 12, 128, 2), # P0: small d=16, long ctx S=128
            (8, 32, "muon",  1.0e-2, 2000, 2.0, 5e-2, 16, 12,  64, 2), # P1: Muon fast S=64
            (8, 32, "muon",  5.0e-3, 3000, 2.5, 3e-2, 16, 16,  64, 2), # P2: Muon steady S=64
        ]
    raise ValueError(rival)


def run_portfolio(rival: str, body: str, seed: int, use_compile: bool = True, diag_rows: bool = True):
    cfgs = get_universal_portfolio(rival)
    K = len(cfgs)
    traces_tot, traces_nw = [], []
    tot_elap = 0.0
    meta = None
    for i, (M, d, op, lr, th, sp, wd, U, B, S, nl) in enumerate(cfgs):
        lt, lnw, el, meta = run_one_config_trace(rival, body, seed, M, d, op, lr, th, sp, wd, U, B, S, n_layers=nl, use_compile=use_compile, tag=f" P{i}")
        traces_tot.append(lt); traces_nw.append(lnw); tot_elap += el
    a_np, nw_np, tl_np = meta
    L, T = a_np.shape
    lt_arr = np.stack(traces_tot, axis=0)   # (K, L, T)
    lnw_arr = np.stack(traces_nw, axis=0)   # (K, L, T)
    # Exact causal sequential Bayes mixture across the K portfolio configs (identical to M=8*K single mixture!)
    cum_lp = np.cumsum(lt_arr, axis=2)      # (K, L, T)
    cum_lp_prev = np.concatenate([np.zeros((K, L, 1), dtype=np.float64), cum_lp[:, :, :-1]], axis=2)
    # Posterior weights before row t: w_c(l, t) = softmax_c(cum_lp_prev[:, l, t])
    mx_p = cum_lp_prev.max(axis=0, keepdims=True)
    w_pre = np.exp(cum_lp_prev - mx_p); w_pre /= w_pre.sum(axis=0, keepdims=True)
    # Exact per-row total mixture log-prob: logsumexp(cum_lp) - logsumexp(cum_lp_prev)
    def lse0(x):
        m = x.max(axis=0)
        return m + np.log(np.exp(x - m[None]).sum(axis=0))
    lp_mix_tot = lse0(cum_lp) - lse0(cum_lp_prev)  # (L, T)
    # Exact per-row nw mixture log-prob: log(sum_c w_pre_c * exp(lnw_c))
    log_w = np.log(np.maximum(w_pre, 1e-300))
    lp_mix_nw = lse0(log_w + lnw_arr)              # (L, T)

    rep_all = np.where(a_np == 1, 0.03, 0.02)
    tl_nw = np.log(np.where(nw_np == 1, rep_all, 1.0 - rep_all))
    tl_w = tl_np - tl_nw
    row_tot_b = (tl_np - lp_mix_tot) / LN2
    row_nw_b = (tl_nw - lp_mix_nw) / LN2
    row_w_b = row_tot_b - row_nw_b
    cum_b = np.cumsum(row_tot_b, axis=1)
    marks = (1000, 3000, 10000, 30000)
    parts = [f"{mk//1000}k:{cum_b[:, mk-1].mean():.1f}/{np.median(cum_b[:, mk-1]):.1f}/{cum_b[:, mk-1].max():.1f}" for mk in marks]
    lives_str = " ".join(f"{v:.2f}" for v in cum_b[:, -1])
    w_fin = w_pre[:, :, -1].mean(axis=1)
    w_str = " ".join(f"{v:.2f}" for v in w_fin)
    if body in ("blind1", "blind2"):
        nw_tag = f"nw_nll={(-lp_mix_nw / LN2).sum(1).mean():.1f}"
    else:
        nw_tag = f"w={row_w_b.sum(1).mean():.1f} nw={row_nw_b.sum(1).mean():.1f}"
    print(
        f"[BAYES-{rival:4s} {body:6s} s={seed} K={K}x8] {tot_elap:5.1f}s ({1e6*tot_elap/(L*T):5.1f} us/r, {nw_tag}) | "
        + " ".join(parts) + f" | wP: {w_str} | lives: {lives_str}",
        flush=True,
    )
    if diag_rows:
        age = np.zeros((L, T), dtype=np.int32)
        for l in range(L):
            ag = 999
            for t in range(T):
                age[l, t] = ag
                ag = 0 if nw_np[l, t] == 1 else ag + 1
        late = np.arange(T)[None, :] >= 10000
        m_a1 = (a_np == 1) & late
        b_e = row_tot_b[:, :3000].sum(1).mean(); b_m = row_tot_b[:, 3000:10000].sum(1).mean(); b_l = row_tot_b[:, 10000:].sum(1).mean()
        age_str = []
        for lo, hi, lbl in ((0, 2, "0-2"), (3, 10, "3-10"), (11, 30, "11-30"), (31, 999999, "31+")):
            mk = m_a1 & (age >= lo) & (age <= hi)
            cnt = mk.sum() / L; s = row_w_b[mk].sum() / L
            age_str.append(f"age{lbl}:{s:.0f}b({s/max(cnt,1e-9):.3f}/r)")
        mk_hi = m_a1 & (tl_w > -1.0); mk_lo = m_a1 & (tl_w <= -1.0)
        s_hi = row_w_b[mk_hi].sum() / L; r_hi = s_hi / max(mk_hi.sum() / L, 1e-9)
        s_lo = row_w_b[mk_lo].sum() / L; r_lo = s_lo / max(mk_lo.sum() / L, 1e-9)
        print(
            f"  [DIAG BAYES-{rival} {body} s={seed}] word={row_w_b.sum(1).mean():.1f} nw={row_nw_b.sum(1).mean():.1f} | "
            f"0-3k:{b_e:.0f} 3-10k:{b_m:.0f} 10-30k:{b_l:.0f} | "
            f"late_a1 {' '.join(age_str)} | sharp(p>.37):{s_hi:.0f}b({r_hi:.3f}/r) flat:{s_lo:.0f}b({r_lo:.3f}/r)",
            flush=True,
        )


def get_tuning_grid_v2(rival: str):
    """10 strong configs for GRU/LSTM, 8 for TF on seed 4 (M=8 Bayes mix, warm decay, lr_spread, AdamW vs Muon)."""
    if rival in ("gru", "lstm"):
        # (M, d, opt, lr, t_half, lr_spread, wd, U, B, S, n_layers)
        return [
            (8, 32, "adamw", 1.0e-2, 2000, 1.0, 3e-2, 16, 12, 64, 1),  # cfg0: M=8 warm-decay AdamW
            (8, 32, "adamw", 1.0e-2, 2000, 2.0, 3e-2, 16, 12, 64, 1),  # cfg1: M=8 multi-LR [5e-3..2e-2] + warm decay
            (8, 32, "adamw", 1.5e-2, 1000, 2.0, 5e-2, 16, 16, 64, 1),  # cfg2: faster early + tighter decay + B=16
            (8, 32, "adamw", 5.0e-3, 3000, 2.0, 5e-2, 16, 16, 64, 1),  # cfg3: mid-LR [2.5e-3..1e-2] + B=16
            (8, 32, "adamw", 2.5e-3, 4000, 2.5, 3e-2, 16, 16, 64, 1),  # cfg4: low-LR [1e-3..6.2e-3] (continuous/noisy!)
            (8, 32, "adamw", 2.0e-3, 0,    2.0, 3e-2, 16, 16, 64, 1),  # cfg5: steady low-LR [1e-3..4e-3], no decay
            (8, 32, "muon",  1.5e-2, 2000, 2.0, 3e-2, 16, 12, 64, 1),  # cfg6: Muon 2nd-order NS5 (mid-LR)
            (8, 32, "muon",  6.0e-3, 3000, 2.5, 3e-2, 16, 16, 64, 1),  # cfg7: Muon 2nd-order NS5 (low-LR)
            (8, 48, "adamw", 6.0e-3, 3000, 2.5, 5e-2, 16, 16, 64, 1),  # cfg8: wider d=48 (wide8/hybrid!)
            (1, 32, "adamw", 6.0e-3, 3000, 1.0, 3e-2, 16, 16, 64, 1),  # cfg9: M=1 ablation (isolates M=8 gain!)
        ]
    elif rival == "tf":
        return [
            (8, 32, "adamw", 6.0e-3, 2000, 2.0, 5e-2, 16, 12,  64, 2), # cfg0: M=8 multi-LR TF S=64
            (8, 32, "adamw", 1.0e-2, 1500, 2.0, 5e-2, 16, 12,  64, 2), # cfg1: faster early TF S=64
            (8, 32, "adamw", 2.5e-3, 4000, 2.5, 3e-2, 16, 16,  64, 2), # cfg2: low-LR TF S=64 (continuous!)
            (8, 32, "muon",  1.5e-2, 2000, 2.0, 5e-2, 16, 12,  64, 2), # cfg3: Muon 2nd-order TF S=64
            (8, 32, "muon",  6.0e-3, 3000, 2.5, 3e-2, 16, 16,  64, 2), # cfg4: Muon low-LR TF S=64
            (8, 32, "adamw", 5.0e-3, 2000, 2.0, 5e-2, 16,  8, 128, 2), # cfg5: longer ctx S=128
            (8, 48, "adamw", 5.0e-3, 3000, 2.5, 5e-2, 16, 12,  64, 2), # cfg6: wider d=48 TF
            (1, 32, "adamw", 6.0e-3, 2000, 1.0, 5e-2, 16, 12,  64, 2), # cfg7: M=1 ablation
        ]
    raise ValueError(rival)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "tune":
        grid = get_tuning_grid_v2(args.rival)
        s0, s1 = max(0, args.cfg_start), min(len(grid), args.cfg_end)
        print(f"=== SEED-4 V2 TUNING ({args.rival} on {args.body}, cfgs {s0}..{s1-1} of {len(grid)}) ===", flush=True)
        best_val = 1e30; best_cfg = None
        for i in range(s0, s1):
            M, d, op, lr, th, sp, wd, U, B, S, nl = grid[i]
            v, _ = run_one_config(args.rival, args.body, args.seed, M, d, op, lr, th, sp, wd, U, B, S, n_layers=nl, use_compile=args.compile, tag=f" cfg{i}")
            if v < best_val:
                best_val = v; best_cfg = (i, M, d, op, lr, th, sp, wd, U, B, S, nl)
        print(
            f"BEST V2 SEED 4 ({args.rival} {args.body} [{s0}:{s1}]): cfg{best_cfg[0]} "
            f"--M {best_cfg[1]} --d {best_cfg[2]} --opt {best_cfg[3]} --lr {best_cfg[4]} --t-half {best_cfg[5]} "
            f"--lr-spread {best_cfg[6]} --wd {best_cfg[7]} --chunk-u {best_cfg[8]} --batch-b {best_cfg[9]} "
            f"--seq-len {best_cfg[10]} --n-layers {best_cfg[11]} -> 30k mean={best_val:.1f} bits",
            flush=True,
        )
    elif args.mode == "eval":
        run_one_config(
            args.rival, args.body, args.seed, args.M, args.d, args.opt, args.lr, args.t_half, args.lr_spread,
            args.wd, args.chunk_u, args.batch_b, args.seq_len, n_layers=args.n_layers, use_compile=args.compile,
            diag_rows=args.diag_rows,
        )
    elif args.mode == "portfolio":
        run_portfolio(args.rival, args.body, args.seed, use_compile=args.compile, diag_rows=True)
    else:
        raise ValueError(args.mode)
