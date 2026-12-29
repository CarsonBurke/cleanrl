"""Combined D=16 (8 plain + 8 sobolev) fast live every-turn HalfCheetah-v4 trainer (v2, flat-packed v4 engine).

Tests whether the first-order ("Sobolev") Bellman critic lesson (REGRET_LINE.md items 75 and 81)
improves a life that updates body, critic, and actor every turn, all else equal ("swap the lesson only").

Architecture & exact pairing (Lead e71de489, 230f5669, b79bcd24, fc8e2aae):
  - ONE process, ONE captured CUDA graph carrying D = 16 independent lives simultaneously:
      lanes 0..7  = plain   (seeds 1..8, slope terms off)
      lanes 8..15 = sobolev (seeds 1..8, exact item 75/81 slope lesson)
    Copy i of plain and copy i of sobolev share bit-identical birth weights, env reset seed,
    action-noise stream, actor perturbation noise, and replay draw indices.
  - Flat-packed zero-copy parameters + explicit forward input-derivatives (ZERO create_graph=True)
    + full-step torch.compile(fullgraph=True, options={'triton.cudagraphs': False}) inside one CUDAGraph.
  - Body:   (norm(s), a) -> normalized (s' - s, r), 3x256 LayerNorm+SiLU, zero_last=True, MSE.
  - Critic: BareVANet(s, h), exact item 75/81 finite-horizon anchored form:
              V(ns, h) = h * f_V(ns, h / 1000)      [identically 0 at h = 0]
              dA(ns, h, da) = h * g_A(ns, h / 1000) . (a - m(ns))
            L2 = 0.0 in BOTH arms (no weight-decay confound between 1-term plain and 18-term sobolev).
            Joint per-life global L2 grad clip (max_grad_norm_q = 10.0) across critic_v + critic_a.
            * plain:   0.5 * ms_0 / var_0   (level Bellman residual rho only, scaled by detached EMA var_0)
            * sobolev: 0.5 * (ms_0 / var_0 + sum_{k=1..17} ms_k / var_k), real-landing level residual rho
                       PLUS exact first-order d rho / d ns = 0 holding da fixed, with m'(ns) included via
                       rail-safe u = a + 1_{|a|<1}(m(ns) - m(ns).detach()), Vbar stopped, exact online
                       1-VJP target through body + actor, learnt 1 + 17 working weights.
            Birth fix (no warmup/clip/schedule): ema_var starts at 1.0 and updates from ms.detach()
            BEFORE dividing, so zero_last=True at turn 1 never divides turn 2 by var_floor=1e-4.
  - Actor:  one_life_natural_v6 priced-step landing actor (spread=0, fixed act_std=0.1):
              gain = r_hat(ns, u) + V(norm(s + df_hat(ns, u)), h - 1)   [0 at h = 1]
              g = d gain / d push,  step = lag / sqrt(delay * (sum_g2 + delay * now_g2))
              scout minimizes E[0.5 ||scout - m||^2 - step * g . (scout - m)], actor += (scout - actor) / lag.

SET BY HAND (not derived, per emergence check 7f2ae0af):
  act_std = 0.1, delay = 1000.0, lag = 100.0, widths (256, 128), lr = 3e-4, batch_size = 256,
  u_q = 4, u_act = 2, ema_beta = 0.02, var_floor = 1e-4, max_grad_norm_q = 10.0, max_grad_norm_other = 0.5.
  This is a test of the critic lesson inside live training, NOT a proposal for the final agent (item 82).

Fixed reading rule (Lead e71de489 & fc8e2aae, 100 episodes, fixed before running):
  - D_half = 8 paired copies per arm (seeds 1..8), T = 100,000 turns (100 episodes), late window = ep 50..99.
  - Primary score metric: mean over copies i=0..7 of log(total_sobolev_i / total_plain_i) with SE across copies
    (and same for late-50 mean return ep 50..99 where positive). Claim ONLY beyond 2 SE.
    On 100-ep lives, single-life log-return sd ~ 0.43 -> pair sd ~ 0.61 -> SE ~ 0.22 at D_half = 8, so only
    ~+50% or more can be shown; anything within 2 SE is "undecided", NOT "no effect".
  - Inside-life diagnostics per episode (the main reading):
      (i)   causal start-value ratio V_e(s_{e,0}, 1000) / R_e,
      (ii)  10-ep block promised rise (dV0_same at start state AND frozen-critic landing promise prom_10
            of m_{e+10} - m_e) against real rise (R_{e+10} - R_e and 10-ep block mean rise),
      (iii) level miss (res_rms), slope miss (slope_err_rms, slope_R2), rms(dV/dns), all 18 learnt sizes,
      (iv)  stuck lives (late-50 mean return < 2,500) per arm,
      (v)   Item 93 fixed-probe trajectories (256 probe rows/pair from saved lives at mixed ages, never
            entering training): raw 18-dim body outputs & critic V at h=1000, 500 every episode, plus
            raw body outputs every 100 turns during episodes 20, 60, 90 (and 120 if T >= 130k).

Pre-registered guesses (Neon, written before submitting, 100 episodes):
  - Score: mean log(total_sob / total_plain) in [-0.05, +0.25] -> likely undecided within 2 SE (~65%
    undecided, ~25% sobolev > +2 SE, ~10% sobolev < -2 SE); stuck count (ep 50..99 < 2,500) sobolev <= plain (60%).
  - (i) Start value V_e(s0)/R_e (ep 30..99): plain in [0.85, 0.98], sobolev lower in [0.75, 0.88] (75%).
  - (ii) 10-ep promised rise vs real rise: sobolev cuts over-promising ratio prom_10 / real_dR and
    improves block correlation (70%), cuts slope_err_rms to [0.4, 0.7]x of plain (90%) with zero slope
    runaway (rms(dV/dns) < 150, 80%).

Usage:
  .venv/bin/python -u cleanrl/one_life_sobolev_v2.py --exp-name one_life_sobolev_v2 --total-timesteps 100000 --seed 1
"""
import glob
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl.one_life_sobolev_v1 import BatchMLP, Box, H_EP, RunningStats, eval_da, eval_v  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.timing import PhaseTimer  # noqa: E402

CHUNK = 1024
LEAD_SAVED = "/var/tmp/oab/lead"
OBS_NAMES = ("rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot",
             "vx", "vz", "wy", "w_bt", "w_bs", "w_bf", "w_ft", "w_fs", "w_ff")


@dataclass
class Args:
    exp_name: str = "one_life_sobolev_v2"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    """base seed; pair i uses seed + i for BOTH plain (lane i) and sobolev (lane num_pairs + i)"""
    num_pairs: int = 8
    """number of paired independent lives (total D = 2 * num_pairs lives in one CUDA graph)"""
    env_threads: int = 4
    """MuJoCo physics worker threads across the 2 * num_pairs envs"""
    total_timesteps: int = 100000
    """turns per life (100 episodes of 1000 turns)"""
    act_std: float = 0.1
    batch_size: int = 256
    u_q: int = 4
    """critic + body updates per turn"""
    u_act: int = 2
    """actor/scout updates per turn"""
    lr_q: float = 3e-4
    lr_body: float = 3e-4
    lr_act: float = 3e-4
    q_width: int = 256
    act_width: int = 128
    max_grad_norm_q: float = 10.0
    max_grad_norm_other: float = 0.5
    delay: float = 1000.0
    lag: float = 100.0
    ema_beta: float = 0.02
    var_floor: float = 1e-4
    num_probes: int = 256
    """fixed saved-life probe rows per pair (item 93, read-only, never enters training)"""
    save_dir: str = "/var/tmp/oab/neon/one_life_sobolev_v2"
    run_unit_tests: bool = True


class FlatLayout:
    """Packs an MLP's (W, b, ln_w, ln_b) into one contiguous last dimension with zero-copy slicing."""

    def __init__(self, d_in: int, widths: tuple[int, ...], d_out: int | None):
        dims = (d_in, *widths) if d_out is None else (d_in, *widths, d_out)
        self.L = len(widths)
        self.has_out = d_out is not None
        self.slices = []
        off = 0
        for l in range(self.L):
            i, o = dims[l], dims[l + 1]
            sW = (off, off + i * o, (i, o)); off += i * o
            sb = (off, off + o, (1, o)); off += o
            slw = (off, off + o, (1, o)); off += o
            slb = (off, off + o, (1, o)); off += o
            self.slices.append((sW, sb, slw, slb))
        if self.has_out:
            i, o = dims[-2], dims[-1]
            sW = (off, off + i * o, (i, o)); off += i * o
            sb = (off, off + o, (1, o)); off += o
            self.out_slice = (sW, sb)
        else:
            self.out_slice = None
        self.total = off

    def unpack(self, flat: torch.Tensor):
        lead = flat.shape[:-1]
        Ws, bs, lws, lbs = [], [], [], []
        for sW, sb, slw, slb in self.slices:
            Ws.append(flat[..., sW[0]:sW[1]].reshape(*lead, *sW[2]))
            bs.append(flat[..., sb[0]:sb[1]].reshape(*lead, *sb[2]))
            lws.append(flat[..., slw[0]:slw[1]].reshape(*lead, *slw[2]))
            lbs.append(flat[..., slb[0]:slb[1]].reshape(*lead, *slb[2]))
        if self.has_out:
            sW, sb = self.out_slice
            Ws.append(flat[..., sW[0]:sW[1]].reshape(*lead, *sW[2]))
            bs.append(flat[..., sb[0]:sb[1]].reshape(*lead, *sb[2]))
        return Ws, bs, lws, lbs

    def pack_from_batch_mlp(self, mlp: BatchMLP) -> torch.Tensor:
        parts = []
        for l in range(self.L):
            parts.extend([
                mlp.W[l].detach().reshape(mlp.D, -1),
                mlp.b[l].detach().reshape(mlp.D, -1),
                mlp.ln_w[l].detach().reshape(mlp.D, -1),
                mlp.ln_b[l].detach().reshape(mlp.D, -1),
            ])
        if self.has_out:
            parts.extend([mlp.W[self.L].detach().reshape(mlp.D, -1), mlp.b[self.L].detach().reshape(mlp.D, -1)])
        return torch.cat(parts, dim=-1).contiguous()


def mlp_fwd_only(Ws, bs, lws, lbs, x: torch.Tensor) -> torch.Tensor:
    h = x
    for l in range(len(lws)):
        u = torch.bmm(h, Ws[l]) + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        g = (xc * inv) * lws[l] + lbs[l]
        h = g * torch.sigmoid(g)
    return torch.bmm(h, Ws[-1]) + bs[-1]


def mlp_fwd_and_bwd_input(Ws, bs, lws, lbs, x: torch.Tensor, cotangent: torch.Tensor):
    """Exact forward y = MLP(x) AND explicit reverse dx = d(y . cotangent)/dx in plain forward ops (no create_graph)."""
    L = len(lws)
    zs, invs, gs, sigs = [], [], [], []
    h = x
    for l in range(L):
        u = torch.bmm(h, Ws[l]) + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        z = xc * inv
        g = z * lws[l] + lbs[l]
        sig = torch.sigmoid(g)
        h = g * sig
        zs.append(z); invs.append(inv); gs.append(g); sigs.append(sig)
    y = torch.bmm(h, Ws[L]) + bs[L]

    dh = torch.bmm(cotangent, Ws[L].transpose(1, 2))
    for l in range(L - 1, -1, -1):
        sig = sigs[l]
        dg = dh * (sig * (1.0 + gs[l] * (1.0 - sig)))
        dz = dg * lws[l]
        z = zs[l]
        du = (dz - dz.mean(dim=-1, keepdim=True) - z * (dz * z).mean(dim=-1, keepdim=True)) * invs[l]
        dh = torch.bmm(du, Ws[l].transpose(1, 2))
    return y, dh


def crit_fwd_and_sob_bwd(tr_layout: FlatLayout, p_tr: torch.Tensor, p_hd: torch.Tensor,
                         x_in: torch.Tensor, h_t: torch.Tensor, da_det: torch.Tensor, Dh: int, W: int, A: int):
    """Zero-copy stacked critic: p_tr has shape (2, 2, Dh, P_tr) = [plain_v, plain_a, sob_v, sob_a]."""
    D = 2 * Dh
    p_tr32 = p_tr.reshape(4 * Dh, -1)
    Ws, bs, lws, lbs = tr_layout.unpack(p_tr32)

    x_4d = x_in.reshape(2, 1, Dh, x_in.shape[1], x_in.shape[2]).expand(2, 2, Dh, -1, -1).reshape(4 * Dh, x_in.shape[1], x_in.shape[2])
    zs, invs, gs, sigs = [], [], [], []
    h = x_4d
    for l in range(tr_layout.L):
        u = torch.bmm(h, Ws[l]) + bs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + 1e-5)
        z = xc * inv
        g = z * lws[l] + lbs[l]
        sig = torch.sigmoid(g)
        h = g * sig
        zs.append(z[2 * Dh :])
        invs.append(inv[2 * Dh :])
        gs.append(g[2 * Dh :])
        sigs.append(sig[2 * Dh :])

    hd = p_hd.reshape(D, -1)
    Wv = hd[:, :W].reshape(D, W, 1)
    bv = hd[:, W : W + 1].reshape(D, 1, 1)
    Wa = hd[:, W + 1 : W + 1 + W * A].reshape(D, W, A)
    ba = hd[:, W + 1 + W * A :].reshape(D, 1, A)

    h_5d = h.reshape(2, 2, Dh, x_in.shape[1], W)
    hv = h_5d[:, 0].reshape(D, x_in.shape[1], W)
    ha = h_5d[:, 1].reshape(D, x_in.shape[1], W)
    fv = torch.bmm(hv, Wv) + bv
    fa = torch.bmm(ha, Wa) + ba
    ll_all = (h_t * fv).squeeze(-1) + (h_t * (fa * da_det).sum(dim=-1, keepdim=True)).squeeze(-1)

    # Explicit reverse pass ONLY on sobolev arm [2*Dh:] = [sob_v, sob_a]
    h_s, da_s = h_t[Dh:], da_det[Dh:]
    dh_v = torch.bmm(h_s, Wv[Dh:].transpose(1, 2))
    dh_a = torch.bmm(h_s * da_s, Wa[Dh:].transpose(1, 2))
    dh = torch.cat((dh_v, dh_a), dim=0)
    for l in range(tr_layout.L - 1, -1, -1):
        sig = sigs[l]
        dg = dh * (sig * (1.0 + gs[l] * (1.0 - sig)))
        dz = dg * lws[l][2 * Dh :]
        z = zs[l]
        du = (dz - dz.mean(dim=-1, keepdim=True) - z * (dz * z).mean(dim=-1, keepdim=True)) * invs[l]
        dh = torch.bmm(du, Ws[l][2 * Dh :].transpose(1, 2))
    O = x_in.shape[-1] - 1
    lg_sob = dh[:Dh, :, :O] + dh[Dh:, :, :O]
    return ll_all, lg_sob


def adam_flat_1(p, g, m1, m2, b1_inv, b2_inv_sqrt, lr: float, max_norm: float):
    norm = g.square().sum(dim=-1, keepdim=True).sqrt()
    scale = (max_norm / (norm + 1e-8)).clamp(max=1.0)
    gc = g * scale
    m1.lerp_(gc, 0.1)
    m2.lerp_(gc * gc, 0.001)
    p.sub_((lr * b1_inv) * m1 / (m2.sqrt() * b2_inv_sqrt + 1e-8))


def adam_flat_critic(p_tr, g_tr, m1_tr, m2_tr, p_hd, g_hd, m1_hd, m2_hd, b1_inv, b2_inv_sqrt, lr: float, max_norm: float):
    sq = g_tr.square().sum(dim=(1, 3)) + g_hd.square().sum(dim=-1)  # (2, Dh)
    scale = (max_norm / (sq.sqrt() + 1e-8)).clamp(max=1.0)
    step_lr = lr * b1_inv

    gc_tr = g_tr * scale[:, None, :, None]
    m1_tr.lerp_(gc_tr, 0.1)
    m2_tr.lerp_(gc_tr * gc_tr, 0.001)
    p_tr.sub_(step_lr * m1_tr / (m2_tr.sqrt() * b2_inv_sqrt + 1e-8))

    gc_hd = g_hd * scale[:, :, None]
    m1_hd.lerp_(gc_hd, 0.1)
    m2_hd.lerp_(gc_hd * gc_hd, 0.001)
    p_hd.sub_(step_lr * m1_hd / (m2_hd.sqrt() * b2_inv_sqrt + 1e-8))


def run_startup_float64_checks(device: torch.device):
    """Mandatory float64 exactness checks (Lead fc8e2aae): weight-0 == plain, 1-VJP, g_a, FD 2nd-derivs, h=0."""
    t0 = time.time()
    Dh, B, O, A, W = 2, 10, 17, 6, 32
    D = 2 * Dh
    seeds = [11, 22, 11, 22]

    body_m = BatchMLP(D, O + A, (W, W, W), O + 1, [s + 200 for s in seeds], zero_last=False, last_gain=0.2, device=device, dtype=torch.float64)
    v_sep = BatchMLP(D, O + 1, (W, W, W), 1, [s + 300 for s in seeds], zero_last=False, last_gain=0.1, device=device, dtype=torch.float64)
    a_sep = BatchMLP(D, O + 1, (W, W, W), A, [s + 400 for s in seeds], zero_last=False, last_gain=0.1, device=device, dtype=torch.float64)
    act_m = BatchMLP(D, O, (W, W), A, [s + 500 for s in seeds], zero_last=False, last_gain=0.5, device=device, dtype=torch.float64)

    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    tr_lay = FlatLayout(O + 1, (W, W, W), None)
    act_lay = FlatLayout(O, (W, W), A)
    body_P = body_lay.pack_from_batch_mlp(body_m)
    act_P = act_lay.pack_from_batch_mlp(act_m)
    pv = tr_lay.pack_from_batch_mlp(v_sep).reshape(2, Dh, -1)
    pa = tr_lay.pack_from_batch_mlp(a_sep).reshape(2, Dh, -1)
    p_tr = torch.stack((pv, pa), dim=1).contiguous().requires_grad_(True)
    p_hd = torch.cat((
        v_sep.W[3].detach().reshape(D, -1), v_sep.b[3].detach().reshape(D, -1),
        a_sep.W[3].detach().reshape(D, -1), a_sep.b[3].detach().reshape(D, -1),
    ), dim=-1).reshape(2, Dh, -1).contiguous().requires_grad_(True)

    gen = torch.Generator(device=device).manual_seed(77)
    sm = torch.randn(D, 1, O, device=device, dtype=torch.float64, generator=gen) * 0.2
    ss = torch.rand(D, 1, O, device=device, dtype=torch.float64, generator=gen) + 0.5
    ym = torch.randn(D, 1, O + 1, device=device, dtype=torch.float64, generator=gen) * 0.1
    ys = torch.rand(D, 1, O + 1, device=device, dtype=torch.float64, generator=gen) + 0.5
    s = sm + ss * torch.randn(D, B, O, device=device, dtype=torch.float64, generator=gen)
    ns = ((s - sm) / ss).clamp(-10.0, 10.0)
    a = torch.randn(D, B, A, device=device, dtype=torch.float64, generator=gen).clamp(-1.0, 1.0)
    a[:, :2, :2] = 1.0
    sn = sm + ss * torch.randn(D, B, O, device=device, dtype=torch.float64, generator=gen)
    sn[:, 1, 0] = sm[:, 0, 0] + 15.0 * ss[:, 0, 0]
    r = torch.randn(D, B, device=device, dtype=torch.float64, generator=gen)
    h_t = torch.randint(1, H_EP + 1, (D, B, 1), device=device, generator=gen).double()
    h_t[:, 0, 0] = 1.0
    h_n = h_t - 1.0

    # 1. Explicit 1-VJP target & h=0 check
    nsn_raw = (sn - sm) / ss
    mask_n = (nsn_raw.abs() < 10.0).double()
    nsn = nsn_raw.clamp(-10.0, 10.0)
    mask_a = (a.abs() < 1.0 - 1e-5).double()
    with torch.no_grad():
        hd = p_hd.detach().reshape(D, -1)
        Wv, bv = hd[:, :W].reshape(D, W, 1), hd[:, W : W + 1].reshape(D, 1, 1)
        xn = torch.cat((nsn, h_n / float(H_EP)), dim=-1)
        vpW, vpb, vplw, vplb = tr_lay.unpack(p_tr[0, 0].detach())
        fv_p = mlp_fwd_only([*vpW, Wv[:Dh]], [*vpb, bv[:Dh]], vplw, vplb, xn[:Dh])
        vsW, vsb, vslw, vslb = tr_lay.unpack(p_tr[1, 0].detach())
        fv_s, dfv_s = mlp_fwd_and_bwd_input([*vsW, Wv[Dh:]], [*vsb, bv[Dh:]], vslw, vslb, xn[Dh:], h_n[Dh:])
        v_next = (h_n * torch.cat((fv_p, fv_s), dim=0)).squeeze(-1)
        vbar_g_s = dfv_s[:, :, :O] * mask_n[Dh:]
        aW, ab, alw, alb = act_lay.unpack(act_P)
        m_raw = mlp_fwd_only(aW, ab, alw, alb, ns)
        da_det = a - m_raw.clamp(-1.0, 1.0)
        c_b = torch.cat((vbar_g_s * (ys[Dh:, :, :O] / ss[Dh:]), ys[Dh:, :, O : O + 1].expand(Dh, B, 1)), dim=-1)
        bsW, bsb, bslw, bslb = body_lay.unpack(body_P[Dh:])
        _, d_b = mlp_fwd_and_bwd_input(bsW, bsb, bslw, bslb, torch.cat((ns[Dh:], a[Dh:]), dim=-1), c_b)
        c_a = d_b[:, :, O:] * mask_a[Dh:] * (m_raw[Dh:].abs() < 1.0).double()
        asW, asb, aslw, aslb = act_lay.unpack(act_P[Dh:])
        _, d_a = mlp_fwd_and_bwd_input(asW, asb, aslw, aslb, ns[Dh:], c_a)
        targ_g_s = vbar_g_s + d_b[:, :, :O] + d_a

    assert float(v_next[:, 0].abs().max().item()) == 0.0 and float(vbar_g_s[:, 0].abs().max().item()) == 0.0, "h=0 anchor failed"

    ns_ref = ns[Dh:].detach().clone().requires_grad_(True)
    m_ref = act_m(torch.cat((ns[:Dh], ns_ref), dim=0))[Dh:].clamp(-1.0, 1.0)
    u_ref = a[Dh:] + mask_a[Dh:] * (m_ref - m_ref.detach())
    y_ref = body_m(torch.cat((torch.cat((ns[:Dh], ns_ref), dim=0), torch.cat((a[:Dh], u_ref), dim=0)), dim=-1))[Dh:] * ys[Dh:] + ym[Dh:]
    fhat_ref = (sm[Dh:] + ss[Dh:] * ns_ref) + y_ref[:, :, :O]
    ns_land_ref = ((sn[Dh:] + (fhat_ref - fhat_ref.detach()) - sm[Dh:]) / ss[Dh:]).clamp(-10.0, 10.0)
    v_ref_all = eval_v(v_sep, torch.cat((nsn[:Dh], ns_land_ref), dim=0), h_n)[Dh:]
    tg_ref = torch.autograd.grad((y_ref[:, :, O] + v_ref_all).sum(), ns_ref)[0].detach()
    err_tg = float((targ_g_s - tg_ref).abs().max() / tg_ref.abs().max().clamp(min=1.0))
    assert err_tg < 1e-12, f"1-VJP targ_g rel mismatch: {err_tg}"

    # 2. Explicit actor landing g_a vs autograd
    e_a = 0.1 * torch.randn(D, B, A, device=device, dtype=torch.float64, generator=gen)
    with torch.no_grad():
        m_a = m_raw.clamp(-1.0, 1.0)
        u_raw = m_a + e_a
        u_cl = u_raw.clamp(-1.0, 1.0)
        bW, bb, blw, blb = body_lay.unpack(body_P)
        y_a = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns, u_cl), dim=-1)) * ys + ym
        ns_lr_raw = (s + y_a[:, :, :O] - sm) / ss
        mask_l = (ns_lr_raw.abs() < 10.0).double()
        ns_l = ns_lr_raw.clamp(-10.0, 10.0)
        v_tr = p_tr[:, 0].detach().reshape(D, -1)
        vW, vb, vlw, vlb = tr_lay.unpack(v_tr)
        _, dv_l = mlp_fwd_and_bwd_input([*vW, Wv], [*vb, bv], vlw, vlb, torch.cat((ns_l, h_n / float(H_EP)), dim=-1), h_n)
        dv_l = dv_l[:, :, :O] * mask_l
        c_ba = torch.cat((dv_l * (ys[:, :, :O] / ss), ys[:, :, O : O + 1].expand(D, B, 1)), dim=-1)
        _, d_ba = mlp_fwd_and_bwd_input(bW, bb, blw, blb, torch.cat((ns, u_cl), dim=-1), c_ba)
        ga_exp = d_ba[:, :, O:] * (u_raw.abs() < 1.0).double()
    push = torch.zeros_like(m_a, requires_grad=True)
    u_r = (m_a + push + e_a).clamp(-1.0, 1.0)
    y_r = body_m(torch.cat((ns, u_r), dim=-1)) * ys + ym
    ns_lr = ((s + y_r[:, :, :O] - sm) / ss).clamp(-10.0, 10.0)
    ga_ref = torch.autograd.grad((y_r[:, :, O] + eval_v(v_sep, ns_lr, h_n)).sum(), push)[0].detach()
    err_ga = float((ga_exp - ga_ref).abs().max() / ga_ref.abs().max().clamp(min=1.0))
    assert err_ga < 1e-12, f"Actor g_a rel mismatch: {err_ga}"

    # 3. Weight-0 plain lanes == standalone plain AND sobolev lanes == double-backward + FD check (incl. LayerNorm!)
    targ_l = (r + v_next).detach()
    inv_v = torch.rand(D, O + 1, device=device, dtype=torch.float64, generator=gen) + 0.5
    inv_v[:Dh, 1:] = 0.0
    x_in = torch.cat((ns, h_t / float(H_EP)), dim=-1)

    def loss_v4():
        ll, lg = crit_fwd_and_sob_bwd(tr_lay, p_tr, p_hd, x_in, h_t, da_det, Dh, W, A)
        return (0.5 * (inv_v[:, :1] * (ll - targ_l).square().mean(dim=1, keepdim=True)).sum()
                + 0.5 * (inv_v[Dh:, 1:] * (lg - targ_g_s).square().mean(dim=1)).sum())

    g_tr, g_hd = torch.autograd.grad(loss_v4(), (p_tr, p_hd))

    # Central FD on trunk weights, LayerNorm ln_w/ln_b, and head weights for sobolev lane
    eps = 1e-6
    sW0, sb0, slw0, slb0 = tr_lay.slices[0]
    fd_checks = [
        (p_tr, g_tr, (1, 0, 0, sW0[0] + 3)),
        (p_tr, g_tr, (1, 0, 0, slw0[0] + 5)),
        (p_tr, g_tr, (1, 1, 0, slb0[0] + 7)),
        (p_hd, g_hd, (1, 0, 4)),
    ]
    max_fd_rel = 0.0
    for p_t, g_t, idx in fd_checks:
        orig = float(p_t.data[idx].item())
        p_t.data[idx] = orig + eps
        lp = float(loss_v4().item())
        p_t.data[idx] = orig - eps
        lm = float(loss_v4().item())
        p_t.data[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        au = float(g_t[idx].item())
        max_fd_rel = max(max_fd_rel, abs(au - fd) / max(abs(fd), 1e-8))
    assert max_fd_rel < 1e-7, f"FD 2nd-deriv check failed: rel={max_fd_rel}"

    # Verify full Adam+clip step matches standalone plain (lanes 0..Dh-1) & double-backward sobolev (lanes Dh..D-1)
    nx = ns.detach().clone().requires_grad_(True)
    ll_r = eval_v(v_sep, nx, h_t) + eval_da(a_sep, nx, h_t, da_det)
    lg_r = torch.autograd.grad(ll_r.sum(), nx, create_graph=True)[0]
    tg_full = torch.cat((torch.zeros_like(targ_g_s), targ_g_s), dim=0)
    loss_r = 0.5 * (inv_v * torch.cat(((ll_r - targ_l).square().mean(dim=1, keepdim=True), (lg_r - tg_full).square().mean(dim=1)), dim=1)).sum()
    p_ref = list(v_sep.parameters()) + list(a_sep.parameters())
    g_ref = torch.autograd.grad(loss_r, p_ref)

    m1_tr, m2_tr = torch.zeros_like(p_tr), torch.zeros_like(p_tr)
    m1_hd, m2_hd = torch.zeros_like(p_hd), torch.zeros_like(p_hd)
    b1_inv = torch.tensor(1.0 / (1.0 - 0.9), device=device, dtype=torch.float64)
    b2_inv_s = torch.tensor(1.0 / math.sqrt(1.0 - 0.999), device=device, dtype=torch.float64)
    with torch.no_grad():
        adam_flat_critic(p_tr, g_tr, m1_tr, m2_tr, p_hd, g_hd, m1_hd, m2_hd, b1_inv, b2_inv_s, 3e-4, 10.0)

    opt_ref = torch.optim.Adam(p_ref, lr=3e-4, weight_decay=0.0)
    for p, g in zip(p_ref, g_ref):
        p.grad = g.clone()
    sq = sum(p.grad.reshape(D, -1).square().sum(dim=1) for p in p_ref)
    sc = (10.0 / (sq.sqrt() + 1e-8)).clamp(max=1.0)
    for p in p_ref:
        p.grad.mul_(sc.view(D, *([1] * (p.grad.ndim - 1))))
    opt_ref.step()

    p_tr_ref = torch.stack((tr_lay.pack_from_batch_mlp(v_sep).reshape(2, Dh, -1),
                            tr_lay.pack_from_batch_mlp(a_sep).reshape(2, Dh, -1)), dim=1)
    p_hd_ref = torch.cat((v_sep.W[3].detach().reshape(D, -1), v_sep.b[3].detach().reshape(D, -1),
                          a_sep.W[3].detach().reshape(D, -1), a_sep.b[3].detach().reshape(D, -1)), dim=-1).reshape(2, Dh, -1)
    err_plain = max(float((p_tr[0] - p_tr_ref[0]).abs().max()), float((p_hd[0] - p_hd_ref[0]).abs().max()))
    err_sob = max(float((p_tr[1] - p_tr_ref[1]).abs().max()), float((p_hd[1] - p_hd_ref[1]).abs().max()))
    assert err_plain < 1e-12 and err_sob < 1e-12, f"Adam parity failed: plain={err_plain}, sob={err_sob}"
    print(f"[CHECK] Startup float64 UTs passed in {time.time()-t0:.2f}s | 1-VJP rel={err_tg:.1e} | g_a rel={err_ga:.1e} | FD(W,ln_w,ln_b) rel={max_fd_rel:.2e} | plain_lane0==plain {err_plain:.1e} | sob==dbl_bwd {err_sob:.1e} | h=0 exact", flush=True)


def load_fixed_probes(num_pairs: int, num_probes: int, device: torch.device):
    """Load 256 fixed (s, a) probe rows per life pair from saved lives at mixed ages (item 93, never enters training)."""
    rng = np.random.default_rng(4242)
    files = sorted(glob.glob(os.path.join(LEAD_SAVED, "*", "life_rows.pt")))
    valid_sources = []
    for p in files:
        bn = os.path.basename(os.path.dirname(p))
        if "newborn" in bn or "fresh" in bn:
            continue
        D_f = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        if D_f["S"].shape[0] >= 50000:
            valid_sources.append((bn, p, int(D_f["S"].shape[0])))
    assert len(valid_sources) >= num_pairs, f"Need >= {num_pairs} saved lives for probes, found {len(valid_sources)}"
    # Pick evenly spaced saved lives across the directory for diversity
    pick_idx = np.linspace(0, len(valid_sources) - 1, num_pairs, dtype=int)
    probe_S = np.zeros((num_pairs, num_probes, 17), dtype=np.float32)
    probe_A = np.zeros((num_pairs, num_probes, 6), dtype=np.float32)
    meta = []
    for i, src_i in enumerate(pick_idx):
        bn, p, n_rows = valid_sources[src_i]
        D_f = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        # Stratified mixed ages across the entire life (0..n_rows-1)
        edges = np.linspace(0, n_rows, num_probes + 1, dtype=int)
        idx = np.array([rng.integers(edges[k], max(edges[k] + 1, edges[k + 1])) for k in range(num_probes)], dtype=np.int64)
        probe_S[i] = D_f["S"][idx].float().numpy()
        probe_A[i] = D_f["A"][idx].float().numpy()
        meta.append(dict(pair=i, source=bn, n_rows=n_rows, row_indices=idx))
    # Tile to D = 2 * num_pairs so plain copy i and sobolev copy i share IDENTICAL probes!
    pS_t = torch.from_numpy(np.concatenate([probe_S, probe_S], axis=0)).to(device)
    pA_t = torch.from_numpy(np.concatenate([probe_A, probe_A], axis=0)).to(device)
    print(f"[PROBES] Loaded {num_probes} mixed-age probes x {num_pairs} pairs from saved lives ({[m['source'][:20] for m in meta[:3]]}...)", flush=True)
    return pS_t, pA_t, probe_S, probe_A, meta


class CombinedSobolevAgent:
    """D = 2 * num_pairs combined agent (0..Dh-1 plain, Dh..2Dh-1 sobolev) in ONE flat-packed CUDA graph."""

    def __init__(self, args: Args, obs_dim: int, act_dim: int, device: torch.device):
        self.args = args
        self.Dh = args.num_pairs
        self.D = 2 * args.num_pairs
        self.O, self.A, self.W, self.B = obs_dim, act_dim, args.q_width, args.batch_size
        self.u_q, self.u_act = args.u_q, args.u_act
        self.device = device
        Dh, D, O, A, W, AW = self.Dh, self.D, self.O, self.A, self.W, args.act_width

        self.pair_seeds = [args.seed + i for i in range(Dh)]
        self.seeds = self.pair_seeds + self.pair_seeds  # exact paired birth seeds!

        body_m = BatchMLP(D, O + A, (W, W, W), O + 1, [s + 200 for s in self.seeds], zero_last=True, device=device)
        cv_m = BatchMLP(D, O + 1, (W, W, W), 1, [s + 300 for s in self.seeds], zero_last=True, device=device)
        ca_m = BatchMLP(D, O + 1, (W, W, W), A, [s + 400 for s in self.seeds], zero_last=True, device=device)
        act_m = BatchMLP(D, O, (AW, AW), A, [s + 500 for s in self.seeds], zero_last=False, last_gain=0.05, device=device)

        self.body_lay = FlatLayout(O + A, (W, W, W), O + 1)
        self.tr_lay = FlatLayout(O + 1, (W, W, W), None)
        self.act_lay = FlatLayout(O, (AW, AW), A)

        self.body_P = self.body_lay.pack_from_batch_mlp(body_m).requires_grad_(True)
        pv = self.tr_lay.pack_from_batch_mlp(cv_m).reshape(2, Dh, -1)
        pa = self.tr_lay.pack_from_batch_mlp(ca_m).reshape(2, Dh, -1)
        self.crit_tr_P = torch.stack((pv, pa), dim=1).contiguous().requires_grad_(True)  # (2, 2, Dh, P_tr)
        self.crit_hd_P = torch.cat((
            cv_m.W[3].detach().reshape(D, -1), cv_m.b[3].detach().reshape(D, -1),
            ca_m.W[3].detach().reshape(D, -1), ca_m.b[3].detach().reshape(D, -1),
        ), dim=-1).reshape(2, Dh, -1).contiguous().requires_grad_(True)
        self.act_P = self.act_lay.pack_from_batch_mlp(act_m)
        self.sc_P = self.act_P.clone().requires_grad_(True)

        # Flat Adam states
        self.body_m1, self.body_m2 = torch.zeros_like(self.body_P), torch.zeros_like(self.body_P)
        self.tr_m1, self.tr_m2 = torch.zeros_like(self.crit_tr_P), torch.zeros_like(self.crit_tr_P)
        self.hd_m1, self.hd_m2 = torch.zeros_like(self.crit_hd_P), torch.zeros_like(self.crit_hd_P)
        self.sc_m1, self.sc_m2 = torch.zeros_like(self.sc_P), torch.zeros_like(self.sc_P)
        self.pow_q = torch.ones(2, device=device)
        self.pow_a = torch.ones(2, device=device)

        # Replay buffer & pinned staging
        self.row_dim = 3 * O + A + 1
        self.life = torch.zeros(D, args.total_timesteps, self.row_dim, device=device, dtype=torch.float32)
        self.lives_idx = torch.arange(D, device=device)[:, None]
        self.norm_dim = 2 * O + 2 * (O + 1)
        self.in_dim = self.row_dim + O + self.norm_dim + 1
        self.host_in = torch.zeros(D, self.in_dim, pin_memory=True, dtype=torch.float32)
        self.dev_in = torch.zeros(D, self.in_dim, device=device, dtype=torch.float32)
        self.host_out = torch.zeros(D, A, pin_memory=True, dtype=torch.float32)
        self.dev_out = torch.zeros(D, A, device=device, dtype=torch.float32)

        self.ema_var = torch.ones(D, O + 1, device=device, dtype=torch.float32)
        self.slopes = torch.zeros(D, 2, device=device, dtype=torch.float32)
        # Per-episode accumulators: [res_rms, g_rms, step_size]
        self.ep_sums = torch.zeros(D, 3, device=device, dtype=torch.float64)

        # Exact paired per-copy RNG chunks (copy i of plain and sobolev get IDENTICAL draws/noise!)
        self.rngs = [torch.Generator(device=device).manual_seed(s + 1000) for s in self.pair_seeds]
        n_slots = args.u_q + args.u_act
        self.draws = torch.empty(CHUNK, n_slots, D, args.batch_size, device=device, dtype=torch.int32)
        self.row_noise = torch.empty(CHUNK, args.u_act, D, args.batch_size, A, device=device, dtype=torch.float32)
        self.act_noise = torch.empty(CHUNK, D, A, device=device, dtype=torch.float32)
        self.turn_count = 0

        opts = {"triton.cudagraphs": False}
        self._one_q_step = torch.compile(self._one_q_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._one_a_step = torch.compile(self._one_a_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._tail_step = torch.compile(self._tail_step_raw, fullgraph=True, dynamic=False, options=opts)

        # Warmup & capture turn() into ONE CUDA graph
        self.host_in[:, -1] = 1.0
        self.host_in[:, self.row_dim + O + O : self.row_dim + O + 2 * O] = 1.0
        self.host_in[:, self.row_dim + O + 2 * O + (O + 1) : self.row_dim + O + self.norm_dim] = 1.0
        self.draw_chunk()
        all_state = [
            self.body_P, self.crit_tr_P, self.crit_hd_P, self.act_P, self.sc_P,
            self.body_m1, self.body_m2, self.tr_m1, self.tr_m2, self.hd_m1, self.hd_m2, self.sc_m1, self.sc_m2,
            self.pow_q, self.pow_a, self.life, self.dev_in, self.dev_out, self.ema_var, self.slopes, self.ep_sums,
        ]
        self.graph = capture_steps([self.turn], optimizers=[], state_tensors=all_state, warmup=3)[0]
        torch.cuda.synchronize()
        self.rngs = [torch.Generator(device=device).manual_seed(s + 1000) for s in self.pair_seeds]
        self.turn_count = 0
        self.host_in.zero_()
        self.host_out.zero_()

    def draw_chunk(self):
        Dh = self.Dh
        for i, rng in enumerate(self.rngs):
            d_i = self.draws[:, :, i, :].random_(generator=rng)
            rn_i = self.row_noise[:, :, i, :, :].normal_(generator=rng)
            an_i = self.act_noise[:, i, :].normal_(generator=rng)
            self.draws[:, :, Dh + i, :].copy_(d_i)
            self.row_noise[:, :, Dh + i, :, :].copy_(rn_i)
            self.act_noise[:, Dh + i, :].copy_(an_i)

    def _unpack_in(self):
        O = self.O
        row = self.dev_in[:, : self.row_dim]
        here = self.dev_in[:, self.row_dim : self.row_dim + O]
        norms = self.dev_in[:, self.row_dim + O : self.row_dim + O + self.norm_dim]
        n_f = self.dev_in[0, -1]
        s_mean = norms[:, :O].unsqueeze(1)
        s_std = norms[:, O : 2 * O].unsqueeze(1)
        y_mean = norms[:, 2 * O : 2 * O + O + 1].unsqueeze(1)
        y_std = norms[:, 2 * O + O + 1 :].unsqueeze(1)
        return row, here, s_mean, s_std, y_mean, y_std, n_f

    def _one_q_step_raw(self, idx, s_mean, s_std, y_mean, y_std):
        args, D, Dh, O, A, W, B = self.args, self.D, self.Dh, self.O, self.A, self.W, self.B
        batch = self.life[self.lives_idx, idx]
        s, a, sn, y = batch[:, :, :O], batch[:, :, O : O + A], batch[:, :, O + A : 2 * O + A], batch[:, :, 2 * O + A :]
        r = y[:, :, O]
        ns = ((s - s_mean) / s_std).clamp(-10.0, 10.0)
        nsn_raw = (sn - s_mean) / s_std
        mask_n = (nsn_raw.abs() < 10.0).float()
        nsn = nsn_raw.clamp(-10.0, 10.0)
        h_t = (H_EP - (idx % H_EP)).float().unsqueeze(-1)
        h_n = h_t - 1.0

        self.pow_q[0].mul_(0.9)
        self.pow_q[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - self.pow_q[0])
        b2_inv_s = torch.rsqrt(1.0 - self.pow_q[1])

        # 1. Body update
        y_targ = (y - y_mean) / y_std
        bW, bb, blw, blb = self.body_lay.unpack(self.body_P)
        b_pred = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns, a), dim=-1))
        loss_body = 0.5 * (b_pred - y_targ).square().mean(dim=(1, 2)).sum()
        (g_body,) = torch.autograd.grad(loss_body, (self.body_P,))
        with torch.no_grad():
            adam_flat_1(self.body_P, g_body, self.body_m1, self.body_m2, b1_inv, b2_inv_s, args.lr_body, args.max_grad_norm_other)

        # 2. Critic targets (plain: Vbar fwd only; sobolev: Vbar fwd+bwd + exact 1-VJP through body & actor)
        with torch.no_grad():
            hd = self.crit_hd_P.detach().reshape(D, -1)
            Wv, bv = hd[:, :W].reshape(D, W, 1), hd[:, W : W + 1].reshape(D, 1, 1)
            xn = torch.cat((nsn, h_n * (1.0 / float(H_EP))), dim=-1)

            vpW, vpb, vplw, vplb = self.tr_lay.unpack(self.crit_tr_P[0, 0].detach())
            fv_p = mlp_fwd_only([*vpW, Wv[:Dh]], [*vpb, bv[:Dh]], vplw, vplb, xn[:Dh])

            vsW, vsb, vslw, vslb = self.tr_lay.unpack(self.crit_tr_P[1, 0].detach())
            fv_s, dfv_s = mlp_fwd_and_bwd_input([*vsW, Wv[Dh:]], [*vsb, bv[Dh:]], vslw, vslb, xn[Dh:], h_n[Dh:])

            v_next = (h_n * torch.cat((fv_p, fv_s), dim=0)).squeeze(-1)
            targ_l = r + v_next

            aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
            m_raw = mlp_fwd_only(aW, ab, alw, alb, ns)
            da_det = a - m_raw.clamp(-1.0, 1.0)

            vbar_g_s = dfv_s[:, :, :O] * mask_n[Dh:]
            c_body_s = torch.cat((vbar_g_s * (y_std[Dh:, :, :O] / s_std[Dh:]), y_std[Dh:, :, O : O + 1].expand(Dh, B, 1)), dim=-1)
            bsW, bsb, bslw, bslb = self.body_lay.unpack(self.body_P[Dh:].detach())
            _, d_body_s = mlp_fwd_and_bwd_input(bsW, bsb, bslw, bslb, torch.cat((ns[Dh:], a[Dh:]), dim=-1), c_body_s)
            mask_a_s = (a[Dh:].abs() < 1.0 - 1e-5).float()
            c_act_s = d_body_s[:, :, O:] * mask_a_s * (m_raw[Dh:].abs() < 1.0).float()
            asW, asb, aslw, aslb = self.act_lay.unpack(self.act_P[Dh:])
            _, d_act_s = mlp_fwd_and_bwd_input(asW, asb, aslw, aslb, ns[Dh:], c_act_s)
            targ_g_s = vbar_g_s + d_body_s[:, :, :O] + d_act_s

        # 3. Stacked critic forward + Dh-lane sobolev reverse + flat joint-clip Adam (L2 = 0)
        x_in = torch.cat((ns, h_t * (1.0 / float(H_EP))), dim=-1)
        ll_all, lg_s = crit_fwd_and_sob_bwd(self.tr_lay, self.crit_tr_P, self.crit_hd_P, x_in, h_t, da_det, Dh, W, A)
        ms0 = (ll_all - targ_l).square().mean(dim=1, keepdim=True)
        msg_s = (lg_s - targ_g_s).square().mean(dim=1)
        with torch.no_grad():
            self.ema_var[:, :1].lerp_(ms0.detach(), args.ema_beta)
            self.ema_var[Dh:, 1:].lerp_(msg_s.detach(), args.ema_beta)
            inv_v0 = 1.0 / self.ema_var[:, :1].clamp(min=args.var_floor)
            inv_vg = 1.0 / self.ema_var[Dh:, 1:].clamp(min=args.var_floor)
        loss_q = 0.5 * (inv_v0 * ms0).sum() + 0.5 * (inv_vg * msg_s).sum()
        g_tr, g_hd = torch.autograd.grad(loss_q, (self.crit_tr_P, self.crit_hd_P))
        with torch.no_grad():
            adam_flat_critic(self.crit_tr_P, g_tr, self.tr_m1, self.tr_m2,
                             self.crit_hd_P, g_hd, self.hd_m1, self.hd_m2, b1_inv, b2_inv_s, args.lr_q, args.max_grad_norm_q)
        return ms0.detach().squeeze(1).sqrt()

    def _one_a_step_raw(self, idx, e_a, step, s_mean, s_std, y_mean, y_std):
        args, D, O, W, B = self.args, self.D, self.O, self.W, self.B
        s_a = self.life[self.lives_idx, idx][:, :, :O]
        h_an = (H_EP - 1 - (idx % H_EP)).float().unsqueeze(-1)
        ns_a = ((s_a - s_mean) / s_std).clamp(-10.0, 10.0)
        self.pow_a[0].mul_(0.9)
        self.pow_a[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - self.pow_a[0])
        b2_inv_s = torch.rsqrt(1.0 - self.pow_a[1])

        with torch.no_grad():
            aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
            m_a = mlp_fwd_only(aW, ab, alw, alb, ns_a).clamp(-1.0, 1.0)
            u_raw = m_a + e_a
            u_cl = u_raw.clamp(-1.0, 1.0)
            bW, bb, blw, blb = self.body_lay.unpack(self.body_P.detach())
            y_a = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_a, u_cl), dim=-1)) * y_std + y_mean
            ns_land_raw = (s_a + y_a[:, :, :O] - s_mean) / s_std
            mask_land = (ns_land_raw.abs() < 10.0).float()
            ns_land = ns_land_raw.clamp(-10.0, 10.0)

            v_tr = self.crit_tr_P[:, 0].detach().reshape(D, -1)
            vW, vb, vlw, vlb = self.tr_lay.unpack(v_tr)
            hd = self.crit_hd_P.detach().reshape(D, -1)
            Wv, bv = hd[:, :W].reshape(D, W, 1), hd[:, W : W + 1].reshape(D, 1, 1)
            _, dv_land = mlp_fwd_and_bwd_input([*vW, Wv], [*vb, bv], vlw, vlb,
                                               torch.cat((ns_land, h_an * (1.0 / float(H_EP))), dim=-1), h_an)
            dv_land = dv_land[:, :, :O] * mask_land
            c_ba = torch.cat((dv_land * (y_std[:, :, :O] / s_std), y_std[:, :, O : O + 1].expand(D, B, 1)), dim=-1)
            _, d_ba = mlp_fwd_and_bwd_input(bW, bb, blw, blb, torch.cat((ns_a, u_cl), dim=-1), c_ba)
            g_a = d_ba[:, :, O:] * (u_raw.abs() < 1.0).float()

        sW, sb, slw, slb = self.act_lay.unpack(self.sc_P)
        scouted = Box.apply(mlp_fwd_only(sW, sb, slw, slb, ns_a))
        d_a = scouted - m_a
        loss_s = (0.5 * d_a.square() - step[:, None, None] * g_a * d_a).sum(dim=-1).mean(dim=1).sum()
        (g_sc,) = torch.autograd.grad(loss_s, (self.sc_P,))
        with torch.no_grad():
            adam_flat_1(self.sc_P, g_sc, self.sc_m1, self.sc_m2, b1_inv, b2_inv_s, args.lr_act, args.max_grad_norm_other)
        return g_a.square().mean(dim=(1, 2))

    def _tail_step_raw(self, res_rms_mean, now_g2, step, here, s_mean, s_std, act_noise_k):
        args = self.args
        with torch.no_grad():
            self.slopes[:, 0].add_(now_g2)
            self.slopes[:, 1].copy_(now_g2)
            self.act_P.lerp_(self.sc_P.detach(), 1.0 / args.lag)
            ns_h = ((here.unsqueeze(1) - s_mean) / s_std).clamp(-10.0, 10.0)
            aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
            m_h = mlp_fwd_only(aW, ab, alw, alb, ns_h).squeeze(1).clamp(-1.0, 1.0)
            self.dev_out.copy_((m_h + args.act_std * act_noise_k).clamp(-1.0, 1.0))
            self.ep_sums[:, 0].add_(res_rms_mean)
            self.ep_sums[:, 1].add_(now_g2.sqrt())
            self.ep_sums[:, 2].add_(step)

    def turn(self):
        args = self.args
        self.dev_in.copy_(self.host_in, non_blocking=True)
        row, here, s_mean, s_std, y_mean, y_std, n_f = self._unpack_in()
        n = n_f.long()
        n_m1_1d = (n - 1).unsqueeze(0)
        k_1d = ((n - 1) % CHUNK).unsqueeze(0)
        self.life.index_copy_(1, n_m1_1d, row.unsqueeze(1))

        draws_k = self.draws.index_select(0, k_1d).squeeze(0)
        row_noise_k = self.row_noise.index_select(0, k_1d).squeeze(0)
        act_noise_k = self.act_noise.index_select(0, k_1d).squeeze(0)
        at_all = (draws_k.long() * n) >> 31
        at_all[:, :, 0] = n - 1
        at_q, at_a = at_all[: args.u_q], at_all[args.u_q :]

        res_acc = torch.zeros(self.D, device=self.device)
        for u in range(args.u_q):
            res_acc = res_acc + self._one_q_step(at_q[u], s_mean, s_std, y_mean, y_std) / float(args.u_q)

        total_g2, last_g2 = self.slopes[:, 0], self.slopes[:, 1]
        denom = (args.delay * (total_g2 + args.delay * last_g2)).sqrt().clamp(min=1e-12)
        step = torch.where((n_f > 1.5) & ((total_g2 + args.delay * last_g2) > 1e-12), args.lag / denom, torch.zeros_like(denom))
        now_g2 = torch.zeros(self.D, device=self.device)
        for u in range(args.u_act):
            now_g2 = now_g2 + self._one_a_step(at_a[u], args.act_std * row_noise_k[u], step, s_mean, s_std, y_mean, y_std) / float(args.u_act)

        self._tail_step(res_acc, now_g2, step, here, s_mean, s_std, act_noise_k)
        self.host_out.copy_(self.dev_out, non_blocking=True)

    @torch.no_grad()
    def first_act(self, obs_np: np.ndarray) -> np.ndarray:
        self.draw_chunk()
        obs_t = torch.from_numpy(obs_np.astype(np.float32)).to(self.device).unsqueeze(1).clamp(-10.0, 10.0)
        aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
        m = mlp_fwd_only(aW, ab, alw, alb, obs_t).squeeze(1).clamp(-1.0, 1.0)
        z_half = torch.stack([torch.randn(self.A, generator=torch.Generator(device="cpu").manual_seed(s + 9999)) for s in self.pair_seeds]).to(self.device)
        z0 = torch.cat((z_half, z_half), dim=0)
        return (m + self.args.act_std * z0).clamp(-1.0, 1.0).cpu().numpy()

    def step_turn(self, row_np: np.ndarray, here_np: np.ndarray, norms_np: np.ndarray) -> np.ndarray:
        if self.turn_count > 0 and self.turn_count % CHUNK == 0:
            self.draw_chunk()
        self.turn_count += 1
        O = self.O
        h_in = self.host_in.numpy()
        h_in[:, : self.row_dim] = row_np
        h_in[:, self.row_dim : self.row_dim + O] = here_np
        h_in[:, self.row_dim + O : self.row_dim + O + self.norm_dim] = norms_np
        h_in[:, -1] = float(self.turn_count)
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        return self.host_out.numpy().copy()

    @torch.no_grad()
    def _unpack_v_all(self):
        D, W = self.D, self.W
        v_tr = self.crit_tr_P[:, 0].detach().reshape(D, -1)
        vW, vb, vlw, vlb = self.tr_lay.unpack(v_tr)
        hd = self.crit_hd_P.detach().reshape(D, -1)
        return [*vW, hd[:, :W].reshape(D, W, 1)], [*vb, hd[:, W : W + 1].reshape(D, 1, 1)], vlw, vlb

    @torch.no_grad()
    def _unpack_a_all(self):
        D, W, A = self.D, self.W, self.A
        a_tr = self.crit_tr_P[:, 1].detach().reshape(D, -1)
        aW, ab, alw, alb = self.tr_lay.unpack(a_tr)
        hd = self.crit_hd_P.detach().reshape(D, -1)
        return [*aW, hd[:, W + 1 : W + 1 + W * A].reshape(D, W, A)], [*ab, hd[:, W + 1 + W * A :].reshape(D, 1, A)], alw, alb

    @torch.no_grad()
    def eval_start_v0(self, s0_np: np.ndarray, norms_np: np.ndarray) -> np.ndarray:
        O = self.O
        s0 = torch.from_numpy(s0_np.astype(np.float32)).to(self.device).unsqueeze(1)
        sm = torch.from_numpy(norms_np[:, :O]).to(self.device).unsqueeze(1)
        ss = torch.from_numpy(norms_np[:, O : 2 * O]).to(self.device).unsqueeze(1)
        ns0 = ((s0 - sm) / ss).clamp(-10.0, 10.0)
        h1000 = torch.full((self.D, 1, 1), float(H_EP), device=self.device)
        vW, vb, vlw, vlb = self._unpack_v_all()
        return (h1000 * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns0, h1000 / float(H_EP)), dim=-1))).squeeze(-1).squeeze(1).cpu().numpy()

    @torch.no_grad()
    def eval_probes_body(self, probe_S: torch.Tensor, probe_A: torch.Tensor, norms_np: np.ndarray) -> np.ndarray:
        """Item 93: body 18 outputs at fixed probes in RAW units (immune to changing normaliser)."""
        O = self.O
        sm = torch.from_numpy(norms_np[:, :O]).to(self.device).unsqueeze(1)
        ss = torch.from_numpy(norms_np[:, O : 2 * O]).to(self.device).unsqueeze(1)
        ym = torch.from_numpy(norms_np[:, 2 * O : 2 * O + O + 1]).to(self.device).unsqueeze(1)
        ys = torch.from_numpy(norms_np[:, 2 * O + O + 1 :]).to(self.device).unsqueeze(1)
        ns = ((probe_S - sm) / ss).clamp(-10.0, 10.0)
        bW, bb, blw, blb = self.body_lay.unpack(self.body_P.detach())
        return (mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns, probe_A), dim=-1)) * ys + ym).cpu().numpy()

    @torch.no_grad()
    def eval_probes_v(self, probe_S: torch.Tensor, norms_np: np.ndarray) -> np.ndarray:
        """Item 93: critic V at fixed probes at h=1000 and h=500 -> shape (D, P, 2)."""
        O, P = self.O, probe_S.shape[1]
        sm = torch.from_numpy(norms_np[:, :O]).to(self.device).unsqueeze(1)
        ss = torch.from_numpy(norms_np[:, O : 2 * O]).to(self.device).unsqueeze(1)
        ns = ((probe_S - sm) / ss).clamp(-10.0, 10.0)
        vW, vb, vlw, vlb = self._unpack_v_all()
        h1000 = torch.full((self.D, P, 1), 1000.0, device=self.device)
        h500 = torch.full((self.D, P, 1), 500.0, device=self.device)
        v1000 = (h1000 * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns, h1000 / float(H_EP)), dim=-1))).squeeze(-1)
        v500 = (h500 * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns, h500 / float(H_EP)), dim=-1))).squeeze(-1)
        return torch.stack((v1000, v500), dim=-1).cpu().numpy()

    @torch.no_grad()
    def eval_episode_diagnostics(self, ep_start: int, norms_np: np.ndarray):
        """Evaluate body R^2 and (for BOTH plain & sobolev) exact slope_err_rms, slope_R2, dv_dns_rms on the just-lived episode."""
        O, A, D = self.O, self.A, self.D
        batch = self.life[:, ep_start : ep_start + H_EP, :]
        s, a, sn, y = batch[:, :, :O], batch[:, :, O : O + A], batch[:, :, O + A : 2 * O + A], batch[:, :, 2 * O + A :]
        r = y[:, :, O]
        sm = torch.from_numpy(norms_np[:, :O]).to(self.device).unsqueeze(1)
        ss = torch.from_numpy(norms_np[:, O : 2 * O]).to(self.device).unsqueeze(1)
        ym = torch.from_numpy(norms_np[:, 2 * O : 2 * O + O + 1]).to(self.device).unsqueeze(1)
        ys = torch.from_numpy(norms_np[:, 2 * O + O + 1 :]).to(self.device).unsqueeze(1)
        ns = ((s - sm) / ss).clamp(-10.0, 10.0)
        nsn_raw = (sn - sm) / ss
        mask_n = (nsn_raw.abs() < 10.0).float()
        nsn = nsn_raw.clamp(-10.0, 10.0)
        h_t = (H_EP - torch.arange(H_EP, device=self.device)).float()[None, :, None].expand(D, H_EP, 1)
        h_n = h_t - 1.0

        bW, bb, blw, blb = self.body_lay.unpack(self.body_P.detach())
        y_pred = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns, a), dim=-1)) * ys + ym
        r2 = 1.0 - (y_pred - y).square().mean(dim=1) / y.var(dim=1).clamp(min=1e-8)
        body_r2_ds = r2[:, :O].mean(dim=1).cpu().numpy()
        body_r2_r = r2[:, O].cpu().numpy()

        vW, vb, vlw, vlb = self._unpack_v_all()
        aW_c, ab_c, alw_c, alb_c = self._unpack_a_all()
        actW, actb, actlw, actlb = self.act_lay.unpack(self.act_P)

        fv_n, dfv_n = mlp_fwd_and_bwd_input(vW, vb, vlw, vlb, torch.cat((nsn, h_n / float(H_EP)), dim=-1), h_n)
        v_next = (h_n * fv_n).squeeze(-1)
        vbar_g = dfv_n[:, :, :O] * mask_n
        m_raw = mlp_fwd_only(actW, actb, actlw, actlb, ns)
        da_det = a - m_raw.clamp(-1.0, 1.0)
        c_b = torch.cat((vbar_g * (ys[:, :, :O] / ss), ys[:, :, O : O + 1].expand(D, H_EP, 1)), dim=-1)
        _, d_b = mlp_fwd_and_bwd_input(bW, bb, blw, blb, torch.cat((ns, a), dim=-1), c_b)
        mask_a = (a.abs() < 1.0 - 1e-5).float()
        c_a = d_b[:, :, O:] * mask_a * (m_raw.abs() < 1.0).float()
        _, d_a = mlp_fwd_and_bwd_input(actW, actb, actlw, actlb, ns, c_a)
        targ_g = vbar_g + d_b[:, :, :O] + d_a

        x_in = torch.cat((ns, h_t / float(H_EP)), dim=-1)
        fv, dfv = mlp_fwd_and_bwd_input(vW, vb, vlw, vlb, x_in, h_t)
        fa, dfa = mlp_fwd_and_bwd_input(aW_c, ab_c, alw_c, alb_c, x_in, h_t * da_det)
        lhs_l = (h_t * fv).squeeze(-1) + (h_t * (fa * da_det).sum(dim=-1, keepdim=True)).squeeze(-1)
        lhs_g = dfv[:, :, :O] + dfa[:, :, :O]

        ep_res_rms = (lhs_l - (r + v_next)).square().mean(dim=1).sqrt().cpu().numpy()
        ep_serr_rms = (lhs_g - targ_g).square().mean(dim=(1, 2)).sqrt().cpu().numpy()
        ep_dv_rms = lhs_g.square().mean(dim=(1, 2)).sqrt().cpu().numpy()
        ep_tg_rms = targ_g.square().mean(dim=(1, 2)).sqrt().cpu().numpy()
        mse_c = (lhs_g - targ_g).square().mean(dim=1)
        var_c = targ_g.var(dim=1).clamp(min=1e-8)
        ep_slope_r2 = (1.0 - mse_c / var_c).median(dim=1).values.cpu().numpy()
        return dict(
            body_r2_ds=body_r2_ds, body_r2_r=body_r2_r,
            ep_res_rms=ep_res_rms, ep_serr_rms=ep_serr_rms,
            ep_dv_rms=ep_dv_rms, ep_tg_rms=ep_tg_rms, ep_slope_r2=ep_slope_r2,
        )

    @torch.no_grad()
    def snapshot_for_block(self, s0_next_np: np.ndarray, ep_start: int, norms_np: np.ndarray):
        O, A = self.O, self.A
        batch = self.life[:, ep_start : ep_start + H_EP, :]
        S_ep, A_ep = batch[:, :, :O].clone(), batch[:, :, O : O + A].clone()
        sm = torch.from_numpy(norms_np[:, :O]).to(self.device).unsqueeze(1)
        ss = torch.from_numpy(norms_np[:, O : 2 * O]).to(self.device).unsqueeze(1)
        ym = torch.from_numpy(norms_np[:, 2 * O : 2 * O + O + 1]).to(self.device).unsqueeze(1)
        ys = torch.from_numpy(norms_np[:, 2 * O + O + 1 :]).to(self.device).unsqueeze(1)
        ns_ep = ((S_ep - sm) / ss).clamp(-10.0, 10.0)
        aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
        m_ep = mlp_fwd_only(aW, ab, alw, alb, ns_ep).clamp(-1.0, 1.0)
        z_ep = A_ep - m_ep
        s0 = torch.from_numpy(s0_next_np.astype(np.float32)).to(self.device).unsqueeze(1)
        h1000 = torch.full((self.D, 1, 1), float(H_EP), device=self.device)
        vW, vb, vlw, vlb = self._unpack_v_all()
        v0_snap = (h1000 * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((((s0 - sm) / ss).clamp(-10.0, 10.0), h1000 / float(H_EP)), dim=-1))).squeeze(-1).squeeze(1).cpu().numpy()
        return dict(
            s0=s0, S_ep=S_ep, z_ep=z_ep, m_ep=m_ep, sm=sm, ss=ss, ym=ym, ys=ys, v0_snap=v0_snap,
            body_P=self.body_P.detach().clone(),
            crit_tr_P=self.crit_tr_P.detach().clone(),
            crit_hd_P=self.crit_hd_P.detach().clone(),
        )

    @torch.no_grad()
    def eval_block_promise(self, snap: dict, norms_now: np.ndarray):
        O, D, W = self.O, self.D, self.W
        sm_now = torch.from_numpy(norms_now[:, :O]).to(self.device).unsqueeze(1)
        ss_now = torch.from_numpy(norms_now[:, O : 2 * O]).to(self.device).unsqueeze(1)
        h1000 = torch.full((D, 1, 1), float(H_EP), device=self.device)
        vW_n, vb_n, vlw_n, vlb_n = self._unpack_v_all()
        v0_now_same = (h1000 * mlp_fwd_only(vW_n, vb_n, vlw_n, vlb_n, torch.cat((((snap["s0"] - sm_now) / ss_now).clamp(-10.0, 10.0), h1000 / float(H_EP)), dim=-1))).squeeze(-1).squeeze(1).cpu().numpy()
        dv0_same = v0_now_same - snap["v0_snap"]

        ns_for_now = ((snap["S_ep"] - sm_now) / ss_now).clamp(-10.0, 10.0)
        aW, ab, alw, alb = self.act_lay.unpack(self.act_P)
        m_now = mlp_fwd_only(aW, ab, alw, alb, ns_for_now).clamp(-1.0, 1.0)
        a_old = (snap["m_ep"] + snap["z_ep"]).clamp(-1.0, 1.0)
        a_new = (m_now + snap["z_ep"]).clamp(-1.0, 1.0)

        bW_o, bb_o, blw_o, blb_o = self.body_lay.unpack(snap["body_P"])
        v_tr_o = snap["crit_tr_P"][:, 0].reshape(D, -1)
        vW_o, vb_o, vlw_o, vlb_o = self.tr_lay.unpack(v_tr_o)
        hd_o = snap["crit_hd_P"].reshape(D, -1)
        vW_o = [*vW_o, hd_o[:, :W].reshape(D, W, 1)]
        vb_o = [*vb_o, hd_o[:, W : W + 1].reshape(D, 1, 1)]

        ns_snap = ((snap["S_ep"] - snap["sm"]) / snap["ss"]).clamp(-10.0, 10.0)
        h_n = (H_EP - 1 - torch.arange(H_EP, device=self.device)).float()[None, :, None].expand(D, H_EP, 1)

        def told(act_in):
            y_h = mlp_fwd_only(bW_o, bb_o, blw_o, blb_o, torch.cat((ns_snap, act_in), dim=-1)) * snap["ys"] + snap["ym"]
            ns_l = ((snap["S_ep"] + y_h[:, :, :O] - snap["sm"]) / snap["ss"]).clamp(-10.0, 10.0)
            v_l = (h_n * mlp_fwd_only(vW_o, vb_o, vlw_o, vlb_o, torch.cat((ns_l, h_n / float(H_EP)), dim=-1))).squeeze(-1)
            return y_h[:, :, O] + v_l

        prom_10 = (told(a_new) - told(a_old)).double().sum(dim=1).cpu().numpy()
        return dv0_same, prom_10


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime()
    torch._dynamo.config.trace_autograd_ops = True
    device = torch.device("cuda")
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("HalfCheetah-v4 only (fixed 1000-turn episodes)")
    if args.run_unit_tests:
        run_startup_float64_checks(device)

    Dh, D, T = args.num_pairs, 2 * args.num_pairs, args.total_timesteps
    n_eps = T // H_EP
    assert T % H_EP == 0
    env = make_mujoco_vector_env(args.env_id, D, num_threads=min(D, args.env_threads), copy=False)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    probe_S_t, probe_A_t, probe_S_np, probe_A_np, probe_meta = load_fixed_probes(Dh, args.num_probes, device)

    t0 = time.perf_counter()
    agent = CombinedSobolevAgent(args, O, A, device)
    print(f"== {args.exp_name} (D={D}: {Dh} plain + {Dh} sobolev, pair_seeds={agent.pair_seeds}, T={T}, u_q={args.u_q}, u_act={args.u_act}, L2=0.0) built & captured in {time.perf_counter() - t0:.1f}s ==", flush=True)

    ts_tag = int(time.time())
    writers = []
    for d in range(D):
        arm = "plain" if d < Dh else "sob"
        copy_i = d % Dh
        w = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_{arm}_c{copy_i}__s{agent.seeds[d]}__{ts_tag}")
        w.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in (vars(args) | {"arm": arm, "copy": copy_i}).items()))
        writers.append(w)

    out_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    stats = RunningStats(D, O)
    timer = PhaseTimer()
    obs = env.reset(seed=agent.seeds)[0].copy()
    acts = agent.first_act(obs)
    # Verify exact turn-0 action parity between plain and sobolev!
    assert float(np.max(np.abs(acts[:Dh] - acts[Dh:]))) == 0.0, "Turn-0 action parity broken"

    hist = {k: np.full((D, n_eps), np.nan, dtype=np.float64) for k in (
        "ret", "v0", "v0_over_ret", "res_rms", "ep_res_rms", "slope_err_rms", "slope_r2",
        "dv_dns_rms", "targ_g_rms", "body_r2_ds", "body_r2_r", "step_size", "g_rms", "rms_move_1k", "act_lim",
    )}
    hist["sigma_18"] = np.full((D, n_eps, O + 1), np.nan, dtype=np.float64)
    block_records = []

    # Item 93 probe storage: every episode body (18 raw) & critic V (h=1000, 500), plus 100-turn snapshots in ep {20, 60, 90, 120}
    probe_body_ep = np.zeros((n_eps, D, args.num_probes, O + 1), dtype=np.float32)
    probe_v_ep = np.zeros((n_eps, D, args.num_probes, 2), dtype=np.float32)
    fine_eps = {20, 60, 90, 120}
    probe_body_fine = {}  # (ep, step_in_ep) -> (D, P, 18) float32

    norms_cur = np.concatenate([np.zeros((D, O)), np.ones((D, O)), np.zeros((D, O + 1)), np.ones((D, O + 1))], axis=1).astype(np.float32)
    s0_ep = obs.copy()
    v0_ep = agent.eval_start_v0(s0_ep, norms_cur)
    prev_act_P = None
    prev_norms = None
    block_snap = None
    block_snap_ep = -1

    ep_ret = np.zeros(D, dtype=np.float64)
    at_lim = np.zeros(D, dtype=np.int64)
    t_loop0 = time.perf_counter()

    for t in range(1, T + 1):
        with timer.span("env", use_cuda=False):
            here, pay, term, trunc, info = env.step(acts)
            assert not np.any(term)
            done = bool(trunc[0])
            assert done == (t % H_EP == 0)
            after = np.stack(info["final_observation"]) if done else here
        with timer.span("host", use_cuda=False):
            y = np.concatenate([after - obs, pay[:, None]], axis=1).astype(np.float32)
            at_lim += np.count_nonzero(np.abs(acts) >= 0.999, axis=1)
            row_np = np.concatenate([obs, acts, after, y], axis=1).astype(np.float32)
            norms_cur = stats.update(np.concatenate([obs, y], axis=1))
            obs = here.copy()
        with timer.span("update", use_cuda=False):
            acts = agent.step_turn(row_np, here.astype(np.float32), norms_cur)

        ep_ret += pay

        # Item 93: fine 100-turn body probe snapshots during episodes 20, 60, 90, 120 (zero impact on turn graph)
        cur_ep = (t - 1) // H_EP
        if cur_ep in fine_eps and (t % 100 == 0):
            probe_body_fine[(cur_ep, t - cur_ep * H_EP)] = agent.eval_probes_body(probe_S_t, probe_A_t, norms_cur)

        if done:
            ep = (t // H_EP) - 1
            ep_start = ep * H_EP
            sums = agent.ep_sums.cpu().numpy() / float(H_EP)
            agent.ep_sums.zero_()
            sig_now = agent.ema_var.sqrt().cpu().numpy()
            diag = agent.eval_episode_diagnostics(ep_start, norms_cur)

            # Item 93: end-of-episode probes (raw body + critic V at h=1000, 500)
            probe_body_ep[ep] = agent.eval_probes_body(probe_S_t, probe_A_t, norms_cur)
            probe_v_ep[ep] = agent.eval_probes_v(probe_S_t, norms_cur)

            # Actor 1k-turn RMS move
            move_1k = np.zeros(D, dtype=np.float64)
            if prev_act_P is not None:
                with torch.no_grad():
                    S_ep = agent.life[:, ep_start : ep_start + H_EP, :O]
                    sm_n = torch.from_numpy(norms_cur[:, :O]).to(device).unsqueeze(1)
                    ss_n = torch.from_numpy(norms_cur[:, O : 2 * O]).to(device).unsqueeze(1)
                    aW_n, ab_n, alw_n, alb_n = agent.act_lay.unpack(agent.act_P)
                    m_new = mlp_fwd_only(aW_n, ab_n, alw_n, alb_n, ((S_ep - sm_n) / ss_n).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
                    sm_p = torch.from_numpy(prev_norms[:, :O]).to(device).unsqueeze(1)
                    ss_p = torch.from_numpy(prev_norms[:, O : 2 * O]).to(device).unsqueeze(1)
                    aW_p, ab_p, alw_p, alb_p = agent.act_lay.unpack(prev_act_P)
                    m_old = mlp_fwd_only(aW_p, ab_p, alw_p, alb_p, ((S_ep - sm_p) / ss_p).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
                    move_1k = (m_new - m_old).square().mean(dim=(1, 2)).sqrt().cpu().numpy()
            prev_act_P = agent.act_P.detach().clone()
            prev_norms = norms_cur.copy()

            # 10-ep block evaluation (ii), strictly causal at boundaries t = 10k -> 20k -> ...
            if block_snap is not None and ep == block_snap_ep + 10:
                dv0_same, prom_10 = agent.eval_block_promise(block_snap, norms_cur)
                block_records.append(dict(ep_from=block_snap_ep + 1, ep_to=ep + 1, dv0_same=dv0_same, prom_10=prom_10))
                for d in range(D):
                    writers[d].add_scalar("block10/dv0_same", float(dv0_same[d]), t)
                    writers[d].add_scalar("block10/prom_10", float(prom_10[d]), t)
            if (ep + 1) % 10 == 0 and t < T:
                block_snap = agent.snapshot_for_block(obs, ep_start, norms_cur)
                block_snap_ep = ep

            v0_rat = v0_ep / np.maximum(np.abs(ep_ret), 100.0)
            lim_f = at_lim / float(H_EP * A)
            hist["ret"][:, ep] = ep_ret
            hist["v0"][:, ep] = v0_ep
            hist["v0_over_ret"][:, ep] = v0_rat
            hist["res_rms"][:, ep] = sums[:, 0]
            hist["ep_res_rms"][:, ep] = diag["ep_res_rms"]
            hist["slope_err_rms"][:, ep] = diag["ep_serr_rms"]
            hist["slope_r2"][:, ep] = diag["ep_slope_r2"]
            hist["dv_dns_rms"][:, ep] = diag["ep_dv_rms"]
            hist["targ_g_rms"][:, ep] = diag["ep_tg_rms"]
            hist["body_r2_ds"][:, ep] = diag["body_r2_ds"]
            hist["body_r2_r"][:, ep] = diag["body_r2_r"]
            hist["step_size"][:, ep] = sums[:, 2]
            hist["g_rms"][:, ep] = sums[:, 1]
            hist["rms_move_1k"][:, ep] = move_1k
            hist["act_lim"][:, ep] = lim_f
            hist["sigma_18"][:, ep, :] = sig_now

            elapsed = time.perf_counter() - t_loop0
            sps_per_life = t / max(elapsed, 1e-6)
            timing = timer.summary()
            for d in range(D):
                log = writers[d].add_scalar
                log("charts/episodic_return", float(ep_ret[d]), t)
                log("charts/episodic_length", float(H_EP), t)
                log("charts/total_return", float(np.nansum(hist["ret"][d, : ep + 1])), t)
                log("charts/SPS", float(sps_per_life), t)
                log("value/v0", float(v0_ep[d]), t)
                log("value/v0_over_ret", float(v0_rat[d]), t)
                log("value/res_rms", float(sums[d, 0]), t)
                log("value/ep_res_rms", float(diag["ep_res_rms"][d]), t)
                log("value/slope_err_rms", float(diag["ep_serr_rms"][d]), t)
                log("value/slope_r2_medc", float(diag["ep_slope_r2"][d]), t)
                log("value/dv_dns_rms", float(diag["ep_dv_rms"][d]), t)
                log("value/targ_g_rms", float(diag["ep_tg_rms"][d]), t)
                log("value/sig0", float(sig_now[d, 0]), t)
                log("value/sig_slope_med", float(np.median(sig_now[d, 1:])), t)
                log("value/sig_slope_max", float(np.max(sig_now[d, 1:])), t)
                log("value/body_r2_ds", float(diag["body_r2_ds"][d]), t)
                log("value/body_r2_r", float(diag["body_r2_r"][d]), t)
                log("actor/step_size", float(sums[d, 2]), t)
                log("actor/g_rms", float(sums[d, 1]), t)
                log("actor/rms_move_1k", float(move_1k[d]), t)
                log("actor/act_at_limit", float(lim_f[d]), t)
                for phase, x in timing.items():
                    log(f"timing/{phase}_s", x["total_s"], t)

            if ep in (0, 1, 2, 4, 9) or (ep + 1) % 5 == 0 or ep == n_eps - 1:
                tot_k = np.nansum(hist["ret"][:, : ep + 1], axis=1) / 1000.0
                rp, rs = ep_ret[:Dh], ep_ret[Dh:]
                print(
                    f"ep {ep:3d} (t={t:6d}) | PLAIN med={np.median(rp):+5.0f} ({tot_k[:Dh].mean():5.1f}k, V0/R={np.median(v0_rat[:Dh]):.2f}, sR2={np.median(diag['ep_slope_r2'][:Dh]):+.2f}, dV={np.median(diag['ep_dv_rms'][:Dh]):4.1f}) "
                    f"| SOB med={np.median(rs):+5.0f} ({tot_k[Dh:].mean():5.1f}k, V0/R={np.median(v0_rat[Dh:]):.2f}, sR2={np.median(diag['ep_slope_r2'][Dh:]):+.2f}, dV={np.median(diag['ep_dv_rms'][Dh:]):4.1f}, sig0={np.median(sig_now[Dh:,0]):4.1f}) "
                    f"| {elapsed:5.1f}s ({sps_per_life:.0f} t/s, {D*sps_per_life:.0f} agg)",
                    flush=True,
                )

            if ep in (49, n_eps - 1):
                torch.save(
                    {
                        "ep": ep, "step": t, "args": vars(args), "pair_seeds": agent.pair_seeds,
                        "act_P": agent.act_P.cpu(), "body_P": agent.body_P.detach().cpu(),
                        "crit_tr_P": agent.crit_tr_P.detach().cpu(), "crit_hd_P": agent.crit_hd_P.detach().cpu(),
                        "norms": norms_cur.copy(), "ema_var": agent.ema_var.cpu(),
                    },
                    os.path.join(out_dir, f"ckpt_ep{ep:03d}.pt"),
                )

            timer.reset()
            ep_ret[:] = 0.0
            at_lim[:] = 0
            if t < T:
                s0_ep = obs.copy()
                v0_ep = agent.eval_start_v0(s0_ep, norms_cur)

    # Attach strictly causal real rises to block_records & save all metrics + probes
    for rec in block_records:
        ef, et = rec["ep_from"], rec["ep_to"]
        rec["real_dr_ep"] = hist["ret"][:, et] - hist["ret"][:, ef] if et < n_eps else np.full(D, np.nan)
        rec["real_dr_blk10"] = (hist["ret"][:, et : et + 10].mean(axis=1) - hist["ret"][:, ef : ef + 10].mean(axis=1)) if et + 10 <= n_eps else np.full(D, np.nan)

    tot_rets = hist["ret"].sum(axis=1)
    late_start = max(0, n_eps - 50)
    late50 = hist["ret"][:, late_start:].mean(axis=1)
    stuck_p, stuck_s = int((late50[:Dh] < 2500.0).sum()), int((late50[Dh:] < 2500.0).sum())

    torch.save(
        {"args": vars(args), "pair_seeds": agent.pair_seeds, "hist": hist, "block_records": block_records,
         "tot_rets": tot_rets, "late50": late50, "stuck_plain": stuck_p, "stuck_sob": stuck_s},
        os.path.join(out_dir, "metrics.pt"),
    )
    torch.save(
        {"probe_S": probe_S_np, "probe_A": probe_A_np, "probe_meta": probe_meta,
         "body_ep": probe_body_ep, "v_ep": probe_v_ep, "body_fine": probe_body_fine},
        os.path.join(out_dir, "probes.pt"),
    )

    # Paired final summary
    tp, ts = tot_rets[:Dh], tot_rets[Dh:]
    lp, ls = late50[:Dh], late50[Dh:]
    print(f"\n=== FINAL PAIRED SUMMARY: {args.exp_name} (D={D}: {Dh} plain + {Dh} sobolev, T={T}, {time.perf_counter() - t_loop0:.1f}s) ===", flush=True)
    print(f"  total return (k): plain   mean={tp.mean()/1e3:6.1f} ± {tp.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tp)/1e3:6.1f}) | {[round(x/1e3, 1) for x in tp]}", flush=True)
    print(f"                    sobolev mean={ts.mean()/1e3:6.1f} ± {ts.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(ts)/1e3:6.1f}) | {[round(x/1e3, 1) for x in ts]}", flush=True)
    if np.all(tp > 0) and np.all(ts > 0):
        lr = np.log(ts / tp)
        m_lr, se_lr = float(lr.mean()), float(lr.std(ddof=1) / Dh ** 0.5)
        t_lr = m_lr / max(se_lr, 1e-12)
        verdict = "SOBOLEV > PLAIN (> +2 SE)" if t_lr > 2.0 else ("PLAIN > SOBOLEV (< -2 SE)" if t_lr < -2.0 else "UNDECIDED (within 2 SE)")
        print(f"  log(tot_sob/tot_plain): {m_lr:+.3f} ± {se_lr:.3f} (med {np.median(lr):+.3f}) | t={t_lr:+.2f} | exp={np.exp(m_lr):.3f}x | sob>plain {(ts>tp).sum()}/{Dh} | VERDICT: {verdict}", flush=True)
    else:
        bad = [i for i in range(Dh) if not (tp[i] > 0 and ts[i] > 0)]
        good = [i for i in range(Dh) if tp[i] > 0 and ts[i] > 0]
        diff_t = ts - tp
        m_dt, se_dt = float(diff_t.mean()), float(diff_t.std(ddof=1) / Dh ** 0.5)
        print(f"  log(tot_sob/tot_plain): UNDEFINED on {len(bad)}/{Dh} pair(s) {bad} (non-positive total return); all-pairs diff = {m_dt/1e3:+.1f} ± {se_dt/1e3:.1f}k, sob>plain {(ts>tp).sum()}/{Dh}", flush=True)
        if len(good) >= 2:
            lr_g = np.log(ts[good] / tp[good])
            print(f"    (on {len(good)}/{Dh} positive pairs only — biased by omitting {bad}: {lr_g.mean():+.3f} ± {lr_g.std(ddof=1)/len(good)**0.5:.3f})", flush=True)
    print(f"  late-50 ({late_start}..{n_eps-1}): plain mean={lp.mean():+6.0f} (med {np.median(lp):+6.0f}, stuck {stuck_p}/{Dh}) | sob mean={ls.mean():+6.0f} (med {np.median(ls):+6.0f}, stuck {stuck_s}/{Dh})", flush=True)

    # Item 93 quick summary: squared net move minus summed squared moves on body_ep (ep 0 -> n_eps-1)
    for arm_name, sl in (("plain  ", slice(0, Dh)), ("sobolev", slice(Dh, D))):
        yb = probe_body_ep[:, sl, :, :].astype(np.float64)  # (E, Dh, P, 18)
        net_sq = np.square(yb[-1] - yb[0]).sum(axis=(1, 2))  # (Dh,)
        step_sq = np.square(np.diff(yb, axis=0)).sum(axis=(0, 2, 3))
        diff93 = net_sq - step_sq
        print(f"  item93 body (all {args.num_probes} probes, ep 0->{n_eps-1}) [{arm_name}]: net^2 - sum_step^2 med={np.median(diff93):+.1f} (mean {diff93.mean():+.1f}) | net^2 med={np.median(net_sq):.1f}, sum_step^2 med={np.median(step_sq):.1f}", flush=True)

    print(f"  Saved metrics & probes to {out_dir}", flush=True)
    for w in writers:
        w.close()
    env.close()


if __name__ == "__main__":
    main()
