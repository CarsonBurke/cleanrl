"""Live every-turn Direct-Q chain (Q_1..Q_30, no body model) paired against one_life_sobolev_v2's plain arm (Lead 37cb8fd2, 5f2f4758, ee34c5c2, 2ea0351d).

SCOPE / EMERGENCE NOTE (Lead 5f2f4758):
  The true objective is all the pay left in the life. H = 30, a separate Q net per reach, act noise = 0.1,
  target copy rate alpha_turn = 0.10, u_q_dq = 1, and the priced actor step (delay=1000, lag=100) are ALL
  set by hand. This run tests the Direct-Q critic lesson inside a real changing life; it is NOT a proposal
  for the final agent. End-of-life fresh-episode grading (grade_live_direct_q_v1.py) separately measures
  both final critic slope accuracy at k=30/100 AND the cut-off tail E[s_0 * (pay turns 31..100)] (item 176).

Method & exact pairing against 50076's saved plain arm (seeds 1..8, 100,000 turns/life):
  - Runs Dh = 8 independent lives (seeds 1..8) with BIT-IDENTICAL birth actor weights (s+500), env reset
    seeds (1..8), turn-0 action noise (s+9999), and per-turn exploration/actor RNG streams (s+1000: draws,
    row_noise, act_noise) as 50076's saved plain arm (/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2).
    Reusing 50076's saved plain runs avoids re-running plain and cuts GPU turn time to ~4.0 ms/turn (~7 min).
  - ONE change: critic and actor lesson (no body model, no Sobolev lanes, no probes).
  - Critic: H = 30 dedicated 3x256 LayerNorm+SiLU Q nets Q_1..Q_30 per life (D_q = 8 x 30 = 240 lanes batched
    in ONE FlatLayout tensor, zero_last=True, L2=0.0, Adam lr=3e-4, max_grad_norm_q=10.0, B=256, TF32).
    * Independent per-reach replay draws each turn (Lead 2ea0351d; item 177 extended), slot 0 = newest row n-1.
    * M_NEXT = 1 fresh next-act draw a' = clip(actor(s') + 0.1*z, -1, 1) under today's actor (supported by 2x2
      ablation 50148-50150: M=8 vs M=1 effect was +.005/.003 cos, indistinguishable from 0).
    * Target for reach h: Y_1 = r, Y_h = r + Q_targ_{h-1}(s', a') for h = 2..H, using slowly moving target
      copies Q_targ updated once per turn: Q_targ <- (1 - alpha_turn) Q_targ + alpha_turn Q.
    * Strictly lived rows only (zero simulator or model rollouts).
  - Actor: EXACT same priced-step scout/lag actor as plain (delay=1000, lag=100, u_act=2, lr_act=3e-4,
    max_grad_norm=0.5), with g_a = d Q_targ_H(ns, u) / d u * 1_{|u_raw|<1} directly (no body model).

Principled derivation of copy speed alpha_turn = 0.10 (Item 177, Astra / Lead ee34c5c2):
  - Empirical single-head learning share on 50k real HalfCheetah rows (profile_direct_q_v2, job 50153):
      at u_q_dq = 1, lr = 3e-4, B = 256 -> 1/e relaxation tau_opt = 13 turns -> eta_turn = 0.077.
      (Each of the 30 dedicated nets still receives 100,000 updates over the life, 83x more than item 175's
      1,200/stage, while running in ~7 min vs 22+ min at u_q_dq = 4.)
  - By Item 177, mean age of what enters the lowest head (h=1) when it arrives at the top (h=30) is:
      Age_29 = 30 * (1 - eta_turn) / eta_turn + 29 / alpha_turn turns.
      Head optimization lag = 30 * 12 = 360 turns (0.36 ep).
      With alpha_turn = 0.10/turn (19-turn EMA smoothing window per hop, matching head lag ~360t):
        Copy lag = 29 / 0.10 = 290 turns (0.29 ep) -> Total lowest-head mean age = 650 turns (0.65 ep).
      (At alpha = 0.01 copy lag alone would be 2,900 turns; at 0.001, 29,000 turns.)
  - Drift spanned by 0.65 ep (Item 171 linear-path reference): at 1 ep KL/turn = .002-.016 (bound valid
    122-962 turns >> 30; item 152 10-turn worth moved <= .04), at 5 ep KL/turn = .05-.39. At 0.65 ep
    quadratic KL scales by ~0.42x (.0008-.007/turn), well within the valid regime. Independent per-reach
    draws (2ea0351d) let per-head noise average out along the chain so alpha_turn = 0.10 is safe.

SET BY HAND (explicitly labelled):
  H = 30, q_width = 256 (3x256 LN+SiLU per reach), act_width = 128, act_std = 0.1, batch_size = 256,
  u_q_dq = 1, u_act = 2, lr_q = 3e-4, lr_act = 3e-4, alpha_turn = 0.10, M_NEXT = 1,
  delay = 1000.0, lag = 100.0, max_grad_norm_q = 10.0, max_grad_norm_other = 0.5.

Fixed reading rule (Lead 37cb8fd2, 8 paired lives seeds 1..8, T = 100,000, fixed BEFORE running):
  - Primary: mean over i=0..7 of log(total_directq_i / total_plain_i) with SE across the 8 pairs.
    Claim a win/loss ONLY beyond 2 SE (SE ~ 0.22 -> needs ~+50% or -35%; within 2 SE = undecided).
    Print all 8 lives individually and report any non-positive total return plainly.
  - Early-cull rule: cancel early if Q_30 diverges (NaN/Inf or > 1e5) or trails plain by > 2x in >= 7/8 pairs past ep 40.
  - End-of-life critic + cut-tail check (grade_live_direct_q_v1.py): direct Q_30 fresh-episode eq_cos >= 0.50
    confirms critic works live; report ||g_{31..100}|| / ||g_{30}|| and cos(g_{30}, g_{31..100}) on both arms.

Pre-registered guesses (Neon, fixed BEFORE running):
  - Pay: mean log(tot_dq / tot_plain) in [+0.20, +0.60] (mean total 450k-650k vs plain 365k, late-50 median
    5,500-8,500 vs plain 4,050; 60% > +2 SE, 35% undecided positive, 5% worse).
  - Final critic (fresh k=30): Direct-Q eq_cos in [0.55, 0.80], eq_mends in [0.35, 0.70] (85% far above plain).
  - Cut-tail 31..100: ||g_{31..100}|| / ||g_{30}|| in [0.8, 2.2] with cos(g_{30}, g_{31..100}) in [+0.30, +0.75] (70%).
  - Wall time: 6.5-8.5 minutes total.

Usage:
  .venv/bin/python -u cleanrl/one_life_direct_q_v1.py --exp-name one_life_direct_q_v1 --total-timesteps 100000 --seed 1
"""
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import tyro
from torch.utils.tensorboard import SummaryWriter

torch._dynamo.config.trace_autograd_ops = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl.one_life_sobolev_v1 import BatchMLP, Box, H_EP, RunningStats  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.timing import PhaseTimer  # noqa: E402

CHUNK = 1024
CHUNK_Q = 256
PLAIN_REF_DIR = "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2"


@dataclass
class Args:
    exp_name: str = "one_life_direct_q_v1"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    num_lives: int = 8
    """paired lives seeds [seed .. seed+num_lives-1] matching 50076 plain arm"""
    env_threads: int = 4
    total_timesteps: int = 100000
    reach_h: int = 30
    """SET BY HAND: fixed reach H = 30"""
    act_std: float = 0.1
    batch_size: int = 256
    u_q_dq: int = 1
    """critic updates per turn across all H=30 dedicated Q nets (SET BY HAND; 100k updates/head/life)"""
    u_act: int = 2
    lr_q: float = 3e-4
    lr_act: float = 3e-4
    q_width: int = 256
    act_width: int = 128
    alpha_turn: float = 0.10
    """target copy share per turn (derived via Item 177: Age_29 = 360 + 290 = 650t = 0.65 ep)"""
    max_grad_norm_q: float = 10.0
    max_grad_norm_other: float = 0.5
    delay: float = 1000.0
    lag: float = 100.0
    plain_ref_dir: str = PLAIN_REF_DIR
    save_dir: str = "/var/tmp/oab/neon/one_life_direct_q_v1"
    run_unit_tests: bool = True


def run_startup_checks(device: torch.device, H: int):
    """Verify float64 exactness of d Q_H / d u vs finite differences and Q_1..Q_H target shift indexing."""
    O, A, W, Dh, B = 17, 6, 32, 2, 8
    Dq = Dh * H
    lay = FlatLayout(O + A, (W, W, W), 1)
    q_m = BatchMLP(Dq, O + A, (W, W, W), 1, list(range(1, Dq + 1)), zero_last=False, last_gain=0.3, device=device, dtype=torch.float64)
    q_P = lay.pack_from_batch_mlp(q_m)

    # 1. Exact d Q_H / d u check against central finite differences
    qH = q_P.view(Dh, H, -1)[:, H - 1].contiguous()
    ns = torch.randn(Dh, B, O, device=device, dtype=torch.float64)
    u = torch.randn(Dh, B, A, device=device, dtype=torch.float64).clamp(-0.9, 0.9)
    _, dq = mlp_fwd_and_bwd_input(*lay.unpack(qH), torch.cat((ns, u), -1), torch.ones(Dh, B, 1, device=device, dtype=torch.float64))
    g_ana = dq[:, :, O:]
    eps = 1e-6
    g_fd = torch.zeros_like(g_ana)
    for k in range(A):
        du = torch.zeros_like(u); du[:, :, k] = eps
        qp = mlp_fwd_only(*lay.unpack(qH), torch.cat((ns, u + du), -1)).squeeze(-1)
        qm = mlp_fwd_only(*lay.unpack(qH), torch.cat((ns, u - du), -1)).squeeze(-1)
        g_fd[:, :, k] = (qp - qm) / (2.0 * eps)
    err_fd = float((g_ana - g_fd).abs().max().item())
    assert err_fd < 1e-6, f"dQ_H/du FD check failed: max err={err_fd}"

    # 2. Target indexing check: h=0 (reach 1) gets r only; reach h (idx h-1) gets r + Q_targ_{h-1}(s', a')
    rq = torch.randn(Dh, H, B, device=device, dtype=torch.float64)
    sn = torch.randn(Dh, H - 1, B, O, device=device, dtype=torch.float64)
    an = torch.randn(Dh, H - 1, B, A, device=device, dtype=torch.float64).clamp(-1, 1)
    qt_sub = q_P.view(Dh, H, -1)[:, : H - 1].reshape(Dh * (H - 1), -1)
    qn = mlp_fwd_only(*lay.unpack(qt_sub), torch.cat((sn, an), -1).reshape(Dh * (H - 1), B, O + A)).view(Dh, H - 1, B)
    yq = rq + torch.cat((torch.zeros(Dh, 1, B, device=device, dtype=torch.float64), qn), dim=1)
    assert float((yq[:, 0] - rq[:, 0]).abs().max().item()) == 0.0
    for h_i in (1, H // 2, H - 1):
        ref = rq[:, h_i] + mlp_fwd_only(*lay.unpack(q_P.view(Dh, H, -1)[:, h_i - 1].contiguous()), torch.cat((sn[:, h_i - 1], an[:, h_i - 1]), -1)).squeeze(-1)
        assert float((yq[:, h_i] - ref).abs().max().item()) < 1e-12
    print(f"[CHECK] Startup float64 checks passed: max|dQ_H/du - FD|={err_fd:.2e}, Q_1..Q_{H} target shift exact (0.00)", flush=True)


class DirectQAgent:
    """Dh = 8 lives running Direct-Q chain Q_1..Q_H (Dh*H batched lanes) inside ONE captured CUDA graph."""

    def __init__(self, args: Args, obs_dim: int, act_dim: int, device: torch.device):
        self.args = args
        self.Dh = args.num_lives
        self.H = args.reach_h
        self.Dq = self.Dh * self.H
        self.O, self.A, self.W, self.B = obs_dim, act_dim, args.q_width, args.batch_size
        self.device = device
        Dh, H, Dq, O, A, W, AW = self.Dh, self.H, self.Dq, self.O, self.A, self.W, args.act_width

        self.seeds = [args.seed + i for i in range(Dh)]
        # Distinct seeds per (life, reach) for Q_1..Q_H; exact paired actor birth seeds s+500 matching 50076 plain!
        q_seeds = [s + 600 + 37 * h for s in self.seeds for h in range(H)]
        q_m = BatchMLP(Dq, O + A, (W, W, W), 1, q_seeds, zero_last=True, device=device)
        act_m = BatchMLP(Dh, O, (AW, AW), A, [s + 500 for s in self.seeds], zero_last=False, last_gain=0.05, device=device)

        self.q_lay = FlatLayout(O + A, (W, W, W), 1)
        self.act_lay = FlatLayout(O, (AW, AW), A)

        self.q_P = self.q_lay.pack_from_batch_mlp(q_m).requires_grad_(True)
        self.q_targ_P = self.q_P.detach().clone()
        self.act_P = self.act_lay.pack_from_batch_mlp(act_m)
        self.sc_P = self.act_P.clone().requires_grad_(True)

        self.q_m1, self.q_m2 = torch.zeros_like(self.q_P), torch.zeros_like(self.q_P)
        self.sc_m1, self.sc_m2 = torch.zeros_like(self.sc_P), torch.zeros_like(self.sc_P)
        self.pow_q = torch.ones(2, device=device)
        self.pow_a = torch.ones(2, device=device)

        # Replay buffer (s, a, sn, r) -> row_dim = 2*O + A + 1
        self.row_dim = 2 * O + A + 1
        self.life = torch.zeros(Dh, args.total_timesteps, self.row_dim, device=device, dtype=torch.float32)
        self.l2 = torch.arange(Dh, device=device)[:, None]
        self.l3 = torch.arange(Dh, device=device)[:, None, None]

        # Pinned host staging: [row(2O+A+1), here(O), s_mean(O), s_std(O), n_f(1)]
        self.in_dim = self.row_dim + 3 * O + 1
        self.host_in = torch.zeros(Dh, self.in_dim, pin_memory=True, dtype=torch.float32)
        self.dev_in = torch.zeros(Dh, self.in_dim, device=device, dtype=torch.float32)
        self.host_out = torch.zeros(Dh, A, pin_memory=True, dtype=torch.float32)
        self.dev_out = torch.zeros(Dh, A, device=device, dtype=torch.float32)

        self.slopes = torch.zeros(Dh, 2, device=device, dtype=torch.float32)
        # Per-episode accumulators: [q1_res_rms, qH_res_rms, qH_mean, g_rms, step_size]
        self.ep_sums = torch.zeros(Dh, 5, device=device, dtype=torch.float64)

        # Exact paired RNGs (s+1000) matching 50076 plain draw order, PLUS separate RNGs (s+20000) for reaches 2..H & z_nx!
        self.rngs_pair = [torch.Generator(device=device).manual_seed(s + 1000) for s in self.seeds]
        self.rngs_q = [torch.Generator(device=device).manual_seed(s + 20000) for s in self.seeds]
        # 50076 plain drew 4+2=6 slots of draws, 2 slots of row_noise, 1 slot of act_noise per turn from rngs_pair!
        self.draws_pair = torch.empty(CHUNK, 6, Dh, args.batch_size, device=device, dtype=torch.int32)
        self.row_noise = torch.empty(CHUNK, args.u_act, Dh, args.batch_size, A, device=device, dtype=torch.float32)
        self.act_noise = torch.empty(CHUNK, Dh, A, device=device, dtype=torch.float32)
        # Independent per-reach draws for all H reaches & next-act noise for H-1 reaches (Lead 2ea0351d!)
        self.draws_q = torch.empty(CHUNK_Q, args.u_q_dq, Dh, H, args.batch_size, device=device, dtype=torch.int32)
        self.z_nx = torch.empty(CHUNK_Q, args.u_q_dq, Dh, H - 1, args.batch_size, A, device=device, dtype=torch.float32)
        self.turn_count = 0

        opts = {"triton.cudagraphs": False}
        self._one_q_step = torch.compile(self._one_q_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._one_a_step = torch.compile(self._one_a_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._tail_step = torch.compile(self._tail_step_raw, fullgraph=True, dynamic=False, options=opts)

        # Warmup & capture turn() into ONE CUDA graph
        self.host_in[:, -1] = 1.0
        self.host_in[:, self.row_dim + 2 * O : self.row_dim + 3 * O] = 1.0  # s_std = 1
        self.draw_chunk_pair()
        self.draw_chunk_q()
        all_state = [
            self.q_P, self.q_targ_P, self.act_P, self.sc_P,
            self.q_m1, self.q_m2, self.sc_m1, self.sc_m2,
            self.pow_q, self.pow_a, self.life, self.dev_in, self.dev_out, self.slopes, self.ep_sums,
        ]
        self.graph = capture_steps([self.turn], optimizers=[], state_tensors=all_state, warmup=3)[0]
        torch.cuda.synchronize()
        self.rngs_pair = [torch.Generator(device=device).manual_seed(s + 1000) for s in self.seeds]
        self.rngs_q = [torch.Generator(device=device).manual_seed(s + 20000) for s in self.seeds]
        self.turn_count = 0
        self.host_in.zero_()
        self.host_out.zero_()

    def draw_chunk_pair(self):
        # Exact same 3 RNG calls on rngs_pair as 50076 plain so act_noise, row_noise, and actor draws are BIT-IDENTICAL!
        for i, rng in enumerate(self.rngs_pair):
            self.draws_pair[:, :, i, :].random_(generator=rng)
            self.row_noise[:, :, i, :, :].normal_(generator=rng)
            self.act_noise[:, i, :].normal_(generator=rng)

    def draw_chunk_q(self):
        for i, rng in enumerate(self.rngs_q):
            self.draws_q[:, :, i, :, :].random_(generator=rng)
            self.z_nx[:, :, i, :, :, :].normal_(generator=rng)

    def _one_q_step_raw(self, idx_q, z_n, s_mean, s_std):
        args, Dh, H, Dq, O, A, B = self.args, self.Dh, self.H, self.Dq, self.O, self.A, self.B
        batch = self.life[self.l3, idx_q]  # (Dh, H, B, 2O+A+1)
        sq = batch[:, :, :, :O]
        aq = batch[:, :, :, O : O + A]
        snq = batch[:, 1:, :, O + A : 2 * O + A]  # reaches h=2..H only!
        rq = batch[:, :, :, 2 * O + A]

        sm4 = s_mean.unsqueeze(1)  # (Dh, 1, 1, O)
        ss4 = s_std.unsqueeze(1)
        nsq = ((sq - sm4) / ss4).clamp(-10.0, 10.0)
        nsnq = ((snq - sm4) / ss4).clamp(-10.0, 10.0)

        self.pow_q[0].mul_(0.9)
        self.pow_q[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - self.pow_q[0])
        b2_inv_s = torch.rsqrt(1.0 - self.pow_q[1])

        with torch.no_grad():
            mu_n = mlp_fwd_only(*self.act_lay.unpack(self.act_P), nsnq.reshape(Dh, (H - 1) * B, O)).clamp(-1.0, 1.0).view(Dh, H - 1, B, A)
            an = (mu_n + args.act_std * z_n).clamp(-1.0, 1.0)
            xn_q = torch.cat((nsnq, an), dim=-1).reshape(Dh * (H - 1), B, O + A)
            qt_sub = self.q_targ_P.view(Dh, H, -1)[:, : H - 1].reshape(Dh * (H - 1), -1)
            qn = mlp_fwd_only(*self.q_lay.unpack(qt_sub), xn_q).view(Dh, H - 1, B)
            yq = (rq + torch.cat((torch.zeros(Dh, 1, B, device=self.device), qn), dim=1)).reshape(Dq, B)

        xq = torch.cat((nsq, aq), dim=-1).reshape(Dq, B, O + A)
        pq = mlp_fwd_only(*self.q_lay.unpack(self.q_P), xq).squeeze(-1)
        err = pq - yq
        loss_q = 0.5 * err.square().mean(dim=1).sum()
        (gq,) = torch.autograd.grad(loss_q, (self.q_P,))
        with torch.no_grad():
            adam_flat_1(self.q_P, gq, self.q_m1, self.q_m2, b1_inv, b2_inv_s, args.lr_q, args.max_grad_norm_q)
            err_v = err.detach().view(Dh, H, B)
            q1_rms = err_v[:, 0].square().mean(dim=1).sqrt()
            qH_rms = err_v[:, H - 1].square().mean(dim=1).sqrt()
            qH_mean = pq.detach().view(Dh, H, B)[:, H - 1].mean(dim=1)
        return q1_rms, qH_rms, qH_mean

    def _one_a_step_raw(self, idx_a, e_a, step, s_mean, s_std):
        args, Dh, H, O, B = self.args, self.Dh, self.H, self.O, self.B
        s_a = self.life[self.l2, idx_a][:, :, :O]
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
            qH = self.q_targ_P.view(Dh, H, -1)[:, H - 1].contiguous()
            _, dq = mlp_fwd_and_bwd_input(*self.q_lay.unpack(qH), torch.cat((ns_a, u_cl), dim=-1), torch.ones(Dh, B, 1, device=self.device))
            g_a = dq[:, :, O:] * (u_raw.abs() < 1.0).float()

        sW, sb, slw, slb = self.act_lay.unpack(self.sc_P)
        scouted = Box.apply(mlp_fwd_only(sW, sb, slw, slb, ns_a))
        d_a = scouted - m_a
        loss_s = (0.5 * d_a.square() - step[:, None, None] * g_a * d_a).sum(dim=-1).mean(dim=1).sum()
        (g_sc,) = torch.autograd.grad(loss_s, (self.sc_P,))
        with torch.no_grad():
            adam_flat_1(self.sc_P, g_sc, self.sc_m1, self.sc_m2, b1_inv, b2_inv_s, args.lr_act, args.max_grad_norm_other)
        return g_a.square().mean(dim=(1, 2))

    def _tail_step_raw(self, q1_rms, qH_rms, qH_mean, now_g2, step, here, s_mean, s_std, act_noise_k):
        args = self.args
        with torch.no_grad():
            self.q_targ_P.lerp_(self.q_P.detach(), args.alpha_turn)
            self.slopes[:, 0].add_(now_g2)
            self.slopes[:, 1].copy_(now_g2)
            self.act_P.lerp_(self.sc_P.detach(), 1.0 / args.lag)
            ns_h = ((here.unsqueeze(1) - s_mean) / s_std).clamp(-10.0, 10.0)
            m_h = mlp_fwd_only(*self.act_lay.unpack(self.act_P), ns_h).squeeze(1).clamp(-1.0, 1.0)
            self.dev_out.copy_((m_h + args.act_std * act_noise_k).clamp(-1.0, 1.0))
            self.ep_sums[:, 0].add_(q1_rms)
            self.ep_sums[:, 1].add_(qH_rms)
            self.ep_sums[:, 2].add_(qH_mean)
            self.ep_sums[:, 3].add_(now_g2.sqrt())
            self.ep_sums[:, 4].add_(step)

    def turn(self):
        args, O = self.args, self.O
        self.dev_in.copy_(self.host_in, non_blocking=True)
        row = self.dev_in[:, : self.row_dim]
        here = self.dev_in[:, self.row_dim : self.row_dim + O]
        s_mean = self.dev_in[:, self.row_dim + O : self.row_dim + 2 * O].unsqueeze(1)
        s_std = self.dev_in[:, self.row_dim + 2 * O : self.row_dim + 3 * O].unsqueeze(1)
        n_f = self.dev_in[0, -1]
        n = n_f.long()
        n_m1_1d = (n - 1).unsqueeze(0)
        k_1d = ((n - 1) % CHUNK).unsqueeze(0)
        kq_1d = ((n - 1) % CHUNK_Q).unsqueeze(0)
        self.life.index_copy_(1, n_m1_1d, row.unsqueeze(1))

        # Exact paired actor draws (slots 4..5 of draws_pair match 50076 plain's at_a!)
        draws_p_k = self.draws_pair.index_select(0, k_1d).squeeze(0)
        at_a = (draws_p_k[4:].long() * n) >> 31
        at_a[:, :, 0] = n - 1
        row_noise_k = self.row_noise.index_select(0, k_1d).squeeze(0)
        act_noise_k = self.act_noise.index_select(0, k_1d).squeeze(0)

        # Independent per-reach draws for Q_1..Q_H (force newest row n-1 into slot 0 of every reach!)
        draws_q_k = self.draws_q.index_select(0, kq_1d).squeeze(0)
        at_q = (draws_q_k.long() * n) >> 31
        at_q[:, :, :, 0] = n - 1
        z_nx_k = self.z_nx.index_select(0, kq_1d).squeeze(0)

        q1_acc = torch.zeros(self.Dh, device=self.device)
        qH_acc = torch.zeros(self.Dh, device=self.device)
        qHm_acc = torch.zeros(self.Dh, device=self.device)
        for u in range(args.u_q_dq):
            r1, rH, mH = self._one_q_step(at_q[u], z_nx_k[u], s_mean, s_std)
            q1_acc = q1_acc + r1 / float(args.u_q_dq)
            qH_acc = qH_acc + rH / float(args.u_q_dq)
            qHm_acc = qHm_acc + mH / float(args.u_q_dq)

        total_g2, last_g2 = self.slopes[:, 0], self.slopes[:, 1]
        denom = (args.delay * (total_g2 + args.delay * last_g2)).sqrt().clamp(min=1e-12)
        step = torch.where((n_f > 1.5) & ((total_g2 + args.delay * last_g2) > 1e-12), args.lag / denom, torch.zeros_like(denom))
        now_g2 = torch.zeros(self.Dh, device=self.device)
        for u in range(args.u_act):
            now_g2 = now_g2 + self._one_a_step(at_a[u], args.act_std * row_noise_k[u], step, s_mean, s_std) / float(args.u_act)

        self._tail_step(q1_acc, qH_acc, qHm_acc, now_g2, step, here, s_mean, s_std, act_noise_k)
        self.host_out.copy_(self.dev_out, non_blocking=True)

    @torch.no_grad()
    def first_act(self, obs_np: np.ndarray) -> np.ndarray:
        self.draw_chunk_pair()
        self.draw_chunk_q()
        obs_t = torch.from_numpy(obs_np.astype(np.float32)).to(self.device).unsqueeze(1).clamp(-10.0, 10.0)
        m = mlp_fwd_only(*self.act_lay.unpack(self.act_P), obs_t).squeeze(1).clamp(-1.0, 1.0)
        z0 = torch.stack([torch.randn(self.A, generator=torch.Generator(device="cpu").manual_seed(s + 9999)) for s in self.seeds]).to(self.device)
        return (m + self.args.act_std * z0).clamp(-1.0, 1.0).cpu().numpy()

    def step_turn(self, row_np: np.ndarray, here_np: np.ndarray, s_mean_std_np: np.ndarray) -> np.ndarray:
        if self.turn_count > 0 and self.turn_count % CHUNK == 0:
            self.draw_chunk_pair()
        if self.turn_count > 0 and self.turn_count % CHUNK_Q == 0:
            self.draw_chunk_q()
        self.turn_count += 1
        O = self.O
        h_in = self.host_in.numpy()
        h_in[:, : self.row_dim] = row_np
        h_in[:, self.row_dim : self.row_dim + O] = here_np
        h_in[:, self.row_dim + O : self.row_dim + 3 * O] = s_mean_std_np
        h_in[:, -1] = float(self.turn_count)
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        return self.host_out.numpy().copy()


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime()
    device = torch.device("cuda")
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("HalfCheetah-v4 only")
    if args.run_unit_tests:
        run_startup_checks(device, args.reach_h)

    # Load 50076 saved plain reference for exact seed verification & live paired progress printout
    plain_m = torch.load(os.path.join(args.plain_ref_dir, "metrics.pt"), map_location="cpu", weights_only=False)
    plain_seeds = list(plain_m["pair_seeds"])
    assert plain_seeds == [args.seed + i for i in range(args.num_lives)], f"Seed mismatch vs plain ref: {plain_seeds}"
    plain_hist_ret = plain_m["hist"]["ret"][: args.num_lives]  # (8, 100)
    plain_tot = plain_m["tot_rets"][: args.num_lives]
    plain_late50 = plain_m["late50"][: args.num_lives]

    Dh, T = args.num_lives, args.total_timesteps
    n_eps = T // H_EP
    assert T % H_EP == 0
    env = make_mujoco_vector_env(args.env_id, Dh, num_threads=min(Dh, args.env_threads), copy=False)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    # Print Item 177 lowest-head age explicitly before training (Lead ee34c5c2)
    eta_emp = 1.0 / 13.0  # measured in profile_direct_q_v2 (job 50153) for u_q_dq=1, lr=3e-4, W=256
    head_age = args.reach_h * (1.0 - eta_emp) / eta_emp
    copy_age = (args.reach_h - 1) / args.alpha_turn
    tot_age = head_age + copy_age
    print(
        f"[ITEM 177 AGE] H={args.reach_h}, u_q_dq={args.u_q_dq}, alpha_turn={args.alpha_turn:.2f}, measured eta_turn={eta_emp:.3f} (tau=13t): "
        f"head_age={head_age:.0f}t + copy_age={copy_age:.0f}t = {tot_age:.0f}t ({tot_age/1000:.2f} ep) "
        f"[Item 171 drift: 1 ep KL/turn .002-.016, 5 ep .05-.39; 0.65 ep -> ~.0008-.007/turn]",
        flush=True,
    )

    t0 = time.perf_counter()
    agent = DirectQAgent(args, O, A, device)
    print(
        f"== {args.exp_name} (Dh={Dh} Direct-Q H={args.reach_h} [Dq={agent.Dq} nets], seeds={agent.seeds}, "
        f"T={T}, u_q={args.u_q_dq}, u_act={args.u_act}, alpha={args.alpha_turn}) built & captured in {time.perf_counter() - t0:.1f}s ==",
        flush=True,
    )

    ts_tag = int(time.time())
    writers = []
    for d in range(Dh):
        w = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_directq_c{d}__s{agent.seeds[d]}__{ts_tag}")
        w.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in (vars(args) | {"copy": d}).items()))
        writers.append(w)

    out_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    stats = RunningStats(Dh, O)
    timer = PhaseTimer()
    obs = env.reset(seed=agent.seeds)[0].copy()
    acts = agent.first_act(obs)

    hist = {k: np.full((Dh, n_eps), np.nan, dtype=np.float64) for k in (
        "ret", "q1_res_rms", "qH_res_rms", "qH_mean", "g_rms", "step_size", "rms_move_1k", "act_lim",
    )}
    ep_ret = np.zeros(Dh, dtype=np.float64)
    at_lim = np.zeros(Dh, dtype=np.int64)
    prev_act_P, prev_norms = None, None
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
            row_np = np.concatenate([obs, acts, after, pay[:, None]], axis=1).astype(np.float32)
            norms_full = stats.update(np.concatenate([obs, y], axis=1))
            s_norms = norms_full[:, : 2 * O]
            obs = here.copy()
        with timer.span("update", use_cuda=False):
            acts = agent.step_turn(row_np, here.astype(np.float32), s_norms)

        ep_ret += pay

        if done:
            ep = (t // H_EP) - 1
            ep_start = ep * H_EP
            sums = agent.ep_sums.cpu().numpy() / float(H_EP)
            agent.ep_sums.zero_()
            assert np.all(np.isfinite(sums)), f"Non-finite stats at ep {ep}: {sums}"

            move_1k = np.zeros(Dh, dtype=np.float64)
            if prev_act_P is not None:
                with torch.no_grad():
                    S_ep = agent.life[:, ep_start : ep_start + H_EP, :O]
                    sm_n = torch.from_numpy(s_norms[:, :O]).to(device).unsqueeze(1)
                    ss_n = torch.from_numpy(s_norms[:, O : 2 * O]).to(device).unsqueeze(1)
                    m_new = mlp_fwd_only(*agent.act_lay.unpack(agent.act_P), ((S_ep - sm_n) / ss_n).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
                    sm_p = torch.from_numpy(prev_norms[:, :O]).to(device).unsqueeze(1)
                    ss_p = torch.from_numpy(prev_norms[:, O : 2 * O]).to(device).unsqueeze(1)
                    m_old = mlp_fwd_only(*agent.act_lay.unpack(prev_act_P), ((S_ep - sm_p) / ss_p).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
                    move_1k = (m_new - m_old).square().mean(dim=(1, 2)).sqrt().cpu().numpy()
            prev_act_P = agent.act_P.detach().clone()
            prev_norms = s_norms.copy()

            lim_f = at_lim / float(H_EP * A)
            hist["ret"][:, ep] = ep_ret
            hist["q1_res_rms"][:, ep] = sums[:, 0]
            hist["qH_res_rms"][:, ep] = sums[:, 1]
            hist["qH_mean"][:, ep] = sums[:, 2]
            hist["g_rms"][:, ep] = sums[:, 3]
            hist["step_size"][:, ep] = sums[:, 4]
            hist["rms_move_1k"][:, ep] = move_1k
            hist["act_lim"][:, ep] = lim_f

            elapsed = time.perf_counter() - t_loop0
            sps = t / max(elapsed, 1e-6)
            timing = timer.summary()
            for d in range(Dh):
                log = writers[d].add_scalar
                log("charts/episodic_return", float(ep_ret[d]), t)
                log("charts/episodic_length", float(H_EP), t)
                log("charts/total_return", float(np.nansum(hist["ret"][d, : ep + 1])), t)
                log("charts/SPS", float(sps), t)
                log("value/q1_res_rms", float(sums[d, 0]), t)
                log("value/qH_res_rms", float(sums[d, 1]), t)
                log("value/qH_mean", float(sums[d, 2]), t)
                log("actor/g_rms", float(sums[d, 3]), t)
                log("actor/step_size", float(sums[d, 4]), t)
                log("actor/rms_move_1k", float(move_1k[d]), t)
                log("actor/act_at_limit", float(lim_f[d]), t)
                for phase, x in timing.items():
                    log(f"timing/{phase}_s", x["total_s"], t)

            if ep in (0, 1, 2, 4, 9) or (ep + 1) % 5 == 0 or ep == n_eps - 1:
                tot_dq_k = np.nansum(hist["ret"][:, : ep + 1], axis=1) / 1000.0
                tot_pl_k = np.nansum(plain_hist_ret[:, : ep + 1], axis=1) / 1000.0
                rp = plain_hist_ret[:, ep]
                print(
                    f"ep {ep:3d} (t={t:6d}) | PLAIN(50076) med={np.median(rp):+5.0f} ({tot_pl_k.mean():5.1f}k) "
                    f"| DIRECTQ med={np.median(ep_ret):+5.0f} ({tot_dq_k.mean():5.1f}k, Q30={np.median(sums[:,2]):+6.1f}, "
                    f"r1={np.median(sums[:,0]):4.2f}, rH={np.median(sums[:,1]):4.2f}, g={np.median(sums[:,3]):4.1f}, mv={np.median(move_1k):.3f}) "
                    f"| {elapsed:5.1f}s ({sps:.0f} t/s, {Dh*sps:.0f} agg)",
                    flush=True,
                )

            if ep in (49, n_eps - 1):
                torch.save(
                    {
                        "ep": ep, "step": t, "args": vars(args), "pair_seeds": agent.seeds,
                        "act_P": agent.act_P.cpu(),
                        "q_P": agent.q_P.detach().cpu(),
                        "q_targ_P": agent.q_targ_P.detach().cpu(),
                        "s_norms": s_norms.copy(),
                    },
                    os.path.join(out_dir, f"ckpt_ep{ep:03d}.pt"),
                )

            timer.reset()
            ep_ret[:] = 0.0
            at_lim[:] = 0

    tot_dq = hist["ret"].sum(axis=1)
    late_start = max(0, n_eps - 50)
    late50_dq = hist["ret"][:, late_start:].mean(axis=1)
    stuck_dq = int((late50_dq < 2500.0).sum())
    stuck_pl = int((plain_late50 < 2500.0).sum())

    torch.save(
        {
            "args": vars(args), "pair_seeds": agent.seeds, "hist": hist,
            "tot_rets_dq": tot_dq, "late50_dq": late50_dq, "stuck_dq": stuck_dq,
            "tot_rets_plain": plain_tot, "late50_plain": plain_late50, "stuck_plain": stuck_pl,
        },
        os.path.join(out_dir, "metrics.pt"),
    )

    print(f"\n=== FINAL PAIRED SUMMARY: {args.exp_name} vs PLAIN (50076) (Dh={Dh}, H={args.reach_h}, T={T}, {time.perf_counter()-t_loop0:.1f}s) ===", flush=True)
    print(f"  PLAIN (50076) total (k): mean={plain_tot.mean()/1e3:6.1f} ± {plain_tot.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(plain_tot)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in plain_tot]}", flush=True)
    print(f"  DIRECTQ H={args.reach_h:2d}  total (k): mean={tot_dq.mean()/1e3:6.1f} ± {tot_dq.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_dq)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_dq]}", flush=True)
    if np.all(plain_tot > 0) and np.all(tot_dq > 0):
        lr = np.log(tot_dq / plain_tot)
        m_lr, se_lr = float(lr.mean()), float(lr.std(ddof=1) / Dh ** 0.5)
        t_lr = m_lr / max(se_lr, 1e-12)
        verdict = "DIRECTQ > PLAIN (> +2 SE)" if t_lr > 2.0 else ("PLAIN > DIRECTQ (< -2 SE)" if t_lr < -2.0 else "UNDECIDED (within 2 SE)")
        print(f"  log(tot_dq/tot_plain): {m_lr:+.3f} ± {se_lr:.3f} (med {np.median(lr):+.3f}) | t={t_lr:+.2f} | exp={np.exp(m_lr):.3f}x | dq>plain {(tot_dq>plain_tot).sum()}/{Dh} | VERDICT: {verdict}", flush=True)
        print(f"  per-pair log ratios  : {[round(float(x), 3) for x in lr]}", flush=True)
    else:
        bad = [i for i in range(Dh) if not (plain_tot[i] > 0 and tot_dq[i] > 0)]
        diff_t = tot_dq - plain_tot
        print(f"  log(tot_dq/tot_plain): UNDEFINED on {len(bad)}/{Dh} pair(s) {bad}; raw diff = {diff_t.mean()/1e3:+.1f} ± {diff_t.std(ddof=1)/(1e3*Dh**0.5):.1f}k, dq>plain {(tot_dq>plain_tot).sum()}/{Dh}", flush=True)
    print(f"  late-50: PLAIN mean={plain_late50.mean():+6.0f} (med {np.median(plain_late50):+6.0f}, stuck {stuck_pl}/{Dh}) | {[round(float(x),0) for x in plain_late50]}", flush=True)
    print(f"  late-50: DIRQ  mean={late50_dq.mean():+6.0f} (med {np.median(late50_dq):+6.0f}, stuck {stuck_dq}/{Dh}) | {[round(float(x),0) for x in late50_dq]}", flush=True)
    print(f"  Saved checkpoints & metrics to {out_dir}", flush=True)
    for w in writers:
        w.close()
    env.close()


if __name__ == "__main__":
    main()
