"""Live every-turn Shared-Q agent: ONE net Q(s, a, h), reaches 1..100, direct output, slow copy alpha=0.1 (Lead e955c635, de637d55).

SCOPE / PRINCIPLES CHECK (Lead de637d55, 5f2f4758):
  1. Top reach H (--reach-h, default 100) is SET BY HAND. In the true objective the reach is the time left in
     the life; Item 192 shows a longer reach needs its share of updates, NOT a justification for a cut. We
     measure and report what the cut leaves out (turns 101..200 vs 1..100) at ep 25, 50, and 99.
  2. Fixed act noise (act_std = 0.1) and an even uniform draw over reaches 1..H are SET BY HAND; neither comes
     from the objective.
  3. CRITICAL LIMIT (Items 162, 165, 178): this critic sees (state, act, reach) with NO memory. By 162/165/178
     such a critic CANNOT price what an act teaches. However well it steers, this run tests critic learning
     inside a moving life, NOT OABAMDP; the pay result must NOT be read as more.
  4. Target copy share alpha_copy = 0.10 per critic update is derived from Adam momentum beta_1 = 0.9 for ONE
     mode only (Item 191, Astra: gain > 1 along a chain when k > (1-beta)/(1+beta); alpha <= 1 - beta_1 = 0.1
     cancels single-mode overshoot). Unweighted MSE across reaches (192: per-reach running-miss weighting
     caused reach 1 to run away).

Method & exact pairing against 50076's saved Plain arm (seeds 1..8, T = 100,000 turns/life):
  - Runs Dh = 8 independent lives (seeds 1..8) with BIT-IDENTICAL birth actor weights (s+500), env reset
    seeds (1..8), turn-0 action noise (s+9999), and per-turn exploration/actor RNG streams (s+1000: draws,
    row_noise, act_noise) as 50076's saved plain arm (/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2).
  - ONE change: critic and actor lesson (no body model).
  - Critic: ONE shared 3x256 LayerNorm+SiLU net Q(s, a, h) per life (Dh = 8 lanes in ONE FlatLayout tensor,
    26 inputs = ns(17) + feat_h(h, H)(3) + a(6), direct output [not h*net], zero_last=True, L2=0.0,
    Adam lr=3e-4, beta_1=0.9, beta_2=0.999, max_grad_norm_q=10.0, B_q=512, u_q=4 updates/turn, TF32).
    * Per critic update: sample B_q=512 lived rows (slot 0 = newest row n-1) and uniform reaches h in 1..H;
      draw M_NEXT=1 next act a' = clip(actor(s') + 0.1*z, -1, 1); target y = r + 1_{h>1} * Q_targ(s', h-1, a');
      update Q_P by Adam and immediately update Q_targ <- (1 - alpha_copy) Q_targ + alpha_copy Q_P (alpha=0.1).
    * Item 177 copy lag across H-1=99 links: 99 / (alpha_copy * u_q) = 99 / 0.4 = 247.5 turns (0.25 ep).
      Total critic updates/life = 400,000 (100k by ep 25, 200k by ep 50; Lead 192 reached .73/.84@30 and
      .71/.68@100 in 124k updates at B=256).
  - Actor: EXACT same priced-step scout/lag actor as 50076 plain (delay=1000, lag=100, u_act=2, B_act=256,
    lr_act=3e-4, max_grad_norm=0.5), with g_a = d Q_targ(ns, H, u) / d u * 1_{|u_raw|<1} directly.

SET BY HAND (explicitly labelled):
  reach_h = 100 (CLI argument), uniform reach draw 1..H, q_width = 256 (3x256 LN+SiLU), act_width = 128,
  act_std = 0.1, batch_size_q = 512, batch_size_act = 256, u_q = 4, u_act = 2, lr_q = 3e-4, lr_act = 3e-4,
  beta_1 = 0.9 (alpha_copy = 0.10 = 1 - beta_1, derived for one mode), M_NEXT = 1, delay = 1000.0, lag = 100.0,
  max_grad_norm_q = 10.0, max_grad_norm_other = 0.5.

Fixed reading rules (Lead e955c635, 8 paired lives seeds 1..8, T = 100,000, fixed BEFORE running):
  1. Ep-25 diagnostic + Ep-50 blind-slope drop gate: grade Q_targ(s, a, H) and Q_targ(s, a, 30) in-process on
     512 fresh eps/life at ep 24 (after 25 eps, diagnostic only) and ep 49 (after 50 eps). If at ep 49
     sq_targH(live) equal-life cos at k=H is < 0.25 (blind at ep 50), save ckpt_ep049.pt and DROP immediately.
  2. Primary pay rule (if ep-50 gate passes): mean over i=0..7 of log(total_sq_i / total_plain_i) with SE.
     Claim win/loss ONLY beyond 2 SE (SE ~ 0.22); within 2 SE = undecided. Print all 8 lives and any non-positive.
  3. Final critic + cut-tail check (grade_live_shared_q_v1.py at ep 49 & ep 99): eq_cos >= 0.50 at k=100 confirms
     live tracking of 100-turn act effects; report turns 101..200 vs 1..100 cut-tail on both arms.

Pre-registered guesses (Neon, fixed BEFORE running):
  - Ep-25 critic (Q_targ(100) at k=100): eq_cos in [0.35, 0.65], Q_targ(30) at k=30 in [0.45, 0.72].
  - Ep-50 critic (Q_targ(100) at k=100): eq_cos in [0.40, 0.70] (mends [0.15, 0.50]); 75% passes >= 0.25 gate.
  - Ep-99 critic (conditional on passing ep 50): Q_targ(100) at k=100 eq_cos in [0.35, 0.68].
  - Pay: mean log(tot_sq / tot_plain) in [+0.05, +0.45] (mean total 380k-560k vs plain 364.8k; late-50 median
    4,500-6,500 vs plain 4,030; 40% > +2 SE, 50% undecided, 10% worse).
  - Cut-tail (101..200 vs 1..100): cos(100, 200) in [+0.75, +0.97], |tail|/|g_100| in [0.3, 1.0].

Usage:
  .venv/bin/python -u cleanrl/one_life_shared_q_v1.py --exp-name one_life_shared_q_v1 --total-timesteps 100000 --seed 1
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

ROOT = str(Path(__file__).resolve().parents[1])
sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks/session_theory_v1/neon/regret")]
from cleanrl.one_life_sobolev_v1 import BatchMLP, Box, H_EP, RunningStats  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.timing import PhaseTimer  # noqa: E402
from grade_live_shared_q_v1 import feat_h, grade_shared_q_lives  # noqa: E402

CHUNK = 1024
CHUNK_Q = 256
PLAIN_REF_DIR = "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2"


@dataclass
class Args:
    exp_name: str = "one_life_shared_q_v1"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    num_lives: int = 8
    total_timesteps: int = 100000
    reach_h: int = 100            # SET BY HAND (default 100 per Lead e955c635; CLI argument)
    q_width: int = 256
    act_width: int = 128
    act_std: float = 0.1
    batch_size_q: int = 512
    batch_size_act: int = 256
    u_q: int = 4
    u_act: int = 2
    lr_q: float = 3e-4
    lr_act: float = 3e-4
    alpha_copy: float = 0.10      # = 1 - beta_1 (0.9) for single-mode momentum overshoot (Item 191)
    delay: float = 1000.0
    lag: float = 100.0
    max_grad_norm_q: float = 10.0
    max_grad_norm_other: float = 0.5
    env_threads: int = 4
    ep50_min_cos: float = 0.25    # Fixed drop gate at ep 49 (t=50,000) on k=H; <= -2 disables drop
    save_dir: str = "/var/tmp/oab/neon/one_life_shared_q_v1"
    plain_ref_dir: str = PLAIN_REF_DIR
    run_unit_tests: bool = True


def run_startup_checks(device: torch.device, H: int):
    """Exact float64 finite-difference check on dQ(ns, H, u)/du, zero-last init check, and h=1 masking check."""
    Dh, O, A, W, B = 2, 17, 6, 32, 6
    lay = FlatLayout(O + 3 + A, (W, W, W), 1)
    qm0 = BatchMLP(Dh, O + 3 + A, (W, W, W), 1, [11, 22], zero_last=True, device=device)
    P0 = lay.pack_from_batch_mlp(qm0).detach().double()
    ns = torch.randn(Dh, B, O, device=device, dtype=torch.float64)
    u = torch.randn(Dh, B, A, device=device, dtype=torch.float64).clamp(-0.9, 0.9)
    hfH = feat_h(torch.full((Dh, B, 1), float(H), device=device, dtype=torch.float64), float(H))
    q0_val = float(mlp_fwd_only(*lay.unpack(P0), torch.cat((ns, hfH, u), -1)).abs().max().item())
    assert q0_val == 0.0, f"zero_last init failed: {q0_val}"

    qm = BatchMLP(Dh, O + 3 + A, (W, W, W), 1, [11, 22], zero_last=False, last_gain=0.5, device=device)
    P = lay.pack_from_batch_mlp(qm).detach().double()
    _, dx = mlp_fwd_and_bwd_input(*lay.unpack(P), torch.cat((ns, hfH, u), -1), torch.ones(Dh, B, 1, device=device, dtype=torch.float64))
    g_ana = dx[:, :, O + 3 :]
    eps = 1e-6
    g_fd = torch.zeros_like(g_ana)
    for k in range(A):
        du = torch.zeros_like(u); du[:, :, k] = eps
        qp = mlp_fwd_only(*lay.unpack(P), torch.cat((ns, hfH, u + du), -1)).squeeze(-1)
        qm_v = mlp_fwd_only(*lay.unpack(P), torch.cat((ns, hfH, u - du), -1)).squeeze(-1)
        g_fd[:, :, k] = (qp - qm_v) / (2.0 * eps)
    err_fd = float((g_ana - g_fd).abs().max().item())
    assert err_fd < 1e-6, f"dQ/du FD check failed: max err={err_fd}"

    h_vec = torch.tensor([[1, 2, 3, max(H // 2, 2), max(H - 1, 2), H]] * Dh, device=device, dtype=torch.int64)
    r = torch.randn(Dh, B, device=device, dtype=torch.float64)
    hfn = feat_h((h_vec - 1).double().unsqueeze(-1), float(H))
    assert torch.isfinite(hfn).all(), "feat_h(h-1) produced non-finite values at h=1"
    qn = mlp_fwd_only(*lay.unpack(P), torch.cat((ns, hfn, u), -1)).squeeze(-1)
    y = r + (h_vec > 1).double() * qn
    assert float((y[:, 0] - r[:, 0]).abs().max().item()) == 0.0
    assert float((y[:, -1] - (r[:, -1] + qn[:, -1])).abs().max().item()) == 0.0
    print(f"[CHECK] Startup float64 checks passed: zero_init=0.0, max|dQ/du - FD|={err_fd:.2e}, h=1 mask exact (0.00)", flush=True)


class SharedQAgent:
    """Dh = 8 lives, ONE shared Q(s, a, h) net per life + exact 50076-paired actor inside ONE CUDA graph."""

    def __init__(self, args: Args, obs_dim: int, act_dim: int, device: torch.device):
        self.args = args
        self.Dh = args.num_lives
        self.H = args.reach_h
        self.O, self.A, self.W = obs_dim, act_dim, args.q_width
        self.Bq, self.Ba = args.batch_size_q, args.batch_size_act
        self.device = device
        Dh, H, O, A, W, AW = self.Dh, self.H, self.O, self.A, self.W, args.act_width

        self.seeds = [args.seed + i for i in range(Dh)]
        q_m = BatchMLP(Dh, O + 3 + A, (W, W, W), 1, [s + 600 for s in self.seeds], zero_last=True, device=device)
        act_m = BatchMLP(Dh, O, (AW, AW), A, [s + 500 for s in self.seeds], zero_last=False, last_gain=0.05, device=device)

        self.q_lay = FlatLayout(O + 3 + A, (W, W, W), 1)
        self.act_lay = FlatLayout(O, (AW, AW), A)

        self.q_P = self.q_lay.pack_from_batch_mlp(q_m).requires_grad_(True)
        self.q_targ_P = self.q_P.detach().clone()
        self.act_P = self.act_lay.pack_from_batch_mlp(act_m)
        self.sc_P = self.act_P.clone().requires_grad_(True)

        self.q_m1, self.q_m2 = torch.zeros_like(self.q_P), torch.zeros_like(self.q_P)
        self.sc_m1, self.sc_m2 = torch.zeros_like(self.sc_P), torch.zeros_like(self.sc_P)
        self.pow_q = torch.ones(2, device=device)
        self.pow_a = torch.ones(2, device=device)

        self.hf_H = feat_h(torch.full((Dh, self.Ba, 1), float(H), device=device), float(H))

        self.row_dim = 2 * O + A + 1
        self.life = torch.zeros(Dh, args.total_timesteps, self.row_dim, device=device, dtype=torch.float32)
        self.l2 = torch.arange(Dh, device=device)[:, None]

        self.in_dim = self.row_dim + 3 * O + 1
        self.host_in = torch.zeros(Dh, self.in_dim, pin_memory=True, dtype=torch.float32)
        self.dev_in = torch.zeros(Dh, self.in_dim, device=device, dtype=torch.float32)
        self.host_out = torch.zeros(Dh, A, pin_memory=True, dtype=torch.float32)
        self.dev_out = torch.zeros(Dh, A, device=device, dtype=torch.float32)

        self.slopes = torch.zeros(Dh, 2, device=device, dtype=torch.float32)
        # Per-episode accumulators: [q_all_rms, q1_rms, qH_rms, qH_mean, g_rms, step_size]
        self.ep_sums = torch.zeros(Dh, 6, device=device, dtype=torch.float64)

        self.rngs_pair = [torch.Generator(device=device).manual_seed(s + 1000) for s in self.seeds]
        self.rngs_q = [torch.Generator(device=device).manual_seed(s + 20000) for s in self.seeds]
        self.draws_pair = torch.empty(CHUNK, 6, Dh, self.Ba, device=device, dtype=torch.int32)
        self.row_noise = torch.empty(CHUNK, args.u_act, Dh, self.Ba, A, device=device, dtype=torch.float32)
        self.act_noise = torch.empty(CHUNK, Dh, A, device=device, dtype=torch.float32)
        self.draws_q = torch.empty(CHUNK_Q, args.u_q, Dh, self.Bq, device=device, dtype=torch.int32)
        self.h_q = torch.empty(CHUNK_Q, args.u_q, Dh, self.Bq, device=device, dtype=torch.int32)
        self.z_nx = torch.empty(CHUNK_Q, args.u_q, Dh, self.Bq, A, device=device, dtype=torch.float32)
        self.turn_count = 0

        opts = {"triton.cudagraphs": False}
        self._one_q_step = torch.compile(self._one_q_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._one_a_step = torch.compile(self._one_a_step_raw, fullgraph=True, dynamic=False, options=opts)
        self._tail_step = torch.compile(self._tail_step_raw, fullgraph=True, dynamic=False, options=opts)

        self.host_in[:, -1] = 1.0
        self.host_in[:, self.row_dim + 2 * O : self.row_dim + 3 * O] = 1.0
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
        for i, rng in enumerate(self.rngs_pair):
            self.draws_pair[:, :, i, :].random_(generator=rng)
            self.row_noise[:, :, i, :, :].normal_(generator=rng)
            self.act_noise[:, i, :].normal_(generator=rng)

    def draw_chunk_q(self):
        for i, rng in enumerate(self.rngs_q):
            self.draws_q[:, :, i, :].random_(generator=rng)
            self.h_q[:, :, i, :].random_(1, self.H + 1, generator=rng)
            self.z_nx[:, :, i, :, :].normal_(generator=rng)

    def _one_q_step_raw(self, idx_q, h_in, z_n, s_mean, s_std):
        args, H, O, A = self.args, self.H, self.O, self.A
        batch = self.life[self.l2, idx_q]
        ns = ((batch[:, :, :O] - s_mean) / s_std).clamp(-10.0, 10.0)
        a = batch[:, :, O : O + A]
        nsn = ((batch[:, :, O + A : 2 * O + A] - s_mean) / s_std).clamp(-10.0, 10.0)
        r = batch[:, :, 2 * O + A]

        self.pow_q[0].mul_(0.9)
        self.pow_q[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - self.pow_q[0])
        b2_inv_s = torch.rsqrt(1.0 - self.pow_q[1])

        with torch.no_grad():
            mu_n = mlp_fwd_only(*self.act_lay.unpack(self.act_P), nsn).clamp(-1.0, 1.0)
            an = (mu_n + args.act_std * z_n).clamp(-1.0, 1.0)
            hfn = feat_h((h_in - 1).float().unsqueeze(-1), float(H))
            qn = mlp_fwd_only(*self.q_lay.unpack(self.q_targ_P), torch.cat((nsn, hfn, an), dim=-1)).squeeze(-1)
            y = r + (h_in > 1).float() * qn

        hf = feat_h(h_in.float().unsqueeze(-1), float(H))
        pq = mlp_fwd_only(*self.q_lay.unpack(self.q_P), torch.cat((ns, hf, a), dim=-1)).squeeze(-1)
        err = pq - y
        loss_q = 0.5 * err.square().mean(dim=1).sum()
        (gq,) = torch.autograd.grad(loss_q, (self.q_P,))
        with torch.no_grad():
            adam_flat_1(self.q_P, gq, self.q_m1, self.q_m2, b1_inv, b2_inv_s, args.lr_q, args.max_grad_norm_q)
            self.q_targ_P.lerp_(self.q_P.detach(), args.alpha_copy)
            e2 = err.detach().square()
            all_rms = e2.mean(dim=1).sqrt()
            m1 = (h_in == 1).float()
            mH = (h_in == H).float()
            r1_rms = ((e2 * m1).sum(dim=1) / m1.sum(dim=1).clamp(min=1.0)).sqrt()
            rH_rms = ((e2 * mH).sum(dim=1) / mH.sum(dim=1).clamp(min=1.0)).sqrt()
        return all_rms, r1_rms, rH_rms

    def _one_a_step_raw(self, idx_a, e_a, step, s_mean, s_std):
        args, Dh, O, Ba = self.args, self.Dh, self.O, self.Ba
        ns_a = ((self.life[self.l2, idx_a][:, :, :O] - s_mean) / s_std).clamp(-10.0, 10.0)
        self.pow_a[0].mul_(0.9)
        self.pow_a[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - self.pow_a[0])
        b2_inv_s = torch.rsqrt(1.0 - self.pow_a[1])

        with torch.no_grad():
            m_a = mlp_fwd_only(*self.act_lay.unpack(self.act_P), ns_a).clamp(-1.0, 1.0)
            u_raw = m_a + e_a
            u_cl = u_raw.clamp(-1.0, 1.0)
            q_val, dq = mlp_fwd_and_bwd_input(
                *self.q_lay.unpack(self.q_targ_P),
                torch.cat((ns_a, self.hf_H, u_cl), dim=-1),
                torch.ones(Dh, Ba, 1, device=self.device),
            )
            g_a = dq[:, :, O + 3 :] * (u_raw.abs() < 1.0).float()

        scouted = Box.apply(mlp_fwd_only(*self.act_lay.unpack(self.sc_P), ns_a))
        d_a = scouted - m_a
        loss_s = (0.5 * d_a.square() - step[:, None, None] * g_a * d_a).sum(dim=-1).mean(dim=1).sum()
        (g_sc,) = torch.autograd.grad(loss_s, (self.sc_P,))
        with torch.no_grad():
            adam_flat_1(self.sc_P, g_sc, self.sc_m1, self.sc_m2, b1_inv, b2_inv_s, args.lr_act, args.max_grad_norm_other)
        return g_a.square().mean(dim=(1, 2)), q_val.squeeze(-1).mean(dim=1)

    def _tail_step_raw(self, qa_rms, q1_rms, qH_rms, qH_mean, now_g2, step, here, s_mean, s_std, act_noise_k):
        args = self.args
        with torch.no_grad():
            self.slopes[:, 0].add_(now_g2)
            self.slopes[:, 1].copy_(now_g2)
            self.act_P.lerp_(self.sc_P.detach(), 1.0 / args.lag)
            ns_h = ((here.unsqueeze(1) - s_mean) / s_std).clamp(-10.0, 10.0)
            m_h = mlp_fwd_only(*self.act_lay.unpack(self.act_P), ns_h).squeeze(1).clamp(-1.0, 1.0)
            self.dev_out.copy_((m_h + args.act_std * act_noise_k).clamp(-1.0, 1.0))
            self.ep_sums[:, 0].add_(qa_rms)
            self.ep_sums[:, 1].add_(q1_rms)
            self.ep_sums[:, 2].add_(qH_rms)
            self.ep_sums[:, 3].add_(qH_mean)
            self.ep_sums[:, 4].add_(now_g2.sqrt())
            self.ep_sums[:, 5].add_(step)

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

        draws_p_k = self.draws_pair.index_select(0, k_1d).squeeze(0)
        at_a = (draws_p_k[4:].long() * n) >> 31
        at_a[:, :, 0] = n - 1
        row_noise_k = self.row_noise.index_select(0, k_1d).squeeze(0)
        act_noise_k = self.act_noise.index_select(0, k_1d).squeeze(0)

        draws_q_k = self.draws_q.index_select(0, kq_1d).squeeze(0)
        at_q = (draws_q_k.long() * n) >> 31
        at_q[:, :, 0] = n - 1
        h_q_k = self.h_q.index_select(0, kq_1d).squeeze(0)
        z_nx_k = self.z_nx.index_select(0, kq_1d).squeeze(0)

        qa_acc = torch.zeros(self.Dh, device=self.device)
        q1_acc = torch.zeros(self.Dh, device=self.device)
        qH_acc = torch.zeros(self.Dh, device=self.device)
        for u in range(args.u_q):
            ra, r1, rH = self._one_q_step(at_q[u], h_q_k[u], z_nx_k[u], s_mean, s_std)
            qa_acc = qa_acc + ra / float(args.u_q)
            q1_acc = q1_acc + r1 / float(args.u_q)
            qH_acc = qH_acc + rH / float(args.u_q)

        total_g2, last_g2 = self.slopes[:, 0], self.slopes[:, 1]
        denom = (args.delay * (total_g2 + args.delay * last_g2)).sqrt().clamp(min=1e-12)
        step = torch.where((n_f > 1.5) & ((total_g2 + args.delay * last_g2) > 1e-12), args.lag / denom, torch.zeros_like(denom))
        now_g2 = torch.zeros(self.Dh, device=self.device)
        qHm_acc = torch.zeros(self.Dh, device=self.device)
        for u in range(args.u_act):
            g2_u, qm_u = self._one_a_step(at_a[u], args.act_std * row_noise_k[u], step, s_mean, s_std)
            now_g2 = now_g2 + g2_u / float(args.u_act)
            qHm_acc = qHm_acc + qm_u / float(args.u_act)

        self._tail_step(qa_acc, q1_acc, qH_acc, qHm_acc, now_g2, step, here, s_mean, s_std, act_noise_k)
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

    plain_m = torch.load(os.path.join(args.plain_ref_dir, "metrics.pt"), map_location="cpu", weights_only=False)
    plain_seeds = list(plain_m["pair_seeds"])
    assert plain_seeds == [args.seed + i for i in range(args.num_lives)], f"Seed mismatch vs plain ref: {plain_seeds}"
    plain_hist_ret = plain_m["hist"]["ret"][: args.num_lives]

    Dh, T = args.num_lives, args.total_timesteps
    n_eps = T // H_EP
    assert T % H_EP == 0
    env = make_mujoco_vector_env(args.env_id, Dh, num_threads=min(Dh, args.env_threads), copy=False)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    copy_lag_turns = (args.reach_h - 1) / (args.alpha_copy * args.u_q)
    print(
        f"[COPY / MOMENTUM] beta_1=0.9 -> alpha_copy={args.alpha_copy:.2f}/upd (= 1-beta_1, single-mode Item 191), "
        f"u_q={args.u_q}/turn, B_q={args.batch_size_q} -> H-1={args.reach_h-1} copy lag={copy_lag_turns:.1f}t "
        f"({copy_lag_turns/1000:.3f} ep), total upd/life={args.u_q * T:,}",
        flush=True,
    )

    t0 = time.perf_counter()
    agent = SharedQAgent(args, O, A, device)
    print(
        f"== {args.exp_name} (Dh={Dh} ONE shared Q(s,a,h) H={args.reach_h}, seeds={agent.seeds}, "
        f"T={T}, u_q={args.u_q}, B_q={args.batch_size_q}, u_act={args.u_act}, alpha={args.alpha_copy}) "
        f"built & captured in {time.perf_counter() - t0:.1f}s ==",
        flush=True,
    )

    ts_tag = int(time.time())
    writers = []
    for d in range(Dh):
        w = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_sharedq_c{d}__s{agent.seeds[d]}__{ts_tag}")
        w.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in (vars(args) | {"copy": d}).items()))
        writers.append(w)

    out_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    stats = RunningStats(Dh, O)
    timer = PhaseTimer()
    obs = env.reset(seed=agent.seeds)[0].copy()
    acts = agent.first_act(obs)

    hist = {k: np.full((Dh, n_eps), np.nan, dtype=np.float64) for k in (
        "ret", "q_all_rms", "q1_res_rms", "qH_res_rms", "qH_mean", "g_rms", "step_size", "rms_move_1k", "act_lim",
    )}
    ep_ret = np.zeros(Dh, dtype=np.float64)
    at_lim = np.zeros(Dh, dtype=np.int64)
    prev_act_P, prev_norms = None, None
    dropped_ep50 = False
    t_loop0 = time.perf_counter()
    grade_pause_s = 0.0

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
            hist["q_all_rms"][:, ep] = sums[:, 0]
            hist["q1_res_rms"][:, ep] = sums[:, 1]
            hist["qH_res_rms"][:, ep] = sums[:, 2]
            hist["qH_mean"][:, ep] = sums[:, 3]
            hist["g_rms"][:, ep] = sums[:, 4]
            hist["step_size"][:, ep] = sums[:, 5]
            hist["rms_move_1k"][:, ep] = move_1k
            hist["act_lim"][:, ep] = lim_f

            elapsed = time.perf_counter() - t_loop0 - grade_pause_s
            sps = t / max(elapsed, 1e-6)
            timing = timer.summary()
            for d in range(Dh):
                log = writers[d].add_scalar
                log("charts/episodic_return", float(ep_ret[d]), t)
                log("charts/episodic_length", float(H_EP), t)
                log("charts/total_return", float(np.nansum(hist["ret"][d, : ep + 1])), t)
                log("charts/SPS", float(sps), t)
                log("value/q_all_rms", float(sums[d, 0]), t)
                log("value/q1_res_rms", float(sums[d, 1]), t)
                log("value/qH_res_rms", float(sums[d, 2]), t)
                log("value/qH_mean", float(sums[d, 3]), t)
                log("actor/g_rms", float(sums[d, 4]), t)
                log("actor/step_size", float(sums[d, 5]), t)
                log("actor/rms_move_1k", float(move_1k[d]), t)
                log("actor/act_at_limit", float(lim_f[d]), t)
                for phase, x in timing.items():
                    log(f"timing/{phase}_s", x["total_s"], t)

            if ep in (0, 1, 2, 4, 9) or (ep + 1) % 5 == 0 or ep == n_eps - 1:
                tot_sq_k = np.nansum(hist["ret"][:, : ep + 1], axis=1) / 1000.0
                tot_pl_k = np.nansum(plain_hist_ret[:, : ep + 1], axis=1) / 1000.0
                rp = plain_hist_ret[:, ep]
                print(
                    f"ep {ep:3d} (t={t:6d}) | PLAIN(50076) med={np.median(rp):+5.0f} ({tot_pl_k.mean():5.1f}k) "
                    f"| SHAREDQ med={np.median(ep_ret):+5.0f} ({tot_sq_k.mean():5.1f}k, Q{args.reach_h}={np.median(sums[:,3]):+6.1f}, "
                    f"r1={np.median(sums[:,1]):4.2f}, rH={np.median(sums[:,2]):4.2f}, g={np.median(sums[:,4]):4.1f}, mv={np.median(move_1k):.3f}) "
                    f"| {elapsed:5.1f}s ({sps:.0f} t/s, {Dh*sps:.0f} agg)",
                    flush=True,
                )

            if ep in (24, 49, n_eps - 1):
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

            # Ep-25 diagnostic & Ep-50 blind-slope drop gate (Lead e955c635)
            if ep in (24, 49):
                t_gp = time.perf_counter()
                gr = grade_shared_q_lives(
                    agent.act_P, agent.q_targ_P, agent.q_P, s_norms,
                    H=args.reach_h, ep_label=ep, num_threads=args.env_threads,
                    out_pt=os.path.join(out_dir, f"grade_ep{ep:03d}_sq.pt"),
                )
                grade_pause_s += time.perf_counter() - t_gp
                if ep == 49 and args.ep50_min_cos > -1.5:
                    s_dict = gr["summary_100"] if args.reach_h >= 100 else gr["summary_30"]
                    kh_gate = 100 if args.reach_h >= 100 else 30
                    key = (f"SHARED-Q H={args.reach_h} ep49", f"sq_targ{args.reach_h}(live)", kh_gate)
                    ep50_cos = s_dict[key]["eq_cos"]
                    ep50_se = s_dict[key]["eq_cos_se"]
                    if not math.isfinite(ep50_cos) or ep50_cos < args.ep50_min_cos:
                        print(
                            f"\n[EP-50 GATE FAILED — DROPPING RUN] sq_targ{args.reach_h}(live) at k={kh_gate} "
                            f"eq_cos={ep50_cos:+.3f}±{ep50_se:.3f} < {args.ep50_min_cos:.2f} (blind at ep 50; "
                            f"Lead e955c635 rule). Stopping without ep 50..99.",
                            flush=True,
                        )
                        dropped_ep50 = True
                        break
                    else:
                        print(
                            f"[EP-50 GATE PASSED] sq_targ{args.reach_h}(live) at k={kh_gate} "
                            f"eq_cos={ep50_cos:+.3f}±{ep50_se:.3f} >= {args.ep50_min_cos:.2f}; continuing ep 50..99.",
                            flush=True,
                        )

            timer.reset()
            ep_ret[:] = 0.0
            at_lim[:] = 0

    eps_done = 50 if dropped_ep50 else n_eps
    tot_sq = np.nansum(hist["ret"][:, :eps_done], axis=1)
    tot_pl_matched = plain_hist_ret[:, :eps_done].sum(axis=1)
    late_start = max(0, eps_done - 50)
    late_sq = hist["ret"][:, late_start:eps_done].mean(axis=1)
    late_pl = plain_hist_ret[:, late_start:eps_done].mean(axis=1)
    stuck_sq = int((late_sq < 2500.0).sum())
    stuck_pl = int((late_pl < 2500.0).sum())

    torch.save(
        {
            "args": vars(args), "pair_seeds": agent.seeds, "hist": hist, "dropped_ep50": dropped_ep50,
            "eps_done": eps_done, "tot_rets_sq": tot_sq, "late50_sq": late_sq, "stuck_sq": stuck_sq,
            "tot_rets_plain": tot_pl_matched, "late50_plain": late_pl, "stuck_plain": stuck_pl,
        },
        os.path.join(out_dir, "metrics.pt"),
    )

    tag = "DROPPED AT EP 50" if dropped_ep50 else "FINAL PAIRED SUMMARY"
    print(f"\n=== {tag}: {args.exp_name} vs PLAIN (50076) (Dh={Dh}, H={args.reach_h}, eps={eps_done}, train {time.perf_counter()-t_loop0-grade_pause_s:.1f}s) ===", flush=True)
    print(f"  PLAIN (50076) total (k): mean={tot_pl_matched.mean()/1e3:6.1f} ± {tot_pl_matched.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_pl_matched)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_pl_matched]}", flush=True)
    print(f"  SHAREDQ H={args.reach_h:3d} total (k): mean={tot_sq.mean()/1e3:6.1f} ± {tot_sq.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_sq)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_sq]}", flush=True)
    if np.all(tot_pl_matched > 0) and np.all(tot_sq > 0):
        lr = np.log(tot_sq / tot_pl_matched)
        m_lr, se_lr = float(lr.mean()), float(lr.std(ddof=1) / Dh ** 0.5)
        t_lr = m_lr / max(se_lr, 1e-12)
        verdict = "SHAREDQ > PLAIN (> +2 SE)" if t_lr > 2.0 else ("PLAIN > SHAREDQ (< -2 SE)" if t_lr < -2.0 else "UNDECIDED (within 2 SE)")
        print(f"  log(tot_sq/tot_plain): {m_lr:+.3f} ± {se_lr:.3f} (med {np.median(lr):+.3f}) | t={t_lr:+.2f} | exp={np.exp(m_lr):.3f}x | sq>plain {(tot_sq>tot_pl_matched).sum()}/{Dh} | VERDICT: {verdict}", flush=True)
        print(f"  per-pair log ratios  : {[round(float(x), 3) for x in lr]}", flush=True)
    else:
        bad = [i for i in range(Dh) if not (tot_pl_matched[i] > 0 and tot_sq[i] > 0)]
        diff_t = tot_sq - tot_pl_matched
        print(f"  log(tot_sq/tot_plain): UNDEFINED on {len(bad)}/{Dh} pair(s) {bad}; raw diff = {diff_t.mean()/1e3:+.1f} ± {diff_t.std(ddof=1)/(1e3*Dh**0.5):.1f}k, sq>plain {(tot_sq>tot_pl_matched).sum()}/{Dh}", flush=True)
    print(f"  last-{min(50, eps_done)}: PLAIN mean={late_pl.mean():+6.0f} (med {np.median(late_pl):+6.0f}, stuck {stuck_pl}/{Dh}) | {[round(float(x),0) for x in late_pl]}", flush=True)
    print(f"  last-{min(50, eps_done)}: SHARQ mean={late_sq.mean():+6.0f} (med {np.median(late_sq):+6.0f}, stuck {stuck_sq}/{Dh}) | {[round(float(x),0) for x in late_sq]}", flush=True)
    print(f"  Saved checkpoints & metrics to {out_dir}", flush=True)
    for w in writers:
        w.close()
    env.close()


if __name__ == "__main__":
    main()
