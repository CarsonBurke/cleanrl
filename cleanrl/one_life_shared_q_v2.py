"""Live every-turn Shared-Q B_q=256 ablation & trajectory saver (Lead 72e2618f, Part A).

Exact match to one_life_shared_q_v1 (job 50210: ONE shared 3x256 Q(s,a,h), H=100, direct output,
unweighted MSE, alpha_copy=0.10 = 1 - beta_1, u_q=4, u_act=2, seeds 1..8 bit-identically paired
against 50076 Plain), with ONLY TWO changes:
  1. batch_size_q = 256 (matching Plain's 256 rows/update & 1,024 critic rows/turn instead of 50210's 512).
  2. No ep-50 stop gate (Lead 5ff16ab9); saves full lived rows `life` (8 x 100,000 x 41), per-episode
     `act_P` snapshots (birth + all 100 episode ends -> 101 x 8 x W_act), per-episode `s_norms`, and
     ep-99 critic Adam state (`q_m1, q_m2, pow_q`) for Parts B and C.

SCOPE / PRINCIPLES CHECK (Lead de637d55):
  - H=100, uniform reach draw 1..100, act_std=0.1, B_q=256, u_q=4, lr=3e-4, delay=1000, lag=100 are SET BY HAND.
  - alpha_copy=0.10 = 1 - beta_1 is derived from momentum beta_1=0.9 for single mode only (Item 191).
  - Critic sees (s, a, h) with NO memory -> tests critic learning in a moving life (not OABAMDP).

Fixed reading rule (Lead 72e2618f, 8 paired lives seeds 1..8, T = 100,000, fixed BEFORE running):
  - Primary comparisons: mean log(tot_b256 / tot_50210) ± SE AND mean log(tot_b256 / tot_plain) ± SE.
    Claim difference ONLY beyond 2 SE; print all 8 lives individually and any non-positive return plainly.

Pre-registered guesses (Neon, fixed BEFORE running):
  - vs Plain (50076): log(tot_b256 / tot_plain) in [+0.20, +0.48] (mean total 460k-540k vs 364.8k;
    65% beats Plain > +2 SE, 30% undecided positive, 5% worse).
  - vs 50210 (B_q=512): log(tot_b256 / tot_50210) in [-0.18, +0.08] (85% within 2 SE — B_q=512 is NOT
    the main cause of the 1.50x gain over Plain).

Usage:
  .venv/bin/python -u cleanrl/one_life_shared_q_v2.py --exp-name one_life_shared_q_v2_b256 --total-timesteps 100000 --seed 1
"""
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
from cleanrl.one_life_shared_q_v1 import CHUNK, CHUNK_Q, PLAIN_REF_DIR, run_startup_checks  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.timing import PhaseTimer  # noqa: E402
from grade_live_shared_q_v1 import feat_h  # noqa: E402

REF_50210_DIR = "/var/tmp/oab/neon/one_life_shared_q_v1/one_life_shared_q_v1_full"


@dataclass
class Args:
    exp_name: str = "one_life_shared_q_v2_b256"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    num_lives: int = 8
    total_timesteps: int = 100000
    reach_h: int = 100            # SET BY HAND
    q_width: int = 256
    act_width: int = 128
    act_std: float = 0.1
    batch_size_q: int = 256       # Matches Plain (50076) B=256 (vs 50210's 512)
    batch_size_act: int = 256
    u_q: int = 4
    u_act: int = 2
    lr_q: float = 3e-4
    lr_act: float = 3e-4
    alpha_copy: float = 0.10      # = 1 - beta_1 (0.9), single-mode momentum stability (Item 191)
    delay: float = 1000.0
    lag: float = 100.0
    max_grad_norm_q: float = 10.0
    max_grad_norm_other: float = 0.5
    env_threads: int = 4
    save_dir: str = "/var/tmp/oab/neon/one_life_shared_q_v2"
    plain_ref_dir: str = PLAIN_REF_DIR
    ref_50210_dir: str = REF_50210_DIR
    run_unit_tests: bool = True


class SharedQAgentV2:
    """Identical CUDA-graphed Shared-Q agent as v1 (supports arbitrary B_q and full state saving)."""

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


def _print_log_pair(label: str, tot_a: np.ndarray, tot_b: np.ndarray):
    Dh = len(tot_a)
    if np.all(tot_a > 0) and np.all(tot_b > 0):
        lr = np.log(tot_a / tot_b)
        m, se = float(lr.mean()), float(lr.std(ddof=1) / Dh ** 0.5)
        t = m / max(se, 1e-12)
        verdict = "A > B (> +2 SE)" if t > 2.0 else ("B > A (< -2 SE)" if t < -2.0 else "UNDECIDED (within 2 SE)")
        print(
            f"  {label:28s}: {m:+.3f} ± {se:.3f} (med {np.median(lr):+.3f}) | t={t:+.2f} | exp={np.exp(m):.3f}x "
            f"| win {(tot_a > tot_b).sum()}/{Dh} | {verdict}",
            flush=True,
        )
        print(f"    per-pair log ratios       : {[round(float(x), 3) for x in lr]}", flush=True)
    else:
        bad = [i for i in range(Dh) if not (tot_a[i] > 0 and tot_b[i] > 0)]
        diff = tot_a - tot_b
        print(f"  {label:28s}: UNDEFINED on pair(s) {bad}; raw diff={diff.mean()/1e3:+.1f}±{diff.std(ddof=1)/(1e3*Dh**0.5):.1f}k", flush=True)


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
    ref50210_m = torch.load(os.path.join(args.ref_50210_dir, "metrics.pt"), map_location="cpu", weights_only=False)
    assert list(plain_m["pair_seeds"]) == [args.seed + i for i in range(args.num_lives)]
    assert list(ref50210_m["pair_seeds"]) == [args.seed + i for i in range(args.num_lives)]
    plain_hist_ret = plain_m["hist"]["ret"][: args.num_lives]
    tot_plain = plain_hist_ret.sum(axis=1)
    late_plain = plain_hist_ret[:, -50:].mean(axis=1)
    tot_50210 = ref50210_m["tot_rets_sq"]
    late_50210 = ref50210_m["late50_sq"]

    Dh, T = args.num_lives, args.total_timesteps
    n_eps = T // H_EP
    assert T % H_EP == 0
    env = make_mujoco_vector_env(args.env_id, Dh, num_threads=min(Dh, args.env_threads), copy=False)
    O, A = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    copy_lag_turns = (args.reach_h - 1) / (args.alpha_copy * args.u_q)
    print(
        f"[COPY / MOMENTUM] beta_1=0.9 -> alpha_copy={args.alpha_copy:.2f}/upd (= 1-beta_1, Item 191), "
        f"u_q={args.u_q}/turn, B_q={args.batch_size_q} -> copy lag={copy_lag_turns:.1f}t, total upd/life={args.u_q * T:,}",
        flush=True,
    )

    t0 = time.perf_counter()
    agent = SharedQAgentV2(args, O, A, device)
    print(
        f"== {args.exp_name} (Dh={Dh} ONE shared Q(s,a,h) H={args.reach_h}, seeds={agent.seeds}, "
        f"T={T}, u_q={args.u_q}, B_q={args.batch_size_q}, u_act={args.u_act}, alpha={args.alpha_copy}) "
        f"built & captured in {time.perf_counter() - t0:.1f}s ==",
        flush=True,
    )

    ts_tag = int(time.time())
    writers = []
    for d in range(Dh):
        w = SummaryWriter(f"runs/{args.env_id}__{args.exp_name}_c{d}__s{agent.seeds[d]}__{ts_tag}")
        w.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in (vars(args) | {"copy": d}).items()))
        writers.append(w)

    out_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    # Save birth act_P (index 0) and every episode end (indices 1..n_eps) for Part C!
    act_P_eps = torch.empty(n_eps + 1, Dh, agent.act_P.shape[1], dtype=torch.float32)
    s_norms_eps = np.empty((n_eps, Dh, 2 * O), dtype=np.float32)
    act_P_eps[0].copy_(agent.act_P.detach().cpu())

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

            act_P_eps[ep + 1].copy_(agent.act_P.detach().cpu())
            s_norms_eps[ep] = s_norms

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

            elapsed = time.perf_counter() - t_loop0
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

            if ep in (0, 1, 2, 4, 9) or (ep + 1) % 10 == 0 or ep == n_eps - 1:
                tot_sq_k = np.nansum(hist["ret"][:, : ep + 1], axis=1) / 1000.0
                tot_pl_k = np.nansum(plain_hist_ret[:, : ep + 1], axis=1) / 1000.0
                rp = plain_hist_ret[:, ep]
                print(
                    f"ep {ep:3d} (t={t:6d}) | PLAIN med={np.median(rp):+5.0f} ({tot_pl_k.mean():5.1f}k) "
                    f"| SQ_B{args.batch_size_q} med={np.median(ep_ret):+5.0f} ({tot_sq_k.mean():5.1f}k, Q{args.reach_h}={np.median(sums[:,3]):+6.1f}, "
                    f"r1={np.median(sums[:,1]):4.2f}, rH={np.median(sums[:,2]):4.2f}, g={np.median(sums[:,4]):4.1f}, mv={np.median(move_1k):.3f}) "
                    f"| {elapsed:5.1f}s ({sps:.0f} t/s, {Dh*sps:.0f} agg)",
                    flush=True,
                )

            if ep in (24, 49, n_eps - 1):
                ckpt = {
                    "ep": ep, "step": t, "args": vars(args), "pair_seeds": agent.seeds,
                    "act_P": agent.act_P.detach().cpu(),
                    "q_P": agent.q_P.detach().cpu(),
                    "q_targ_P": agent.q_targ_P.detach().cpu(),
                    "s_norms": s_norms.copy(),
                }
                if ep == n_eps - 1:
                    ckpt.update({
                        "q_m1": agent.q_m1.detach().cpu(),
                        "q_m2": agent.q_m2.detach().cpu(),
                        "pow_q": agent.pow_q.detach().cpu(),
                    })
                torch.save(ckpt, os.path.join(out_dir, f"ckpt_ep{ep:03d}.pt"))

            timer.reset()
            ep_ret[:] = 0.0
            at_lim[:] = 0

    tot_sq = hist["ret"].sum(axis=1)
    late_sq = hist["ret"][:, -50:].mean(axis=1)
    stuck_sq = int((late_sq < 2500.0).sum())
    stuck_pl = int((late_plain < 2500.0).sum())

    torch.save(
        {
            "args": vars(args), "pair_seeds": agent.seeds, "hist": hist,
            "tot_rets_sq": tot_sq, "late50_sq": late_sq, "stuck_sq": stuck_sq,
            "tot_rets_plain": tot_plain, "late50_plain": late_plain, "stuck_plain": stuck_pl,
            "tot_rets_50210": tot_50210, "late50_50210": late_50210,
        },
        os.path.join(out_dir, "metrics.pt"),
    )
    # Save lived rows + every-episode act_P & s_norms for Parts B and C (~200 MB)
    torch.save(
        {
            "args": vars(args), "pair_seeds": agent.seeds,
            "life": agent.life.detach().cpu(),        # (8, 100000, 41) float32
            "act_P_eps": act_P_eps,                   # (101, 8, W_act) float32 (idx 0 = birth, idx t = end of ep t)
            "s_norms_eps": s_norms_eps,               # (100, 8, 2*O) float32
            "ep_rets": hist["ret"].copy(),            # (8, 100) float64
        },
        os.path.join(out_dir, "traj_life.pt"),
    )

    print(f"\n=== FINAL PAIRED SUMMARY (PART A): {args.exp_name} (B_q={args.batch_size_q}, H={args.reach_h}, T={T}, {time.perf_counter()-t_loop0:.1f}s) ===", flush=True)
    print(f"  PLAIN (50076, B=256) total (k): mean={tot_plain.mean()/1e3:6.1f} ± {tot_plain.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_plain)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_plain]}", flush=True)
    print(f"  50210 (SQ,    B=512) total (k): mean={tot_50210.mean()/1e3:6.1f} ± {tot_50210.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_50210)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_50210]}", flush=True)
    print(f"  THIS  (SQ,    B={args.batch_size_q:3d}) total (k): mean={tot_sq.mean()/1e3:6.1f} ± {tot_sq.std(ddof=1)/(1e3*Dh**0.5):4.1f} (med {np.median(tot_sq)/1e3:6.1f}) | {[round(float(x)/1e3, 1) for x in tot_sq]}", flush=True)
    _print_log_pair("log(SQ_B256 / PLAIN_50076)", tot_sq, tot_plain)
    _print_log_pair("log(SQ_B256 / SQ_B512_50210)", tot_sq, tot_50210)
    print(f"  late-50: PLAIN mean={late_plain.mean():+6.0f} (med {np.median(late_plain):+6.0f}, stuck {stuck_pl}/{Dh}) | {[round(float(x),0) for x in late_plain]}", flush=True)
    print(f"  late-50: 50210 mean={late_50210.mean():+6.0f} (med {np.median(late_50210):+6.0f}, stuck 0/{Dh}) | {[round(float(x),0) for x in late_50210]}", flush=True)
    print(f"  late-50: B={args.batch_size_q:3d} mean={late_sq.mean():+6.0f} (med {np.median(late_sq):+6.0f}, stuck {stuck_sq}/{Dh}) | {[round(float(x),0) for x in late_sq]}", flush=True)
    print(f"  Saved checkpoints, metrics, and traj_life.pt to {out_dir}", flush=True)
    for w in writers:
        w.close()
    env.close()


if __name__ == "__main__":
    main()
