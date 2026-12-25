"""NGO-Interleaved-v3: 1:2 Interleaved Learned-Optimizer Actor-Critic with K=1 Zero-EMA Bayesian Critic.

Key ideas & breakthrough over v1/v2 (strictly K=1, 100% Zero-EMA, Zero V(s), Model-Free, 20k-40k+ SPS):
1. Breaks the wave-tournament actor starvation bottleneck (v1 had only ~3,500 actor commits in 8M steps):
   - Every wave (`E=32, H=32 -> 1,024` transitions), `U_psi(ctx_k, s_hist)` runs ONCE to synthesize
     cross-layer per-neuron optimizer fields `(gain_q_m, gain_prev_m, leap_m, gate, base_alpha)`
     from all 237 actor neurons + V(s)-cancelled critic cross-covariance `C_node_critic`.
   - Inside a SINGLE explicit `torch.cuda.CUDAGraph()`, the learner executes `32` BF16 NS3 Muon
     critic updates (`B=512, n_step=3`) INTERLEAVED 2:1 with `16` actor updates (`125,000` actor
     updates over 8M steps — 35x higher actor bandwidth than v1!) applying `U_psi`'s synthesized
     per-neuron preconditioning, zero-EMA online momentum (`gain_prev_m * delta_prev`), rank-4
     cross-layer leaps (`leap_m`), and OOD brake (`gate`) to memoryless per-layer NS3 Muon actor grads.
2. Multi-scale 6D action + coherent policy-space exploration across all `E=32` parallel envs:
   - Env 0 runs clean deterministic `theta_k`; Envs 1..31 use log-spaced Gaussian action noise
     `sigma_e in [0.05, 0.30]` (plus coherent antithetic `U_psi` perturbations on envs 17..31),
     giving the `K=1` critic dense, high-SNR local 6D `dQ/da` coverage around `pi(s)` with
     strictly 1 host actor forward pass per step during acting and deterministic evaluation.
3. Out-of-time post-reality pathwise meta-learning (`L_post_path` inside CUDA-graphed `vmap(grad)`):
   - Differentiates `U_psi(ctx_w, s_hist_w)` through post-reality `Q_{k+1}` (updated on real MuJoCo
     physics 1..8 waves after `ctx_w` was computed) with exact unbiased cross-wave James-Stein SNR
     gating and 5-iter Newton-Schulz EMA-free Muon. Strictly zero EMAs anywhere.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, vjp, vmap
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.ngo.k1_zeroema_critic_v1 import rms_norm_inv
from cleanrl.ngo.k1_zeroema_muon_critic_v1 import zeropower_via_newtonschulz5_bf16
from cleanrl.ngo.k1_zeroema_muon_critic_v2 import (
    K1MuonCriticConfigV2,
    K1ZeroEMAMuonCriticV2,
    functional_clean_q_v2,
)
from cleanrl.ngo.neuron_graph_opt_v1 import (
    NGOMultiEnvHostPolicy,
    NeuronGraphOpt,
    OperatorContext,
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    UniformReplayBuffer,
    _node_incident_stats,
    compute_n_step_wave_batch,
    evaluate,
    lift_obs_np,
    lifted_obs_dim,
    rms_norm_unit,
    save_checkpoint,
    transform_obs_torch,
    unit_norm_flat_nosync,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

try:
    IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
except OSError:
    IMPLEMENTATION_SHA256 = "unknown"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args:
    exp_name: str = "bng_v30_k1_v3_ngo"
    """experiment name (e.g. bng_v29_k1_v3_ctrl or bng_v30_k1_v3_ngo)"""
    seed: int = 1
    """random seed"""
    env_id: str = "HalfCheetah-v4"
    """Gymnasium MuJoCo environment id"""
    total_timesteps: int = 8_000_000
    """total environment transitions (including phase warmup)"""
    num_envs: int = 32
    """parallel environments E"""
    wave_horizon: int = 32
    """transitions per env per wave (1,024 trans/wave -> 25k-40k+ SPS!)"""
    env_threads: int = 4
    """native MuJoCo worker threads"""
    env_backend: Literal["native", "threaded", "sync"] = "native"
    """vector env backend"""
    stagger_phases: bool = True
    """stagger initial episode ages with stochastic warmup"""
    capture_video: bool = False
    """record video of env 0 (forces sync backend)"""
    run_dir: str = ""
    """optional explicit run output directory"""

    # Actor & Observation Normalization
    obs_lift: Literal["none", "perdim_fourier"] = "none"
    """optional periodic lift"""
    actor_hidden_dim: int = 64
    """SiTU-GLU actor trunk width H (m = 43 -> P = 12,860 for HalfCheetah)"""
    readout_init_gain: float = 0.01
    """orthogonal gain for actor readout w3"""

    # K=1 Zero-EMA Predict-Then-Update Critic (v2)
    critic_hidden_dim: int = 256
    """K=1 Pure-Q critic hidden dimension"""
    gamma: float = 0.99
    """discount factor"""
    beta_lcb: float = 0.25
    """critic Bellman LCB conservatism multiplier"""
    beta_act: float = 0.0
    """actor objective epistemic penalty multiplier (Q - beta_act * sigma_Q)"""
    beta_meta: float = 0.25
    """meta-loss L_post_path epistemic conservatism multiplier"""
    critic_hard_copy_every: int = 32
    """zero-EMA periodic hard-copy target snapshot interval (1 copy every wave!)"""
    critic_muon_lr: float = 3.0e-3
    """memoryless NS3 Muon step size for critic trunk"""
    critic_q3_eta: float = 0.08
    """exact Lipschitz-normalized readout step size on un-normalized phi"""
    critic_prior_var_phi: float = 4.0
    """feature-space Riccati-Bayesian prior variance for sigma_Q"""
    critic_riccati_drift_frac: float = 5e-4
    """zero-EMA state-space Riccati covariance predict rate per update (applied BEFORE update!)"""
    critic_belief_every: int = 64
    """Predict-then-Update FP64 M_phi flush interval in critic updates (every 2 waves)"""
    critic_ns_steps: int = 3
    """Newton-Schulz iterations for critic Muon"""
    target_noise_std: float = 0.10
    """low-bias target policy smoothing std"""
    target_noise_clip: float = 0.25
    """target policy smoothing clip"""
    action_rank_weight: float = 0.02
    """conditional action-rank auxiliary loss weight"""
    compile_fast: bool = True
    """compile & CUDA-graph all hot GPU phases"""

    # Interleaved Schedule & Replay
    buffer_size: int = 300_000
    """GPU uniform replay buffer capacity (fresh & on-manifold for 3-step returns)"""
    learning_starts: int = 10_000
    """recorded random transitions before learning starts"""
    n_step: int = 3
    """in-wave N-step Bellman horizon (clean low-bias contraction under noisy exploration)"""
    critic_updates_per_wave: int = 32
    """K1 critic updates per wave (at B=512 -> 16,384 trans-upd/wave, 250k steps over 8M)"""
    policy_freq: int = 2
    """interleaved actor update every N critic updates (16 actor updates/wave -> 125k over 8M!)"""
    critic_batch_size: int = 512
    """minibatch size per critic & actor update"""
    critic_fresh_frac: float = 0.20
    """fraction of minibatch drawn from the latest wave"""
    context_batch_size: int = 256
    """replay batch size for operator context extraction"""
    explore_noise_min: float = 0.05
    """minimum per-env Gaussian action exploration std (env 1; env 0 is deterministic 0.0)"""
    explore_noise_max: float = 0.30
    """maximum per-env Gaussian action exploration std (log-spaced across envs 1..E-1)"""
    param_explore_scale: float = 0.01
    """mild coherent parameter-space exploration scale on upper half of envs (16..31)"""

    # Interleaved Learned Optimizer U_psi (NeuronGraphOpt)
    freeze_psi: bool = False
    """Control A (--freeze-psi: pure interleaved Muon actor) vs Treatment (--no-freeze-psi: live U_psi!)"""
    actor_muon_lr: float = 1.5e-3
    """base per-step actor Muon step size (16 steps/wave -> ~0.024 wave budget; U_psi modulates via gate & heads!)"""
    actor_wd: float = 1e-4
    """mild weight decay on actor 2D weights"""
    d_model: int = 48
    """NeuronGraphOpt Transformer width"""
    n_heads: int = 4
    """NeuronGraphOpt attention heads"""
    ffn_m: int = 32
    """NeuronGraphOpt SiLU-GLU FFN inner width"""
    leap_rank: int = 4
    """Path 2 low-rank cross-layer leap rank r"""
    z_dim: int = 8
    """proposal latent dimension"""
    hist_len: int = 8
    """FIFO outcome history token length L"""
    meta_window: int = 8
    """FIFO meta-buffer length K_win for unbiased cross-wave SNR gating"""
    lambda_wd: float = 1e-3
    """L2 weight decay on U_psi residual heads"""
    psi_lr: float = 2.0e-3
    """EMA-free Muon step size for U_psi"""
    psi_lr_1d_mult: float = 0.25
    """relative step size multiplier for 1D parameters of U_psi"""
    meta_eval_batch: int = 64
    """state batch size per wave in L_post_path vmap(grad)"""

    # Evaluation, Logging & Checkpointing
    eval_freq: int = 100_000
    """deterministic anchor evaluation interval in env steps"""
    eval_eps: int = 10
    """episodes per deterministic evaluation"""
    log_interval_waves: int = 25
    """logging cadence in waves (25 waves = 25,600 env steps)"""
    save_model: bool = True
    """save periodic and final checkpoints"""
    checkpoint_interval: int = 2_000_000
    """periodic checkpoint interval in env steps"""


# ---------------------------------------------------------------------------
# Pure-Tensor Actor Muon Step Modulated by U_psi Synthesized Fields
# ---------------------------------------------------------------------------


def synthesize_u_psi_fields(
    u_psi: NeuronGraphOpt,
    channels: torch.Tensor,
    c_node_critic: torch.Tensor,
    node_stats: torch.Tensor,
    c_glob_base: torch.Tensor,
    z_e: torch.Tensor,
    s_hist: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run U_psi Transformer once to synthesize flat [P] per-weight modulation fields:
    - gain_q    [P]: per-weight multiplier on current Muon gradient (== 1.0 identically at init!)
    - gain_prev [P]: per-weight zero-EMA online momentum multiplier on delta_prev (== 0.0 at init!)
    - leap_flat [P]: rank-4 non-gradient cross-layer leap direction (== 0.0 identically at init!)
    - gate      scalar: global step-size & OOD brake (== 1.0 identically at init!)
    - base_alpha scalar: learned base step size F.softplus(alpha_0) (== actor_muon_lr at init!)
    """
    layout = u_psi.layout
    if z_e.ndim == 1:
        z_e = z_e.unsqueeze(0)
    e_cand = z_e.shape[0]

    m_v = u_psi.p_c(c_node_critic)
    node_in = torch.cat([m_v, node_stats], dim=-1)
    h_nodes_base = u_psi.node_in_proj(node_in) + u_psi.layer_type_embed(u_psi.node_type_ids)

    c_glob = torch.cat([c_glob_base.unsqueeze(0).expand(e_cand, -1), z_e], dim=-1)
    film_gamma, film_beta = u_psi.film_mlp(c_glob).chunk(2, dim=-1)
    h_nodes = (1.0 + film_gamma.unsqueeze(1)) * h_nodes_base.unsqueeze(0) + film_beta.unsqueeze(1)

    h_hist = (u_psi.hist_in_proj(s_hist) + u_psi.hist_pos_embed).unsqueeze(0).expand(e_cand, -1, -1)
    tokens = torch.cat([h_nodes, h_hist], dim=1)
    for block in u_psi.blocks:
        tokens = block(tokens)
    tokens = u_psi.final_norm(tokens)

    h_out_nodes = tokens[:, : layout.num_nodes, :]
    h_glob = tokens.mean(dim=1)
    group_h = [h_out_nodes[:, sl, :] for sl in layout.group_slices]

    gate_in = torch.cat([h_glob, c_glob], dim=-1)
    gate = 2.0 * torch.sigmoid(u_psi.gate_head(gate_in).squeeze(-1))  # [E_cand], == 1.0 at init
    base_alpha = F.softplus(u_psi.alpha_0)
    inv_sqrt_r = 1.0 / math.sqrt(float(u_psi.leap_rank))

    gq_parts: list[torch.Tensor] = []
    gp_parts: list[torch.Tensor] = []
    lp_parts: list[torch.Tensor] = []

    for name in layout.MATRIX_NAMES:
        out_g, in_g = layout.matrix_groups[name]
        # Channel 0 = gain on current Muon grad; Channel 4 = zero-EMA online momentum on delta_prev!
        l_m = F.softsign(u_psi.l_heads[name](group_h[out_g]))  # [E, out, 5]
        r_m = F.softsign(u_psi.r_heads[name](group_h[in_g]))   # [E, in, 5]

        # Symmetric (1 + L)(1 + R) around 1.0 for gain_q (exact 1.0 at init, bounded in [0, 4])
        gq_m = (1.0 + l_m[:, :, 0].unsqueeze(-1)) * (1.0 + r_m[:, :, 0].unsqueeze(-2))
        # Symmetric (1 + L)(1 + R) - 1 around 0.0 for online momentum (exact 0.0 at init, immediate grad!)
        gp_m = (1.0 + l_m[:, :, 4].unsqueeze(-1)) * (1.0 + r_m[:, :, 4].unsqueeze(-2)) - 1.0

        u_m = F.softsign(u_psi.u_heads[name](group_h[out_g]))
        v_m = F.softsign(u_psi.v_heads[name](group_h[in_g]))
        lp_m = inv_sqrt_r * torch.bmm(u_m, v_m.transpose(1, 2))

        gq_parts.append(gq_m.reshape(e_cand, -1))
        gp_parts.append(gp_m.reshape(e_cand, -1))
        lp_parts.append(lp_m.reshape(e_cand, -1))

    l_b3 = F.softsign(u_psi.b3_l_head(group_h[5]))  # [E, A, 5]
    gq_parts.append(1.0 + l_b3[:, :, 0])
    gp_parts.append(l_b3[:, :, 4])
    lp_parts.append(F.softsign(u_psi.b3_leap_head(group_h[5]).squeeze(-1)))

    gain_q = torch.cat(gq_parts, dim=-1)[0]      # [P]
    gain_prev = torch.cat(gp_parts, dim=-1)[0]   # [P]
    leap_flat = torch.cat(lp_parts, dim=-1)[0]   # [P]
    return gain_q, gain_prev, leap_flat, gate[0], base_alpha


def compute_actor_muon_update(
    layout: SiTUGLUActorLayout,
    g_raw: torch.Tensor,
    delta_prev: torch.Tensor,
    gain_q: torch.Tensor,
    gain_prev: torch.Tensor,
    leap_flat: torch.Tensor,
    gate: torch.Tensor,
    base_alpha: torch.Tensor,
    ns_steps: int = 3,
) -> torch.Tensor:
    """Compute one memoryless per-layer NS3 Muon actor step modulated by U_psi's synthesized fields.

    At step 0 (gain_q=1, gain_prev=0, leap=0, gate=1): exact per-layer NS3 Muon ascent!
    """
    parts: list[torch.Tensor] = []
    step_sc = gate * base_alpha
    for name in layout.MATRIX_NAMES:
        sl = layout.slices[name]
        r, c = layout.shapes[name]
        gm = g_raw[sl].view(r, c)
        gn = gm.square().sum().sqrt()
        orth = zeropower_via_newtonschulz5_bf16(gm, steps=ns_steps)
        aspect = math.sqrt(max(float(r), float(c)) / min(float(r), float(c)))
        om = torch.where(gn > 1e-12, orth * aspect, torch.zeros_like(orth))

        # Scale-matched unit delta_prev for zero-EMA online momentum
        dp_m = delta_prev[sl].view(r, c)
        dp_n = dp_m.square().sum().sqrt()
        om_n = om.square().sum().sqrt()
        dp_matched = torch.where(dp_n > 1e-12, dp_m * (om_n / dp_n.clamp_min(1e-12)), torch.zeros_like(dp_m))

        gq_m = gain_q[sl].view(r, c)
        gp_m = gain_prev[sl].view(r, c)
        lp_m = leap_flat[sl].view(r, c)
        # Keep leap scale matched to Muon spectral step
        d_m = step_sc * (gq_m * om + 0.5 * gp_m * dp_matched + 0.25 * aspect * lp_m)
        parts.append(d_m.reshape(-1))

    # Readout bias b3: unit-norm ascent modulated by U_psi
    sl_b = layout.sl_b3
    gb = g_raw[sl_b]
    gbn = gb.square().sum().sqrt()
    ob = torch.where(gbn > 1e-12, gb / gbn.clamp_min(1e-12), torch.zeros_like(gb))
    dp_b = delta_prev[sl_b]
    dp_bn = dp_b.square().sum().sqrt()
    dp_b_matched = torch.where(dp_bn > 1e-12, dp_b / dp_bn.clamp_min(1e-12), torch.zeros_like(dp_b))
    d_b = (0.5 * step_sc) * (gain_q[sl_b] * ob + 0.5 * gain_prev[sl_b] * dp_b_matched + 0.25 * leap_flat[sl_b])
    parts.append(d_b)

    return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Meta-Wave Record for Out-of-Time Post-Reality L_post_path
# ---------------------------------------------------------------------------


@dataclass
class InterleavedMetaRecord:
    ctx: OperatorContext
    s_hist: torch.Tensor        # [L, 24]
    theta_start: torch.Tensor   # [P] actor weights at start of wave
    g_raw_start: torch.Tensor   # [P] actor raw gradient at start of wave
    d_prev_start: torch.Tensor  # [P] previous step at start of wave
    s_eval_raw: torch.Tensor    # [B_eval, raw_obs_dim]


# ---------------------------------------------------------------------------
# NGOInterleavedAgentV3
# ---------------------------------------------------------------------------


class NGOInterleavedAgentV3:
    """Strictly K=1 Zero-EMA Critic + 1:2 Interleaved CUDA-Graphed U_psi Learned Optimizer."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self.args = args
        self.device = torch.device(device)
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)

        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, hidden_dim=args.actor_hidden_dim)
        self.theta = self.layout.init_single(self.device, readout_gain=args.readout_init_gain)
        self.delta_prev = torch.zeros_like(self.theta)

        self.k1_cfg = K1MuonCriticConfigV2(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            hidden_dim=args.critic_hidden_dim,
            gamma=args.gamma,
            beta_lcb=args.beta_lcb,
            hard_copy_every=args.critic_hard_copy_every,
            muon_lr=args.critic_muon_lr,
            q3_eta=args.critic_q3_eta,
            prior_var_phi=args.critic_prior_var_phi,
            riccati_drift_frac=args.critic_riccati_drift_frac,
            belief_every=args.critic_belief_every,
            action_rank_weight=args.action_rank_weight,
            target_noise_std=args.target_noise_std,
            target_noise_clip=args.target_noise_clip,
            ns_steps=args.critic_ns_steps,
            compile_graph=args.compile_fast,
        )
        self.k1 = K1ZeroEMAMuonCriticV2(self.k1_cfg, device=self.device)
        critic_feat_dim = int(args.critic_hidden_dim)

        # NeuronGraphOpt U_psi: alpha_0 initialized at args.actor_muon_lr (1.5e-3)
        self.u_psi = NeuronGraphOpt(
            self.layout,
            critic_feat_dim=critic_feat_dim,
            d_model=args.d_model,
            n_heads=args.n_heads,
            ffn_m=args.ffn_m,
            leap_rank=args.leap_rank,
            z_dim=args.z_dim,
            hist_len=args.hist_len,
            init_rel_step=args.actor_muon_lr,
            max_rel_step=0.25,
            z_prior_scale=0.35,
        ).to(self.device)
        with torch.no_grad():
            for name in self.layout.MATRIX_NAMES:
                self.u_psi.u_heads[name].weight.mul_(5.0)
                self.u_psi.v_heads[name].weight.mul_(5.0)

        self.psi_params = list(self.u_psi.parameters())
        self.psi_named = list(self.u_psi.named_parameters())
        self._res_head_names = {
            n for n, _ in self.u_psi.named_parameters()
            if n.startswith(("l_heads.", "r_heads.", "u_heads.", "v_heads.", "b3_l_head.", "b3_leap_head.", "gate_head."))
        }

        # Static GPU operator-field buffers read directly by the interleaved CUDA graph!
        p_tot = self.layout.total_params
        self._gain_q = torch.ones((p_tot,), device=self.device, dtype=torch.float32)
        self._gain_prev = torch.zeros((p_tot,), device=self.device, dtype=torch.float32)
        self._leap_flat = torch.zeros((p_tot,), device=self.device, dtype=torch.float32)
        self._gate_t = torch.ones((), device=self.device, dtype=torch.float32)
        self._base_alpha_t = torch.tensor(float(args.actor_muon_lr), device=self.device, dtype=torch.float32)

        pinned = self.device.type == "cuda"
        self._z_zero_1 = torch.zeros((1, args.z_dim), device=self.device, dtype=torch.float32)
        self._log_step_pin = torch.zeros((), dtype=torch.float32, pin_memory=pinned)
        self._log_step_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._obs_stats_pin = torch.empty((2, raw_obs_dim), dtype=torch.float32, pin_memory=pinned)
        self._obs_stats_gpu = torch.empty((2, raw_obs_dim), device=self.device, dtype=torch.float32)
        self._last_wave_vec = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=self.device
        )

        self.replay = UniformReplayBuffer(args.buffer_size, raw_obs_dim, act_dim, self.device, gamma=args.gamma)
        self.s_hist = torch.zeros((args.hist_len, 24), dtype=torch.float32, device=self.device)
        self.meta_buffer: deque[InterleavedMetaRecord] = deque(maxlen=args.meta_window)

        self.obs_mean = torch.zeros(raw_obs_dim, dtype=torch.float32, device=self.device)
        self.obs_inv_std = torch.ones(raw_obs_dim, dtype=torch.float32, device=self.device)
        self.critic_steps = 0
        self.actor_steps = 0
        self.meta_steps = 0
        self.wave_count = 0

        self._torch_gen = torch.Generator(device=self.device)
        self._torch_gen.manual_seed(args.seed + 1337)

        # Compiled / CUDA-graphed caches
        self._ctx_cache: dict[int, Any] = {}
        self._synth_entry: Any = None
        self._interleaved_cache: dict[tuple[int, int], Any] = {}
        self._meta_fn: Any = None
        self._meta_entry: Any = None
        self._build_synth_fn()
        if not args.freeze_psi:
            self._build_batched_meta_step_v3()

    @torch.no_grad()
    def sync_obs_stats(self, obs_norm: TrackingPooledObsNorm) -> None:
        self._obs_stats_pin[0].copy_(torch.from_numpy(np.asarray(obs_norm.means[0], dtype=np.float32)))
        self._obs_stats_pin[1].copy_(
            torch.from_numpy(np.asarray(1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=np.float32))
        )
        self._obs_stats_gpu.copy_(self._obs_stats_pin, non_blocking=(self.device.type == "cuda"))
        self.obs_mean.copy_(self._obs_stats_gpu[0])
        self.obs_inv_std.copy_(self._obs_stats_gpu[1])

    def _transform_obs(self, s_raw: torch.Tensor) -> torch.Tensor:
        return transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)

    def _build_synth_fn(self) -> None:
        u_psi = self.u_psi

        def _synth(ch, cn, ns, cg, ze, sh):
            return synthesize_u_psi_fields(u_psi, ch, cn, ns, cg, ze, sh)

        self._synth_fn = (
            torch.compile(_synth, mode="default", fullgraph=True)
            if (self.args.compile_fast and self.device.type == "cuda")
            else _synth
        )

    @torch.no_grad()
    def _run_synth_fields(self, ctx: OperatorContext) -> None:
        """Synthesize U_psi's per-neuron modulation fields once per wave into static GPU buffers."""
        if self.args.freeze_psi:
            self._gain_q.fill_(1.0)
            self._gain_prev.zero_()
            self._leap_flat.zero_()
            self._gate_t.fill_(1.0)
            self._base_alpha_t.fill_(float(self.args.actor_muon_lr))
            return

        args_in = (ctx.channels, ctx.c_node_critic, ctx.node_stats, ctx.c_glob_base, self._z_zero_1, self.s_hist)
        if not (self.args.compile_fast and self.device.type == "cuda"):
            gq, gp, lp, gt, ba = self._synth_fn(*args_in)
            self._gain_q.copy_(gq)
            self._gain_prev.copy_(gp)
            self._leap_flat.copy_(lp)
            self._gate_t.copy_(gt)
            self._base_alpha_t.copy_(ba)
            return

        if self._synth_entry is None:
            bufs = tuple(t.detach().clone() for t in args_in)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._synth_fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gq, gp, lp, gt, ba = self._synth_fn(*bufs)
                self._gain_q.copy_(gq)
                self._gain_prev.copy_(gp)
                self._leap_flat.copy_(lp)
                self._gate_t.copy_(gt)
                self._base_alpha_t.copy_(ba)
            torch.cuda.synchronize(self.device)
            self._synth_entry = (g, bufs)
        else:
            g, bufs = self._synth_entry
            for b, src in zip(bufs, args_in):
                b.copy_(src)
        g.replay()

    def _build_batched_meta_step_v3(self) -> None:
        """CUDA-graphed vmap(grad) out-of-time post-reality L_post_path optimizing U_psi's synthesized fields!"""
        args = self.args
        u_psi = self.u_psi
        layout = self.layout
        k1 = self.k1
        c_params = k1._params
        psi_names = [n for n, _ in self.psi_named]
        psi_params = [p for _, p in self.psi_named]
        res_head_mask = [n in self._res_head_names for n in psi_names]
        beta_meta = float(args.beta_meta)
        lam_wd = float(args.lambda_wd)
        lr = float(args.psi_lr)
        lr_1d_mult = float(args.psi_lr_1d_mult)
        aspects = [
            math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1]))) if (p.ndim == 2 and min(p.shape) >= 2) else 0.0
            for p in psi_params
        ]
        buffers = dict(u_psi.named_buffers())
        z_zero_1 = self._z_zero_1

        # Helper wrapper calling synthesize_u_psi_fields under functional_call
        class _SynthModule(nn.Module):
            def __init__(self, mod: NeuronGraphOpt):
                super().__init__()
                self.mod = mod

            def forward(self, ch, cn, ns, cg, ze, sh):
                return synthesize_u_psi_fields(self.mod, ch, cn, ns, cg, ze, sh)

        synth_mod = _SynthModule(u_psi)
        synth_names = [f"mod.{n}" for n in psi_names]
        synth_buffers = {f"mod.{k}": v for k, v in buffers.items()}

        def _single_wave_loss(
            p_tuple: tuple[torch.Tensor, ...],
            channels: torch.Tensor,
            c_node_critic: torch.Tensor,
            node_stats: torch.Tensor,
            c_glob_base: torch.Tensor,
            s_hist: torch.Tensor,
            theta_w: torch.Tensor,
            g_raw_w: torch.Tensor,
            d_prev_w: torch.Tensor,
            x_eval_w: torch.Tensor,
        ) -> torch.Tensor:
            p_and_b = {n: t for n, t in zip(synth_names, p_tuple)}
            p_and_b.update(synth_buffers)
            gain_q, gain_prev, leap_flat, gate, base_alpha = functional_call(
                synth_mod, p_and_b, (channels, c_node_critic, node_stats, c_glob_base, z_zero_1, s_hist), strict=False
            )
            # Apply 4-step scaled equivalent wave displacement from theta_w using U_psi's synthesized fields!
            d_step = compute_actor_muon_update(
                layout, g_raw_w, d_prev_w, gain_q, gain_prev, leap_flat, gate, base_alpha * 4.0, ns_steps=3
            )
            theta_next = theta_w + d_step
            a_next = layout.forward_single_fast(x_eval_w, theta_next)
            a_base = layout.forward_single_fast(x_eval_w, theta_w)
            q_next, phi_next_raw = functional_clean_q_v2(c_params, x_eval_w, a_next)
            q_base, _ = functional_clean_q_v2(c_params, x_eval_w, a_base)
            phi_next, _ = rms_norm_inv(phi_next_raw)
            sig_next = torch.sqrt(
                (k1.R_t * (phi_next @ k1.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * k1.scale_var)
            )
            q_scale = q_base.detach().std(unbiased=False).clamp_min(1e-6)
            total = -((q_next - q_base.detach()) - beta_meta * sig_next).mean() / q_scale

            if lam_wd > 0.0:
                wd_sum = torch.zeros((), device=channels.device, dtype=channels.dtype)
                for p_t, is_res in zip(p_tuple, res_head_mask):
                    if is_res:
                        wd_sum = wd_sum + p_t.square().sum()
                total = total + lam_wd * wd_sum
            return total

        gv_single = grad_and_value(_single_wave_loss)
        vmapped_gv = vmap(gv_single, in_dims=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0))

        def _batched_step(ch_b, cn_b, ns_b, cg_b, sh_b, th_b, gr_b, dp_b, xe_b):
            p_tuple = tuple(psi_params)
            k_waves = ch_b.shape[0]
            grads_b, losses_b = vmapped_gv(p_tuple, ch_b, cn_b, ns_b, cg_b, sh_b, th_b, gr_b, dp_b, xe_b)
            active_gates = []
            for p, g_stack, asp in zip(psi_params, grads_b, aspects):
                g_bar = g_stack.mean(dim=0)
                g_norm = g_bar.norm(p=2)
                active = g_norm > 1e-12
                diffs = g_stack - g_bar.unsqueeze(0)
                s2 = diffs.square().sum() / float(max(k_waves - 1, 1))
                mean_sq = g_bar.square().sum()
                snr_gate = torch.where(
                    mean_sq > 1e-12,
                    (1.0 - (s2 / float(k_waves)) / mean_sq.clamp_min(1e-12)).clamp(0.0, 1.0),
                    torch.zeros_like(mean_sq),
                )
                active_gates.append(torch.where(active, snr_gate, torch.zeros_like(snr_gate)))
                if asp > 0.0:
                    orth = zeropower_via_newtonschulz5_bf16(g_bar, steps=5)
                    step_sc = torch.where(active, -(lr * asp) * snr_gate, torch.zeros_like(snr_gate))
                    p.add_(orth * step_sc)
                else:
                    step_dir = g_bar / g_norm.clamp_min(1e-12)
                    step_sc = torch.where(active, -(lr * lr_1d_mult) * snr_gate, torch.zeros_like(snr_gate))
                    p.add_(step_dir * step_sc)
            return torch.stack(active_gates).mean(), losses_b.mean()

        self._meta_fn = (
            torch.compile(_batched_step, mode="default", fullgraph=True)
            if (args.compile_fast and self.device.type == "cuda")
            else _batched_step
        )

    @torch.no_grad()
    def _run_graphed_meta_step(self, *args_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fn = self._meta_fn
        if not (self.args.compile_fast and self.device.type == "cuda"):
            return fn(*args_in)
        if self._meta_entry is None:
            bufs = tuple(t.detach().clone() for t in args_in)
            saved_psi = [p.detach().clone() for p in self.psi_params]
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_snr, out_loss = fn(*bufs)
            torch.cuda.synchronize(self.device)
            torch._foreach_copy_(self.psi_params, saved_psi)
            self._meta_entry = (g, bufs, out_snr, out_loss)
        else:
            g, bufs, out_snr, out_loss = self._meta_entry
            for b, src in zip(bufs, args_in):
                b.copy_(src)
        g.replay()
        return out_snr.clone(), out_loss.clone()

    def _get_ctx_graph(self, batch_size: int):
        entry = self._ctx_cache.get(batch_size)
        if entry is not None:
            return entry

        layout = self.layout
        k1 = self.k1
        c_params = k1._params
        s_dim, h_dim, m_dim, a_dim = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
        sl_gu1, sl_d1, sl_gu2, sl_d2, sl_w3, sl_b3 = (
            layout.sl_gu1, layout.sl_d1, layout.sl_gu2, layout.sl_d2, layout.sl_w3, layout.sl_b3
        )
        n_nodes = layout.num_nodes
        g_sl_1, g_sl_3, g_sl_5 = layout.group_slices[1], layout.group_slices[3], layout.group_slices[5]
        half_b = max(1, batch_size // 2)
        n_chunks = min(4, batch_size)
        chunk_bounds = [(c * batch_size // n_chunks, (c + 1) * batch_size // n_chunks) for c in range(n_chunks)]
        c_mask = torch.zeros((n_chunks, batch_size, 1), device=self.device, dtype=torch.float32)
        c_weights = torch.zeros((n_chunks, 1), device=self.device, dtype=torch.float32)
        for ci, (s_i, e_i) in enumerate(chunk_bounds):
            c_len = float(e_i - s_i)
            c_mask[ci, s_i:e_i, 0] = 1.0 / c_len
            c_weights[ci, 0] = c_len / float(batch_size)
        p50_idx = int(0.50 * (batch_size - 1))
        p90_idx = int(0.90 * (batch_size - 1))
        one_s = torch.ones((), device=self.device, dtype=torch.float32)
        zero_s = torch.zeros((), device=self.device, dtype=torch.float32)

        def _extract_fn(theta_det, x, a_data, delta_prev, lw_v, log_step):
            def _actor_u_pre(th):
                gu1 = th[sl_gu1].view(2 * m_dim, s_dim)
                d1 = th[sl_d1].view(h_dim, m_dim)
                gu2 = th[sl_gu2].view(2 * m_dim, h_dim)
                d2 = th[sl_d2].view(h_dim, m_dim)
                w3 = th[sl_w3].view(a_dim, h_dim)
                b3 = th[sl_b3]
                gate1, up1 = F.linear(x, gu1).chunk(2, dim=-1)
                b1 = situ_glu(gate1, up1)
                h1 = F.linear(b1, d1)
                gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
                b2 = situ_glu(gate2, up2)
                h2 = F.linear(b2, d2)
                u_pre = F.linear(h2, w3, b3)
                a = u_pre.clamp(-1.0, 1.0)
                node_acts = torch.cat([x, b1, h1, b2, h2, a], dim=-1)
                return u_pre, (a, node_acts, gate1, up1, gate2, up2)

            u_pre, actor_vjp, (a_pi, node_acts, gate1, up1, gate2, up2) = vjp(_actor_u_pre, theta_det, has_aux=True)

            l_inv = k1.L_phi_inv
            r_t = k1.R_t
            scale_var = k1.scale_var

            def _critic_q_sig(a_in):
                q, phi = functional_clean_q_v2(c_params, x, a_in)
                phi_n, _ = rms_norm_inv(phi)
                sig = torch.sqrt((r_t * (phi_n @ l_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * scale_var))
                return (q.sum(), sig.sum()), (q, sig, phi_n)

            _, critic_vjp, (q_pi, sigma_pi, phi_pi) = vjp(_critic_q_sig, a_pi, has_aux=True)
            dq_da = critic_vjp((one_s, zero_s))[0]
            dsig_da = critic_vjp((zero_s, one_s))[0]

            safe_idx = torch.topk(sigma_pi, k=half_b, largest=False, sorted=False).indices
            safe_mask = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
            safe_mask.scatter_(0, safe_idx, 1.0)

            t_chunks = dq_da.unsqueeze(0) * c_mask
            t_u = (dsig_da / float(batch_size)).unsqueeze(0)
            t_safe = (safe_mask.unsqueeze(-1) * dq_da / float(half_b)).unsqueeze(0)
            t_all = torch.cat([t_chunks, t_u, t_safe], dim=0)
            blocked = ((u_pre.unsqueeze(0) >= 1.0) & (t_all > 0.0)) | ((u_pre.unsqueeze(0) <= -1.0) & (t_all < 0.0))
            t_proj = torch.where(blocked, torch.zeros_like(t_all), t_all)

            grads_all = vmap(lambda t_i: actor_vjp(t_i)[0])(t_proj)
            g_stack = grads_all[:n_chunks]
            g_u_raw = grads_all[n_chunks]
            g_safe_raw = grads_all[n_chunks + 1]

            g_q_raw = (g_stack * c_weights).sum(dim=0)
            g_mean_c = g_stack.mean(dim=0)
            g_rms_c = g_stack.square().mean(dim=0).sqrt()
            rel_floor = (1e-6 * g_rms_c.mean()).clamp_min(1e-12)
            g_snr_raw = torch.where(g_rms_c > 0.0, g_mean_c / (g_rms_c + rel_floor), torch.zeros_like(g_mean_c))
            g_snr_mean_abs = g_snr_raw.abs().mean()

            g_q, _ = unit_norm_flat_nosync(g_q_raw)
            g_u, _ = unit_norm_flat_nosync(g_u_raw)
            g_safe, _ = unit_norm_flat_nosync(g_safe_raw)
            g_snr, _ = unit_norm_flat_nosync(g_snr_raw)
            d_prev, d_prev_norm = unit_norm_flat_nosync(delta_prev)
            channels = torch.stack([g_q, g_u, g_safe, g_snr, d_prev], dim=0)

            theta_norm = theta_det.norm(p=2).clamp_min(1e-12)
            layer_rms = layout.layer_rms(theta_det)

            q_data, phi_data_raw = functional_clean_q_v2(c_params, x, a_data)
            phi_data, _ = rms_norm_inv(phi_data_raw)
            sigma_data = torch.sqrt((r_t * (phi_data @ l_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * scale_var))
            delta_phi_c = rms_norm_unit(phi_pi - phi_data)

            node_mean = node_acts.mean(dim=0)
            node_std = node_acts.std(dim=0, unbiased=False)
            node_rms = node_acts.square().mean(dim=0).sqrt()
            z_nodes = (node_acts - node_mean.unsqueeze(0)) / node_std.unsqueeze(0).clamp_min(1e-6)
            c_node_critic = (z_nodes.T @ delta_phi_c) / float(batch_size)

            gate_act_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            gate_cap_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            up_cap_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            act_sat_col = torch.zeros(n_nodes, device=x.device, dtype=x.dtype)
            act_sat = (u_pre.abs() >= 1.0).float()
            gate_act_col[g_sl_1] = torch.sigmoid(gate1).mean(dim=0)
            gate_act_col[g_sl_3] = torch.sigmoid(gate2).mean(dim=0)
            gate_cap_col[g_sl_1] = (gate1.abs() * 0.25).clamp_max(2.0).mean(dim=0)
            gate_cap_col[g_sl_3] = (gate2.abs() * 0.25).clamp_max(2.0).mean(dim=0)
            up_cap_col[g_sl_1] = (up1.abs() * 0.04).clamp_max(2.0).mean(dim=0)
            up_cap_col[g_sl_3] = (up2.abs() * 0.04).clamp_max(2.0).mean(dim=0)
            act_sat_col[g_sl_5] = act_sat.mean(dim=0)

            row_q, col_q, row_u, col_u, row_s, col_s, cos_qu_n, cos_qs_n, w_rms_n = _node_incident_stats(
                layout, theta_det, g_q, g_u, g_safe
            )
            node_stats = torch.stack(
                [
                    node_mean, node_std, node_rms, gate_act_col, gate_cap_col, up_cap_col, act_sat_col,
                    row_q, col_q, row_u, col_u, row_s, col_s, cos_qu_n, cos_qs_n, w_rms_n,
                ],
                dim=-1,
            )

            rms_dq_da = dq_da.square().mean().sqrt()
            rms_dsig_da = dsig_da.square().mean().sqrt()
            has_both = (rms_dq_da > 1e-12) & (rms_dsig_da > 1e-12)
            log_grad_ratio = torch.where(
                has_both,
                torch.log(rms_dsig_da.clamp_min(1e-12) / rms_dq_da.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            cos_gq_gu = (g_q * g_u).sum().clamp(-1.0, 1.0)
            cos_gq_gsafe = (g_q * g_safe).sum().clamp(-1.0, 1.0)
            cos_gq_gsnr = (g_q * g_snr).sum().clamp(-1.0, 1.0)
            cos_gq_dprev = (g_q * d_prev).sum().clamp(-1.0, 1.0)
            cos_gu_gsafe = (g_u * g_safe).sum().clamp(-1.0, 1.0)
            cos_gu_dprev = (g_u * d_prev).sum().clamp(-1.0, 1.0)

            rel_prev = (d_prev_norm / theta_norm).clamp_max(2.0)
            q_pi_std = q_pi.std(unbiased=False)
            sig_pi_mean = sigma_pi.mean()
            sig_data_mean = sigma_data.mean()
            has_q_std = q_pi_std > 1e-12
            log_sig_over_qstd = torch.where(
                has_q_std & (sig_pi_mean > 1e-12),
                torch.log(sig_pi_mean.clamp_min(1e-12) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            sig_sorted = torch.sort(sigma_pi).values
            sig_p50 = sig_sorted[p50_idx]
            sig_p90 = sig_sorted[p90_idx]
            log_sig_tail = torch.where(
                (sig_p50 > 1e-12) & (sig_p90 > 1e-12),
                torch.log(sig_p90.clamp_min(1e-12) / sig_p50.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            q_adv_over_std = torch.where(
                has_q_std,
                ((q_pi.mean() - q_data.mean()) / q_pi_std.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            log_sig_pi_over_data = torch.where(
                (sig_pi_mean > 1e-12) & (sig_data_mean > 1e-12),
                torch.log(sig_pi_mean.clamp_min(1e-12) / sig_data_mean.clamp_min(1e-12)).clamp(-10.0, 10.0),
                zero_s,
            )
            act_sat_frac = act_sat.mean()
            c_glob_base = torch.stack(
                [
                    lw_v[0], lw_v[1], lw_v[2], lw_v[3], lw_v[4],
                    log_grad_ratio, cos_gq_gu, cos_gq_gsafe, cos_gq_gsnr, cos_gq_dprev, cos_gu_gsafe, cos_gu_dprev,
                    log_step, rel_prev, log_sig_over_qstd, log_sig_tail, q_adv_over_std, log_sig_pi_over_data,
                    act_sat_frac, g_snr_mean_abs, lw_v[5], lw_v[6], lw_v[7], lw_v[8],
                ],
                dim=0,
            )
            return (
                channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms,
                log_grad_ratio, cos_gq_gu, cos_gq_gsafe, g_q_raw,
            )

        compiled = (
            torch.compile(_extract_fn, mode="default", fullgraph=True)
            if (self.args.compile_fast and self.device.type == "cuda")
            else _extract_fn
        )
        self._ctx_cache[batch_size] = compiled
        return compiled

    def _extract_context(self, x: torch.Tensor, a_data: torch.Tensor, global_step: int) -> tuple[OperatorContext, torch.Tensor]:
        bsz = int(x.shape[0])
        fn = self._get_ctx_graph(bsz)
        self._log_step_pin.fill_(math.log1p(float(global_step) / 1e4))
        self._log_step_gpu.copy_(self._log_step_pin, non_blocking=(self.device.type == "cuda"))
        with torch.no_grad():
            (
                channels, c_node_critic, node_stats, c_glob_base, theta_norm, layer_rms,
                log_grad_ratio, cos_gq_gu, cos_gq_gsafe, g_q_raw,
            ) = fn(self.theta.detach(), x, a_data, self.delta_prev.detach(), self._last_wave_vec, self._log_step_gpu)
        ctx = OperatorContext(
            channels=channels,
            c_node_critic=c_node_critic,
            node_stats=node_stats,
            c_glob_base=c_glob_base,
            theta_norm=theta_norm,
            layer_rms=layer_rms,
            theta_anchor=self.theta.detach(),
            log_grad_ratio=log_grad_ratio,
            cos_gq_gu=cos_gq_gu,
            cos_gq_gsafe=cos_gq_gsafe,
        )
        return ctx, g_q_raw

    def _run_interleaved_graphed_chunk(
        self,
        k_steps: int,
        batch_size: int,
        x_c: torch.Tensor,
        a_c: torch.Tensor,
        xn_c: torch.Tensor,
        r_c: torch.Tensor,
        gam_c: torch.Tensor,
    ) -> None:
        """Execute k_steps critic updates interleaved 2:1 with actor U_psi-Muon updates in ONE CUDA Graph!"""
        key = (k_steps, batch_size)
        entry = self._interleaved_cache.get(key)
        if entry is None:
            k1 = self.k1
            layout = self.layout
            c_params = k1._params
            targ_params = k1._targ_params
            grad_val_fn = k1._grad_val_fn
            cfg = k1.cfg
            beta_lcb = float(cfg.beta_lcb)
            beta_act = float(self.args.beta_act)
            noise_std = float(cfg.target_noise_std)
            noise_clip = float(cfg.target_noise_clip)
            use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
            policy_freq = max(1, int(self.args.policy_freq))
            actor_wd = float(self.args.actor_wd)
            s_dim, h_dim, m_dim, a_dim = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
            sl_gu1, sl_d1, sl_gu2, sl_d2, sl_w3, sl_b3 = (
                layout.sl_gu1, layout.sl_d1, layout.sl_gu2, layout.sl_d2, layout.sl_w3, layout.sl_b3
            )
            theta_ref = self.theta
            dprev_ref = self.delta_prev
            gain_q_ref = self._gain_q
            gain_prev_ref = self._gain_prev
            leap_ref = self._leap_flat
            gate_ref = self._gate_t
            alpha_ref = self._base_alpha_t
            one_s = torch.ones((), device=self.device, dtype=torch.float32)

            def _actor_obj_grad(x_in: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
                def _u_pre_fn(th_v: torch.Tensor) -> torch.Tensor:
                    gu1 = th_v[sl_gu1].view(2 * m_dim, s_dim)
                    d1 = th_v[sl_d1].view(h_dim, m_dim)
                    gu2 = th_v[sl_gu2].view(2 * m_dim, h_dim)
                    d2 = th_v[sl_d2].view(h_dim, m_dim)
                    w3 = th_v[sl_w3].view(a_dim, h_dim)
                    b3 = th_v[sl_b3]
                    gate1, up1 = F.linear(x_in, gu1).chunk(2, dim=-1)
                    h1 = F.linear(situ_glu(gate1, up1), d1)
                    gate2, up2 = F.linear(h1, gu2).chunk(2, dim=-1)
                    h2 = F.linear(situ_glu(gate2, up2), d2)
                    return F.linear(h2, w3, b3)

                u_pre, a_vjp = vjp(_u_pre_fn, th)
                a_pi = u_pre.clamp(-1.0, 1.0)

                def _q_obj(a_in: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        q, phi = functional_clean_q_v2(c_params, x_in, a_in)
                    q_f = q.float()
                    if beta_act != 0.0:
                        phi_n, _ = rms_norm_inv(phi.float())
                        sig = torch.sqrt(
                            (k1.R_t * (phi_n @ k1.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * k1.scale_var)
                        )
                        return (q_f - beta_act * sig).mean()
                    return q_f.mean()

                _, q_vjp = vjp(_q_obj, a_pi)
                dq_da = q_vjp(one_s)[0]
                blocked = ((u_pre >= 1.0) & (dq_da > 0.0)) | ((u_pre <= -1.0) & (dq_da < 0.0))
                t_eff = torch.where(blocked, torch.zeros_like(dq_da), dq_da)
                return a_vjp(t_eff)[0]

            def _chunk_fn(s_b, a_b, sn_b, r_b, gam_b):
                for k in range(k_steps):
                    x = s_b[k]
                    a = a_b[k]
                    xn = sn_b[k]
                    r = r_b[k]
                    gam_eff = gam_b[k]

                    # 1. K=1 Zero-EMA BF16 Muon Critic Update
                    an = layout.forward_single_fast(xn, theta_ref)
                    if noise_std > 0.0:
                        an = (an + (torch.randn_like(an) * noise_std).clamp(-noise_clip, noise_clip)).clamp(-1.0, 1.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        q_t, phi_t = functional_clean_q_v2(targ_params, xn, an)
                    phi_tn, _ = rms_norm_inv(phi_t.float())
                    sig_t = torch.sqrt(
                        (k1.R_t * (phi_tn @ k1.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * k1.scale_var)
                    )
                    y = r + gam_eff * (q_t.float() - beta_lcb * sig_t)
                    d_hub = (3.0 * k1.R_t.sqrt()).clamp_min(1e-4)

                    grads, (_, (phi_det, td_det)) = grad_val_fn(c_params, x, a, y, d_hub)
                    k1._apply_muon_and_bocpd_inplace(grads, phi_det, td_det, accumulate_gram=True)

                    # 2. Interleaved U_psi-Modulated Actor Muon Update (every policy_freq critic updates!)
                    if (k + 1) % policy_freq == 0:
                        g_act = _actor_obj_grad(x, theta_ref)
                        d_th = compute_actor_muon_update(
                            layout, g_act, dprev_ref, gain_q_ref, gain_prev_ref, leap_ref, gate_ref, alpha_ref, ns_steps=3
                        )
                        if actor_wd > 0.0:
                            theta_ref.mul_(1.0 - float(self.args.actor_muon_lr) * actor_wd)
                        theta_ref.add_(d_th)
                        dprev_ref.copy_(d_th)

            compiled = (
                torch.compile(_chunk_fn, mode="default", fullgraph=True)
                if (self.args.compile_fast and self.device.type == "cuda")
                else _chunk_fn
            )
            if not (self.args.compile_fast and self.device.type == "cuda"):
                self._interleaved_cache[key] = (None, compiled, None)
                compiled(x_c, a_c, xn_c, r_c, gam_c)
                return

            bufs = (x_c.detach().clone(), a_c.detach().clone(), xn_c.detach().clone(), r_c.detach().clone(), gam_c.detach().clone())
            saved_c = [p.detach().clone() for p in c_params]
            saved_th = theta_ref.detach().clone()
            saved_dp = dprev_ref.detach().clone()
            saved_sc = (
                k1._r_num_buf.detach().clone(),
                k1._r_den_buf.detach().clone(),
                k1.scale_var.detach().clone(),
                k1.R_t.detach().clone(),
                k1._F_gram_acc.detach().clone(),
                k1._last_p_reset.detach().clone(),
                k1._last_td_abs.detach().clone(),
                k1._last_lev_mean.detach().clone(),
                k1._last_sigma_ep.detach().clone(),
            )
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    compiled(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                compiled(*bufs)
            torch.cuda.synchronize(self.device)

            # Restore exact pre-capture state
            torch._foreach_copy_(list(c_params), saved_c)
            theta_ref.copy_(saved_th)
            dprev_ref.copy_(saved_dp)
            k1._r_num_buf.copy_(saved_sc[0])
            k1._r_den_buf.copy_(saved_sc[1])
            k1.scale_var.copy_(saved_sc[2])
            k1.R_t.copy_(saved_sc[3])
            k1._F_gram_acc.copy_(saved_sc[4])
            k1._last_p_reset.copy_(saved_sc[5])
            k1._last_td_abs.copy_(saved_sc[6])
            k1._last_lev_mean.copy_(saved_sc[7])
            k1._last_sigma_ep.copy_(saved_sc[8])

            entry = (g, compiled, bufs)
            self._interleaved_cache[key] = entry
        else:
            g, compiled, bufs = entry
            if g is None:
                compiled(x_c, a_c, xn_c, r_c, gam_c)
                return
            bufs[0].copy_(x_c)
            bufs[1].copy_(a_c)
            bufs[2].copy_(xn_c)
            bufs[3].copy_(r_c)
            bufs[4].copy_(gam_c)

        g.replay()

    @torch.no_grad()
    def wave_update(self, global_step: int, *, collect_metrics: bool = True) -> dict[str, float]:
        """Run 1 wave: synthesize U_psi fields -> 32 critic + 16 interleaved actor updates -> meta-update U_psi."""
        args = self.args
        n_upd = int(args.critic_updates_per_wave)
        bsz = int(args.critic_batch_size)
        if self.replay.size < bsz:
            return {}
        self.wave_count += 1

        # 1. Sample context batch & synthesize U_psi's per-neuron modulation fields for this wave
        b_ctx = min(args.context_batch_size, self.replay.size)
        b_ctx = max(4, (b_ctx // 4) * 4)
        s_ctx_raw, a_ctx, _, _, _ = self.replay.sample(b_ctx, fresh_frac=args.critic_fresh_frac)
        x_ctx = self._transform_obs(s_ctx_raw)
        ctx_k, g_raw_k = self._extract_context(x_ctx, a_ctx, global_step)
        self._run_synth_fields(ctx_k)

        theta_before = self.theta.detach().clone()
        dprev_before = self.delta_prev.detach().clone()

        # 2. Sample all n_upd * bsz transitions in ONE GPU gather & run interleaved CUDA-graphed chunks!
        total_b = n_upd * bsz
        s_raw, a_all, sn_raw, r_all, gam_all = self.replay.sample(total_b, fresh_frac=args.critic_fresh_frac)
        x_all = self._transform_obs(s_raw)
        xn_all = self._transform_obs(sn_raw)

        if self.k1.step_count == 0:
            self.k1._lazy_init_step0(r_all[:bsz], gam_all[:bsz])

        k_chunk = 8 if (n_upd % 8 == 0) else (4 if (n_upd % 4 == 0) else n_upd)
        n_chunks = n_upd // k_chunk
        x_v = x_all.view(n_chunks, k_chunk, bsz, -1)
        a_v = a_all.view(n_chunks, k_chunk, bsz, -1)
        xn_v = xn_all.view(n_chunks, k_chunk, bsz, -1)
        r_v = r_all.view(n_chunks, k_chunk, bsz)
        gam_v = gam_all.view(n_chunks, k_chunk, bsz)

        if self.k1._belief_acc_steps == 0:
            self.k1._F_gram_acc.zero_()
        hc = int(self.k1.cfg.hard_copy_every)
        for c_i in range(n_chunks):
            self._run_interleaved_graphed_chunk(k_chunk, bsz, x_v[c_i], a_v[c_i], xn_v[c_i], r_v[c_i], gam_v[c_i])
            prev_hc = self.k1.step_count // hc if hc > 0 else 0
            self.k1.step_count += k_chunk
            if hc > 0 and (self.k1.step_count // hc) > prev_hc:
                torch._foreach_copy_(list(self.k1._targ_params), list(self.k1._params))

        self.critic_steps += n_upd
        self.actor_steps += n_upd // max(1, int(args.policy_freq))

        # Conditional action-rank preservation once per wave (~0.18 ms CUDA-graphed)
        if float(self.k1.cfg.action_rank_weight) > 0.0:
            x_r, a_r = x_v[0, 0], a_v[0, 0]
            a_pi = self.layout.forward_single_fast(x_r, self.theta)
            a_alt = (a_pi + torch.randn(a_pi.shape, device=self.device, generator=self._torch_gen) * 0.1).clamp(-1.0, 1.0)
            self.k1._run_graphed_rank_step(x_r, a_r, a_alt)

        # Exact Predict-then-Update Riccati belief flush every belief_every updates
        replay_ratio = float(n_upd * bsz) / float(max(args.num_envs * args.wave_horizon, 1))
        self.k1._belief_acc_steps += n_upd
        if self.k1._belief_acc_steps >= max(n_upd, int(self.k1.cfg.belief_every)):
            self.k1._flush_wave_belief(self.k1._belief_acc_steps, replay_ratio)
            self.k1._F_gram_acc.zero_()
            self.k1._belief_acc_steps = 0

        # 3. Record wave & run out-of-time post-reality L_post_path meta-update on U_psi!
        b_eval = min(args.meta_eval_batch, s_ctx_raw.shape[0])
        self.meta_buffer.append(
            InterleavedMetaRecord(
                ctx=ctx_k,
                s_hist=self.s_hist.detach().clone(),
                theta_start=theta_before,
                g_raw_start=g_raw_k.detach().clone(),
                d_prev_start=dprev_before,
                s_eval_raw=s_ctx_raw[:b_eval].detach().clone(),
            )
        )

        psi_snr_t = torch.zeros((), device=self.device, dtype=torch.float32)
        meta_loss_t = torch.zeros((), device=self.device, dtype=torch.float32)
        if not args.freeze_psi and self._meta_fn is not None and len(self.meta_buffer) == args.meta_window:
            recs = list(self.meta_buffer)
            s_eval_b = torch.stack([r.s_eval_raw for r in recs], dim=0)
            x_eval_b = self._transform_obs(s_eval_b.reshape(-1, self.raw_obs_dim)).view(
                args.meta_window, -1, self.obs_dim
            )
            psi_snr_t, meta_loss_t = self._run_graphed_meta_step(
                torch.stack([r.ctx.channels for r in recs], dim=0),
                torch.stack([r.ctx.c_node_critic for r in recs], dim=0),
                torch.stack([r.ctx.node_stats for r in recs], dim=0),
                torch.stack([r.ctx.c_glob_base for r in recs], dim=0),
                torch.stack([r.s_hist for r in recs], dim=0),
                torch.stack([r.theta_start for r in recs], dim=0),
                torch.stack([r.g_raw_start for r in recs], dim=0),
                torch.stack([r.d_prev_start for r in recs], dim=0),
                x_eval_b,
            )
            self.meta_steps += 1

        # Update FIFO history token (pure GPU, ZERO syncs!)
        wave_delta_rel = (self.theta - theta_before).norm(p=2) / self.theta.norm(p=2).clamp_min(1e-12)
        k1_diag = self.k1.diagnostics()
        shock_t = k1_diag["k1/p_reset"].detach().clamp(-10.0, 10.0)
        leap_rms_t = self._leap_flat.square().mean().sqrt()
        mom_rms_t = self._gain_prev.square().mean().sqrt()
        token = torch.stack(
            [
                -meta_loss_t.clamp(-10.0, 10.0),
                wave_delta_rel.clamp_max(2.0),
                self._gate_t.detach(),
                mom_rms_t.clamp_max(5.0),
                leap_rms_t.clamp_max(5.0),
                psi_snr_t,
                ctx_k.cos_gq_gu.detach(),
                ctx_k.cos_gq_gsafe.detach(),
                ctx_k.log_grad_ratio.detach(),
                shock_t,
                ctx_k.c_glob_base[14].detach(),
                ctx_k.c_glob_base[15].detach(),
                ctx_k.c_glob_base[16].detach(),
                ctx_k.c_glob_base[17].detach(),
                ctx_k.c_glob_base[18].detach(),
                ctx_k.c_glob_base[19].detach(),
                self._gain_q.mean(),
                self._gain_q.std(unbiased=False),
                self._base_alpha_t.detach() * 100.0,
                k1_diag["k1/lev_mean"].detach(),
                torch.zeros((), device=self.device),
                torch.zeros((), device=self.device),
                torch.zeros((), device=self.device),
                torch.zeros((), device=self.device),
            ],
            dim=0,
        )
        self.s_hist = torch.cat([self.s_hist[1:], token.unsqueeze(0)], dim=0)
        self._last_wave_vec = torch.stack(
            [
                -meta_loss_t.clamp(-10.0, 10.0),
                wave_delta_rel.clamp_max(2.0),
                mom_rms_t.clamp_max(5.0),
                leap_rms_t.clamp_max(5.0),
                shock_t,
                psi_snr_t,
                self._gate_t.detach(),
                wave_delta_rel.clamp_max(2.0),
                torch.ones((), device=self.device),
            ],
            dim=0,
        )

        if not collect_metrics:
            return {}

        m_tensors: dict[str, torch.Tensor] = {
            "ngo/anchor_gate": self._gate_t.detach(),
            "ngo/base_alpha": self._base_alpha_t.detach(),
            "ngo/gain_q_mean": self._gain_q.mean(),
            "ngo/gain_q_std": self._gain_q.std(unbiased=False),
            "ngo/mom_rms": mom_rms_t,
            "ngo/leap_rms": leap_rms_t,
            "ngo/psi_snr_gate": psi_snr_t,
            "ngo/meta_loss": meta_loss_t,
            "ngo/wave_delta_rel": wave_delta_rel,
            "ngo/log_grad_ratio": ctx_k.log_grad_ratio.detach(),
            "ngo/log_sig_tail": ctx_k.c_glob_base[15].detach(),
        }
        m_tensors.update(k1_diag)
        return gather_metrics(m_tensors)

    @torch.no_grad()
    def make_rollout_candidates(self) -> torch.Tensor:
        """Build E=32 rollout policies: env 0..15 = clean theta_k (action-noise explored), 16..31 = mild antithetic param perturbations."""
        e = self.args.num_envs
        w = self.theta.unsqueeze(0).expand(e, -1).clone()
        sc = float(self.args.param_explore_scale)
        n_param = e // 2
        if sc > 0.0 and n_param >= 2:
            n_pairs = n_param // 2
            noise = torch.randn((n_pairs, self.layout.total_params), device=self.device, generator=self._torch_gen)
            # Layer-RMS matched mild coherent parameter perturbations
            l_rms = self.layout.layer_rms(self.theta)
            for idx, name in enumerate(self.layout.names):
                noise[:, self.layout.slices[name]].mul_(sc * l_rms[idx])
            anti = torch.stack([noise, -noise], dim=1).reshape(2 * n_pairs, -1)
            w[e - 2 * n_pairs :].add_(anti)
        return w

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int) -> dict[str, Any]:
        return {
            "version": 3,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(self.args),
            "global_step": int(global_step),
            "wave_count": int(self.wave_count),
            "critic_steps": int(self.critic_steps),
            "actor_steps": int(self.actor_steps),
            "meta_steps": int(self.meta_steps),
            "theta": self.theta.detach().cpu(),
            "delta_prev": self.delta_prev.detach().cpu(),
            "u_psi": {k: v.detach().float().cpu() for k, v in self.u_psi.state_dict().items()},
            "critic": {k: v.detach().float().cpu() for k, v in self.k1.critic.state_dict().items()},
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
        }


# ---------------------------------------------------------------------------
# Main High-SPS Interleaved Training Loop (v3)
# ---------------------------------------------------------------------------


def train(args: Args) -> dict[str, Any]:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ngo_interleaved_v3")
    device = torch.device("cuda")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())),
    )

    stopping = {"signal": None}
    old_handlers = {}

    def _handle_stop(signum, _frame):
        stopping["signal"] = signum

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop)
        except ValueError:
            pass

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "eval_returns": [],
        "checkpoints": [],
        "episode_returns": [],
    }

    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        resources.callback(envs.close)
        rollout_step = make_rollout_step(envs)

        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(eval_envs.close)

        assert isinstance(envs.single_action_space, gym.spaces.Box), "continuous Box action space required"
        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid = 0.5 * (act_low + act_high)
        act_half = 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = NGOInterleavedAgentV3(raw_obs_dim, act_dim, args, device)
        host_policy = NGOMultiEnvHostPolicy(agent.layout, args.num_envs, device)
        host_policy.set_anchor(agent.theta)
        host_policy.set_candidates(agent.make_rollout_candidates())

        # Log-spaced multi-scale action exploration stds across envs 1..E-1 (env 0 = pure deterministic 0.0!)
        env_noise_stds = np.zeros((args.num_envs, 1), dtype=np.float32)
        if args.num_envs > 1 and args.explore_noise_max > 0.0:
            env_noise_stds[1:, 0] = np.geomspace(
                max(args.explore_noise_min, 1e-4), args.explore_noise_max, args.num_envs - 1
            ).astype(np.float32)

        transfer = RolloutTransfer(
            args.wave_horizon, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(_obs_batch: np.ndarray) -> np.ndarray:
            raw_u = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
            return np.ascontiguousarray(act_mid + act_half * raw_u, dtype=np.float32)

        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, act_fn=warmup_action,
                horizon=horizon, phase_offsets=phases, seed=args.seed, rew_norm=None,
            )
            next_obs_norm = warm.next_obs
            global_step = warm.transitions
            suppress = warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm = obs_norm.normalize(raw_obs)
            global_step = 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        wave_transitions = args.num_envs * args.wave_horizon
        num_waves = max(0, (args.total_timesteps - global_step) // wave_transitions)
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step = -1
        train_start_time = time.perf_counter()
        train_start_step = global_step
        last_log_time = train_start_time
        last_log_step = global_step

        last_metrics: dict[str, float] = {}
        mode_tag = "v3_ctrl" if args.freeze_psi else "v3_ngo"

        for wave in range(1, num_waves + 1):
            if stopping["signal"] is not None:
                break

            ready = agent.replay.size >= args.learning_starts
            if ready:
                host_policy.set_candidates(agent.make_rollout_candidates())

            for step in range(args.wave_horizon):
                with timer.span("rollout", use_cuda=False):
                    if ready:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.forward_per_env(obs_in)
                        if args.explore_noise_max > 0.0:
                            eps_a = rng.standard_normal(policy_action.shape, dtype=np.float32) * env_noise_stds
                            policy_action = np.clip(policy_action + eps_a, -1.0, 1.0)
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)

                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)

                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    raw_trans = obs_norm.raw_transition
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=raw_trans, observations=raw_obs_curr, actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs

                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        boundaries = np.flatnonzero(np.logical_or(terms, truncs))
                        final_infos = infos.get("final_info", ())
                        for idx in boundaries:
                            idx_i = int(idx)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    ep_l = int(final_infos[idx_i]["episode"]["l"][0])
                                    summary["episode_returns"].append((global_step, ep_r))
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", ep_l, global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)

            with timer.span("update", use_cuda=False):
                batch = transfer.upload()
                s_flat, a_flat, s_next_flat, r_flat, gam_flat = compute_n_step_wave_batch(
                    batch.fields["observations"], batch.fields["actions"], batch.transition_observations,
                    batch.rewards, batch.terminations, batch.truncations,
                    gamma=args.gamma, n_step=args.n_step,
                )
                agent.replay.add_batch(s_flat, a_flat, s_next_flat, r_flat, batch.terminations.reshape(-1), gamma_eff=gam_flat)
                agent.sync_obs_stats(obs_norm)

                did_update = agent.replay.size >= args.learning_starts
                should_log_wave = did_update and (wave % args.log_interval_waves == 0 or wave == num_waves)
                if did_update:
                    m_wave = agent.wave_update(global_step, collect_metrics=should_log_wave)
                    if m_wave:
                        last_metrics = m_wave

            if should_log_wave and bool(last_metrics):
                for k, v in last_metrics.items():
                    if not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)

                now_t = time.perf_counter()
                elapsed = max(now_t - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                inst_sps = (global_step - last_log_step) / max(now_t - last_log_time, 1e-6)
                last_log_time = now_t
                last_log_step = global_step
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("charts/inst_SPS", inst_sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/critic_steps", agent.critic_steps, global_step)
                writer.add_scalar("training/actor_steps", agent.actor_steps, global_step)
                writer.add_scalar("training/meta_steps", agent.meta_steps, global_step)
                stats = timer.summary()
                for phase_name in ("env", "rollout", "update", "eval"):
                    if phase_name in stats:
                        writer.add_scalar(f"timing/{phase_name}_s", stats[phase_name]["total_s"], global_step)
                timer.reset()

                print(
                    f"[{mode_tag}] step={global_step} wave={agent.wave_count} SPS={int(sps)} ({int(inst_sps)} inst) "
                    f"gate={last_metrics.get('ngo/anchor_gate', 0.0):.3f} "
                    f"gq={last_metrics.get('ngo/gain_q_mean', 0.0):.2f}±{last_metrics.get('ngo/gain_q_std', 0.0):.2f} "
                    f"mom={last_metrics.get('ngo/mom_rms', 0.0):.3f} "
                    f"leap={last_metrics.get('ngo/leap_rms', 0.0):.3f} "
                    f"snr={last_metrics.get('ngo/psi_snr_gate', 0.0):.3f} "
                    f"lev={last_metrics.get('k1/lev_mean', 0.0):.3f} "
                    f"td={last_metrics.get('k1/td_abs_mean', 0.0):.2f}",
                    flush=True,
                )

            if args.eval_freq > 0 and global_step >= next_eval_step:
                host_policy.set_anchor(agent.theta)
                with timer.span("eval", use_cuda=False):
                    eval_ret, eval_len = evaluate(
                        host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000,
                    )
                writer.add_scalar("eval/episodic_return", eval_ret, global_step)
                writer.add_scalar("eval/episodic_length", eval_len, global_step)
                summary["eval_returns"].append((global_step, eval_ret, eval_len))
                elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                sps = (global_step - train_start_step) / elapsed
                print(
                    f"[{mode_tag} EVAL] step={global_step} eval_ret={eval_ret:.1f} "
                    f"eval_len={eval_len:.0f} SPS={int(sps)}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            ckpt_due = args.checkpoint_interval > 0 and global_step >= next_ckpt_step
            if args.save_model and (ckpt_due or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step), tag)
                summary["checkpoints"].append(str(path))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            path = save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step), tag)
            summary["checkpoints"].append(str(path))

        elapsed_total = max(time.perf_counter() - train_start_time, 1e-6)
        summary["global_step"] = global_step
        summary["sps"] = (global_step - train_start_step) / elapsed_total
        summary["wave_count"] = agent.wave_count
        summary["critic_steps"] = agent.critic_steps
        summary["actor_steps"] = agent.actor_steps
        summary["meta_steps"] = agent.meta_steps
        summary["last_metrics"] = last_metrics
        summary["agent"] = agent

    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
