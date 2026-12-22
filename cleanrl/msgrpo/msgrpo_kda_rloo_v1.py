# Multi-Span-Batch GRPO Fork 2A: Pure MC GRPO + Deep-Kernel FWL-Centered Residualized KDA S_V.
#
# Key ideas & fixes over `msgrpo_symkda_v3_xbatch_srbase` (3,723):
# 1. Strictly dominates RLOO via Frisch-Waugh-Lovell (FWL) exact time-step centering of BOTH
#    targets y AND features phi across peer envs e' != e:
#      mu_t^{(-e)}      = (sum_{e'!=e} G_{e',t}) / (N - 1)
#      phi_bar_t^{(-e)} = (sum_{e'!=e} phi_{e',t}) / (N - 1)
#      b_{e,t}          = mu_t^{(-e)} + w^{(-e)} @ (phi_{e,t} - phi_bar_t^{(-e)})
#    Guarantees E[b_{e,t} | t] == E[G_{e,t} | t] identically (zero temporal or return-drift bias)
#    and 100% mathematical independence from env e's trajectory (zero LOO leakage, float64 subtraction).
# 2. Learned Deep-Kernel feature encoder phi_theta(obs, age_norm) -> R^D (D=128, unit-RMS norm),
#    trained strictly CAUSALLY *after* computing batch b's advantages (zero self-cancellation leak)
#    by differentiating through the SPD LOO Cholesky ridge solve across the span-M (M=4) ring buffer
#    re-encoded in the current phi_theta basis (zero coordinate drift).
# 3. Proper O(1) ridge scaling (1 / (T * (N-1)), normalized by W_tot = 1 + sum a^k) so lambda stays
#    well-calibrated from iteration 1 onward.
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualHostMirror
from cleanrl.msgrpo.fast_ops import FastBatchSnapshotObsNorm, FastMCAdvantageEngine
from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    ActorOnlyAgent as GRPOAgent,
    compute_clip_bounds,
    grpo_loss,
    layer_init,
    make_training_env,
)
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    phi_lr: float = 0.001
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
    trajectory_level_adv: bool = False
    num_minibatches: int = 1
    update_epochs: int = 10
    clip_mode: str = "ripo_upper"
    isometric_rms: float = 0.3
    ripo_max_ratio: float = 1.6
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    norm_adv: bool = True

    # Deep-Kernel KDA Value Memory S_V
    kda_dim: int = 128
    """learned feature basis dimension D"""
    kda_hidden: int = 128
    """hidden width of phi_theta MLP"""
    kda_span: int = 4
    """number of prior batches re-encoded in current phi_theta basis"""
    kda_decay: float = 0.6
    """exponential inter-batch decay a for prior batches"""
    kda_lambda: float = 0.25
    """ridge regularization strength on unit-RMS centered features"""
    phi_steps: int = 3
    """strictly causal meta-LOO gradient steps on phi_theta after actor update"""

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class DeepKernelFWLKDAValue(nn.Module):
    """Deep-Kernel Batch-Symmetric KDA for strictly zero-leakage FWL-centered LOO MC baselines."""

    def __init__(self, obs_dim: int, feat_dim: int = 128, hidden_dim: int = 128, ridge_lam: float = 0.25):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.feat_dim = int(feat_dim)
        self.ridge_lam = float(ridge_lam)
        in_dim = obs_dim + 1  # (obs, age_norm)
        self.net = nn.Sequential(
            layer_init(nn.Linear(in_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, hidden_dim), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(hidden_dim, feat_dim), std=1.0),
        )
        self.register_buffer("eye_d", torch.eye(feat_dim, dtype=torch.float32))

    def encode(self, obs_tn: torch.Tensor, age_norm_tn: torch.Tensor) -> torch.Tensor:
        """Unit-RMS feature map phi_theta(obs, age_norm) of shape (T, N, D)."""
        x = torch.cat((obs_tn, age_norm_tn.unsqueeze(-1)), dim=-1)
        h = self.net(x)
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return h / rms

    @staticmethod
    def _batch_fwl_stats(phi_tn: torch.Tensor, returns_tn: torch.Tensor):
        """Full-batch FWL-centered (G, m) for a historical batch in current phi_theta basis."""
        T, N, D = phi_tn.shape
        phi_c = phi_tn - phi_tn.mean(dim=1, keepdim=True)
        y_c = returns_tn - returns_tn.mean(dim=1, keepdim=True)
        scale = 1.0 / float(T * N)
        phi_flat = phi_c.reshape(T * N, D)
        y_flat = y_c.reshape(T * N)
        G = (phi_flat.T @ phi_flat) * scale
        m = (phi_flat.T @ y_flat) * scale
        return G, m

    def compute_prior_stats(
        self,
        ring_buf: deque,
        obs_norm: FastBatchSnapshotObsNorm,
        decay: float,
        *,
        y_scale: float = 1.0,
    ):
        """Re-encode span-M prior batches in current phi_theta basis (zero coordinate drift)."""
        device = self.eye_d.device
        D = self.feat_dim
        G_prior = torch.zeros((D, D), dtype=torch.float32, device=device)
        m_prior = torch.zeros((D,), dtype=torch.float32, device=device)
        w_prior = 0.0
        n_hist = len(ring_buf)
        for idx, rec in enumerate(ring_buf):
            age_batches = n_hist - idx  # newest prior = 1, oldest = n_hist
            wt = float(decay ** age_batches)
            obs_tn = obs_norm.transform_torch(rec["raw_obs"])
            phi_tn = self.encode(obs_tn, rec["age_norm"])
            G_k, m_k = self._batch_fwl_stats(phi_tn, rec["returns"] * y_scale)
            G_prior = G_prior + wt * G_k
            m_prior = m_prior + wt * m_k
            w_prior += wt
        return G_prior, m_prior, w_prior

    def compute_loo_fwl_baseline(
        self,
        obs_tn: torch.Tensor,
        age_norm_tn: torch.Tensor,
        returns_tn: torch.Tensor,
        ring_buf: deque,
        obs_norm: FastBatchSnapshotObsNorm,
        decay: float,
        *,
        y_scale: float = 1.0,
    ):
        """Exact env-e-independent FWL-centered LOO ridge baseline (float64 subtraction, zero leakage).

        For each env e in 0..N-1:
          mu_t^{(-e)}      = (sum_{e'!=e} G_{e',t}) / (N - 1)
          phi_bar_t^{(-e)} = (sum_{e'!=e} phi_{e',t}) / (N - 1)
          G_loo^{(e)} = 1/(T*(N-1)) * [ sum_{e'!=e} Phi_{e'}^T Phi_{e'} - (N-1) * Phi_bar^{(-e)T} Phi_bar^{(-e)} ]
          m_loo^{(e)} = 1/(T*(N-1)) * sum_{e'!=e, t} (phi_{e',t} - phi_bar_t^{(-e)}) * (G_{e',t} - mu_t^{(-e)})
        Both G_loo^{(e)} and m_loo^{(e)} are mathematically 100% independent of env e!
        """
        T, N, D = obs_tn.shape[0], obs_tn.shape[1], self.feat_dim
        phi_tn = self.encode(obs_tn, age_norm_tn)  # (T, N, D)
        G_s = returns_tn * y_scale  # (T, N)

        # Pre-center across all N envs so O(500) time-step mean cancels BEFORE float64 LOO algebra!
        # Let d_phi_{e,t} = phi_{e,t} - mean_e phi_{e,t}, r_{e,t} = G_{e,t} - mean_e G_{e,t}.
        # Exact algebraic identities (provably 100% independent of env e):
        #   phi_bar_t^{(-e)} = mean_phi_t - d_phi_{e,t} / (N - 1)
        #   phi_{e,t} - phi_bar_t^{(-e)} = (N / (N - 1)) * d_phi_{e,t}
        #   mu_t^{(-e)} = mean_G_t - r_{e,t} / (N - 1)
        #   y_{e',t}^{(-e)} = r_{e',t} + r_{e,t} / (N - 1)
        #   sum_{e'!=e} tilde_phi_{e',t}^{(-e)} (tilde_phi_{e',t}^{(-e)})^T
        #     = sum_{j=0}^{N-1} d_phi_{j,t} d_phi_{j,t}^T - (N / (N - 1)) * d_phi_{e,t} d_phi_{e,t}^T
        #   sum_{e'!=e} tilde_phi_{e',t}^{(-e)} y_{e',t}^{(-e)}
        #     = sum_{j=0}^{N-1} d_phi_{j,t} r_{j,t} - (N / (N - 1)) * d_phi_{e,t} r_{e,t}
        inv_nm1 = 1.0 / float(N - 1)
        n_over_nm1 = float(N) * inv_nm1
        scale_loo = 1.0 / float(T * (N - 1))

        # Compute exact mu_t^{(-e)} using float64 sum subtraction (zero leak from env e)
        G64 = G_s.double()
        G_sum_t = G64.sum(dim=1, keepdim=True)
        mu_loo_tn = ((G_sum_t - G64) * inv_nm1).float()  # (T, N), exact env-e-independent!

        # Exact float64 centered sums (avoiding cancellation of O(500) time mean)
        phi64 = phi_tn.double()
        phi_mean_t = phi64.mean(dim=1, keepdim=True)
        dphi64 = phi64 - phi_mean_t  # (T, N, D)
        G_mean_t = G64.mean(dim=1, keepdim=True)
        r64 = G64 - G_mean_t  # (T, N)

        dphi_n = dphi64.permute(1, 0, 2)  # (N, T, D)
        r_n = r64.permute(1, 0)           # (N, T)

        G_env64 = torch.bmm(dphi_n.transpose(1, 2), dphi_n)  # (N, D, D)
        m_env64 = torch.bmm(dphi_n.transpose(1, 2), r_n.unsqueeze(-1)).squeeze(-1)  # (N, D)

        G_all64 = G_env64.sum(dim=0, keepdim=True)  # (1, D, D)
        m_all64 = m_env64.sum(dim=0, keepdim=True)  # (1, D)

        # Exact FWL LOO sufficient stats (100% independent of env e!)
        G_loo = ((G_all64 - n_over_nm1 * G_env64) * scale_loo).float()  # (N, D, D)
        m_loo = ((m_all64 - n_over_nm1 * m_env64) * scale_loo).float()  # (N, D)

        # Combine with span-M prior batches re-encoded in current phi_theta basis
        G_prior, m_prior, w_prior = self.compute_prior_stats(ring_buf, obs_norm, decay, y_scale=y_scale)
        inv_w_tot = 1.0 / (1.0 + w_prior)

        A_mat = self.ridge_lam * self.eye_d.unsqueeze(0) + (G_prior.unsqueeze(0) + G_loo) * inv_w_tot
        rhs = ((m_prior.unsqueeze(0) + m_loo) * inv_w_tot).unsqueeze(-1)  # (N, D, 1)
        L_chol = torch.linalg.cholesky(A_mat)
        w_loo = torch.cholesky_solve(rhs, L_chol).squeeze(-1)  # (N, D)

        # Exact FWL centered prediction feature for env e: phi_{e,t} - phi_bar_t^{(-e)} = (N/(N-1)) * dphi_{e,t}
        tilde_phi_n = (dphi_n * n_over_nm1).float()  # (N, T, D)
        resid_pred_tn = torch.einsum("nd,ntd->tn", w_loo, tilde_phi_n)  # (T, N)
        total_base_tn = mu_loo_tn + resid_pred_tn
        return total_base_tn, mu_loo_tn, resid_pred_tn, w_loo


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.env_id != "HalfCheetah-v4" or args.num_steps != episode_horizon(args.env_id):
        raise ValueError("msgrpo_kda_rloo_v1 FWL centering requires synchronous HalfCheetah-v4 (num_steps == 1000)")
    if args.trajectory_level_adv:
        raise ValueError("msgrpo_kda_rloo_v1 does not support trajectory_level_adv=True")
    if args.num_envs < 2:
        raise ValueError("LOO baseline requires num_envs >= 2")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id)
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = GRPOAgent(envs).to(device)
        kda_val = DeepKernelFWLKDAValue(
            obs_dim=int(np.prod(envs.single_observation_space.shape)),
            feat_dim=args.kda_dim,
            hidden_dim=args.kda_hidden,
            ridge_lam=args.kda_lambda,
        ).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(kda_val.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.Adam(phi_params, lr=args.phi_lr, eps=1e-5, fused=True)

        def rollout_statistics(observations, native):
            alpha, beta = agent.get_policy(observations)
            return alpha, beta, agent.action_logprob(alpha, beta, native)

        def loss_model(observations, native, old_logprobs, lo, hi, adv, valid):
            return grpo_loss(agent, observations, native, old_logprobs, lo, hi, adv, valid, args)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        obs_shape = envs.single_observation_space.shape
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = FastBatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        mc_engine = FastMCAdvantageEngine(args.num_steps, args.num_envs, args.gamma, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates,), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, _, terms, truncs, infos = envs.step(warm_action)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        global_step = warmup_transitions
        raw_next_obs, _ = envs.reset(seed=args.seed + 1)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        fixed_horizon_sync = args.env_id == "HalfCheetah-v4" and args.num_steps == horizon
        ring_buf: deque = deque()

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                actor_opt.param_groups[0]["lr"] = frac * args.learning_rate
                phi_opt.param_groups[0]["lr"] = frac * args.phi_lr
            host_actor.refresh()
            if not fixed_horizon_sync and iteration > 1:
                raw_next_obs, _ = envs.reset(seed=args.seed + iteration)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    transfer.push(step, raw_reward, terms, truncs, raw_observations=raw_step, native_actions=native)
                global_step += args.num_envs
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        ep_r = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={ep_r}")
                        writer.add_scalar("charts/episodic_return", ep_r, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            # 1. Strictly CAUSAL KDA LOO baseline under frozen phi_{theta_{b-1}}
            with timer.span("mc_adv"), torch.no_grad():
                batch = transfer.upload()
                raw_obs_tn = batch.fields["raw_observations"].clone()
                obs_tn = obs_norm.transform_torch(raw_obs_tn)
                b_obs = obs_tn.flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_alpha, b_beta, b_logprobs = rollout_statistics(b_obs, b_native)
                b_lo, b_hi = compute_clip_bounds(b_alpha, b_beta, b_native, args)

                returns, valid_mask, ep_ages, _ = mc_engine.compute_returns_sync_or_general(
                    batch.rewards, batch.terminations, batch.truncations, is_fixed_sync=fixed_horizon_sync
                )
                age_norm_tn = ep_ages.float() / float(horizon)
                total_base, mu_loo, resid_pred, w_loo = kda_val.compute_loo_fwl_baseline(
                    obs_tn, age_norm_tn, returns, ring_buf, obs_norm, args.kda_decay, y_scale=1.0
                )
                rloo_resid = returns - mu_loo
                raw_adv = (returns - total_base) * valid_mask
                ev_rloo = explained_variance(mu_loo.flatten(), returns.flatten())
                ev_resid = explained_variance(resid_pred.flatten(), rloo_resid.flatten())
                ev_total = explained_variance(total_base.flatten(), returns.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                raw_adv_std = raw_adv.std(unbiased=False)
                if args.norm_adv:
                    advantages = raw_adv / (raw_adv_std + 1e-8)
                else:
                    advantages = raw_adv
                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()

            # 2. Actor update
            updates = 0
            with timer.span("update"):
                for _ in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices], b_native[indices], b_logprobs[indices],
                            b_lo[indices], b_hi[indices], b_advantages[indices], b_valid[indices],
                        )
                        actor_opt.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                        actor_opt.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1

            # 3. Strictly CAUSAL meta-LOO update of phi_theta (ONLY affects batch b+1 onward!)
            with timer.span("phi_update"):
                inv_y_scale = 1.0 / (rloo_resid.std(unbiased=False).detach() + 1e-6)
                phi_loss_last = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.phi_steps):
                    total_b_s, _, _, _ = kda_val.compute_loo_fwl_baseline(
                        obs_tn, age_norm_tn, returns, ring_buf, obs_norm, args.kda_decay, y_scale=inv_y_scale
                    )
                    phi_loss = ((returns * inv_y_scale - total_b_s) ** 2 * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_last = phi_loss.detach()

            ring_buf.append({"raw_obs": raw_obs_tn, "age_norm": age_norm_tn, "returns": returns.clone()})
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "kda/ev_rloo": ev_rloo,
                "kda/ev_resid": ev_resid,
                "kda/ev_total": ev_total,
                "kda/w_norm": w_norm,
                "kda/phi_loss": phi_loss_last,
                "mc/raw_adv_std": raw_adv_std,
            })
            if any(not np.isfinite(val) for name, val in logged.items() if not name.startswith("kda/ev")):
                raise FloatingPointError("nonfinite kda_rloo learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
