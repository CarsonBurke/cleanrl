# qsd_belief_eigen_v6: v5 plus separately switchable behavior noise, for one-change-at-a-time ablations. Defaults = v5.
# - --act-noise mean: the rollout acts at each Beta law's mean. The actor's updates still integrate over the Beta law, so
#   this removes only the per-step noise; the per-episode index z is then the sole behavior noise.
# - --no-indexed: the same rollout engine with the index head frozen at its zero init. (v5 used the plain engine here,
#   whose C scratch overflows at actor width 256.)
# Base, qsd_belief_eigen_v5: v4 with Adam's second moment rotated into each new eigenbasis along with the first.
# - Why: v4 rotated m but re-measured v from fresh rows. The two then disagree: a direction with leftover momentum
#   and little fresh variance gets |m| / sqrt(v) far beyond Adam's bound. v4 led the base to 1.3M steps, then had a
#   TD spike and went nonfinite at 1.77M.
# - Fix: split v = m^2 + variance (bias-corrected). Under R = U_new' U_old the mean rotates exactly and the variance,
#   diagonal in the old basis, becomes (R_A^2) var (R_G^2)'. v = m^2 + var again, so |m| / sqrt(v) <= 1 after a refresh.
# Base, qsd_belief_eigen_v4: qsd_fast_ens_speed_v1 with the critic's Adam moments in each layer's Kronecker eigenbasis.
# - Step: m, v are Adam's moments of the gradient U_A' G U_G, U the eigenvectors of the layer's input and output-gradient
#   second moments over the replay buffer, re-solved once per rollout. In these coordinates the weights' uncertainty is
#   close to diagonal, so 1 / sqrt(v) acts as a per-direction scale instead of a per-entry one.
# - Unchanged: lr, betas, targets, LAP, encoder, actor. With U = I this is speed_v1's Adam.
# Hypothesis: the critic reaches lower TD within each target period at the same update count and learning rate.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import triton
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import _base_validate_args, _sample_block_tree_kernel
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    CRITIC_KERNEL_LAUNCH,
    PRIORITY_ROWS,
    PRIORITY_WARPS,
    Args as SpeedArgs,
    FastEnsActorV1,
    FastEnsAgent,
    FastEnsCriticV1,
    HindsightTrust,
    _critic_bwd_dx_fused_kernel,
    _ens_critic_fwd_fused_kernel,
    _ens_update_priorities_kernel,
    fast_diagnostic_values_ens,
    physical_mean_action,
    resolve_rollout_threads,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout_indexed_v5 import FusedCheetahRolloutIndexed
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(SpeedArgs):
    exp_name: str = Path(__file__).stem
    act_noise: Literal["beta", "mean"] = "beta"
    """rollout actions: Beta draws, or the Beta mean"""
    basis_rows: int = 4096
    """LAP-sampled rows per eigenbasis estimate"""


class EigenLayer:
    """One packed layer [K, n_in + 1, n_out] (bias = last input row) with its eigenbasis and Adam moments."""

    def __init__(self, name, critic_opt, heads, n_in, n_out, device):
        self.n_out = n_out
        w, b = critic_opt.offsets[f"{name}_w"], critic_opt.offsets[f"{name}_b"]
        nw, nb = heads * n_in * n_out, heads * n_out
        self.master, self.shadow = (
            (flat[w : w + nw].view(heads, n_in, n_out), flat[b : b + nb].view(heads, 1, n_out))
            for flat in (critic_opt.master, critic_opt.shadow)
        )
        self.u_in = torch.eye(n_in + 1, device=device).repeat(heads, 1, 1)
        self.u_out = torch.eye(n_out, device=device).repeat(heads, 1, 1)
        self.m, self.v = (torch.zeros(heads, n_in + 1, n_out, device=device) for _ in range(2))

    def project(self, inputs, grads):
        """Rows [K, n, n_in] and [K, n, n_out] in the eigenbasis; the bias input is 1."""
        x = torch.baddbmm(self.u_in[:, -1:, :], inputs, self.u_in[:, :-1, :])
        return x, (torch.bmm(grads, self.u_out) if self.n_out > 1 else grads)

    def rotate(self, coefficients):
        out = torch.bmm(self.u_in, coefficients)
        return torch.bmm(out, self.u_out.mT) if self.n_out > 1 else out

    def step(self, inputs, grads, lr, beta1, beta2, eps, count):
        """Adam on the batch gradient's eigenbasis coefficients; `count` is the 1-based step for bias correction."""
        x, d = self.project(inputs, grads)
        g = torch.bmm(x.mT, d)
        self.m.lerp_(g, 1.0 - beta1)
        self.v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        scale = lr / (1.0 - beta1**count)
        delta = self.rotate(scale * self.m / ((self.v / (1.0 - beta2**count)).sqrt_() + eps))
        for master, shadow, part in zip(self.master, self.shadow, (delta[:, :-1], delta[:, -1:])):
            master.sub_(part)
            shadow.copy_(master)

    def set_basis(self, inputs, grads, correction1, correction2):
        """Adopt the rows' eigenbasis; carry the gradient's mean and variance into it. Corrections: 1 - beta^count."""
        rows = inputs.shape[1]
        x = F.pad(inputs, (0, 1), value=1.0)
        u_in = torch.linalg.eigh(x.mT @ x / rows).eigenvectors
        turn_in = u_in.mT @ self.u_in
        self.u_in.copy_(u_in)
        variance = (self.v / correction2 - (self.m / correction1).square()).clamp_min(0.0)
        m, variance = turn_in @ self.m, turn_in.square() @ variance
        if self.n_out > 1:
            u_out = torch.linalg.eigh(grads.mT @ grads / rows).eigenvectors
            turn_out = self.u_out.mT @ u_out
            self.u_out.copy_(u_out)
            m, variance = m @ turn_out, variance @ turn_out.square()
        self.m.copy_(m)
        self.v.copy_(correction2 * (variance + (m / correction1).square()))


class EigenAdamCritic(FastEnsCriticV1):
    """speed_v1's critic engine with the fused dW + Adam kernel replaced by Adam in the eigenbasis."""

    def __init__(self, agent, buffer, args, device):
        super().__init__(agent, buffer, args, device)
        self.layers = [
            EigenLayer(name, self.critic_opt, self.heads, n_in, n_out, device)
            for name, n_in, n_out in (("q0", self.sa_dim, 256), ("q1", 768, 256), ("q2", 256, 256), ("q3", 256, 1))
        ]

    def _basis_rows(self):
        """Layer inputs and dQ/dpreactivation [K, n, .] of the online critic at LAP-sampled buffer rows."""
        K, sd = self.heads, self.sa_dim
        cumulative = self.buffer.eff_priority.cumsum(0)
        u = torch.rand(self.args.basis_rows, device=self.device) * cumulative[-1]
        idx = torch.minimum(torch.searchsorted(cumulative, u, right=True), self.buffer.last)
        sa_emb = self.cached_sa_emb[idx].float()
        sa, emb = (part.expand(K, -1, -1) for part in (sa_emb[:, :sd], sa_emb[:, sd:]))
        (w0, b0), (w1, b1), (w2, b2), (w3, _) = (layer.master for layer in self.layers)
        p0 = torch.baddbmm(b0, sa, w0)
        d0 = p0.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        h0 = p0 / d0
        in1 = torch.cat((h0, emb), -1)
        p1 = torch.baddbmm(b1, in1, w1)
        h1 = F.elu(p1)
        p2 = torch.baddbmm(b2, h1, w2)
        g2 = w3.mT * torch.where(p2 > 0, 1.0, p2.exp())
        g1 = torch.bmm(g2, w2.mT) * torch.where(p1 > 0, 1.0, p1.exp())
        dh0 = torch.bmm(g1, w1[:, :256].mT)
        g0 = (dh0 - p0.sign() * (dh0 * h0).mean(-1, keepdim=True)) / d0
        return (sa, in1, h1, F.elu(p2)), (g0, g1, g2, torch.ones_like(d0))

    @torch.no_grad()
    def set_basis(self):
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")  # TF32's 1e-3 error would swamp the small eigenvalues
        opt = self.critic_opt
        count = opt.step_t.clamp_min(1).float()  # moments are zero before the first step
        corrections = 1.0 - opt.beta1**count, 1.0 - opt.beta2**count
        for layer, x, g in zip(self.layers, *self._basis_rows()):
            layer.set_basis(x, g, *corrections)
        torch.set_float32_matmul_precision(precision)

    def _refresh_body(self, *, refresh_policy, refresh_norm, need_features=None):
        super()._refresh_body(refresh_policy=refresh_policy, refresh_norm=refresh_norm, need_features=need_features)
        if refresh_norm:  # once per rollout, never inside the captured in-segment refresh
            self.set_basis()

    @torch.no_grad()
    def _crit_step_5k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        oc = self.critic_opt
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        K = self.heads
        _ens_critic_fwd_fused_kernel[(K, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority), float(c.prior_coef),
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16, NH=K, HAS_PRIOR=bool(c.prior_coef),
            **CRITIC_KERNEL_LAUNCH["crit_fwd"],
        )
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16, **CRITIC_KERNEL_LAUNCH["crit_bwd"],
        )
        count = (oc.step_t + step_off).float()
        for layer, x, g in zip(
            self.layers,
            (self.sa_s.expand(K, -1, -1), self.in1_s, self.h1_s, self.h2_s),
            (self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s.unsqueeze(-1)),
        ):
            layer.step(x.float(), g.float(), oc.lr, oc.beta1, oc.beta2, oc.eps, count)
        _ens_update_priorities_kernel[(256 // PRIORITY_ROWS,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K), ROWS=PRIORITY_ROWS, num_warps=PRIORITY_WARPS,
        )
        if log_metrics:
            self.log_crit_fn()

    @torch.no_grad()
    def capture(self):
        """The base capture's warmup runs real steps; it restores its own state, this restores the moments."""
        state = [x for layer in self.layers for x in (layer.m, layer.v)]
        saved = [x.clone() for x in state]
        super().capture()
        for x, s in zip(state, saved):
            x.copy_(s)


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_belief_eigen_v6 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks (2N rows split at chunk C/2)")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("the indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

    if args.rollout_threads <= 0:
        args.rollout_threads = resolve_rollout_threads(args.num_envs)
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = FastEnsAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = EigenAdamCritic(agent, buffer, args, device)
        actor_trainer = FastEnsActorV1(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        # Bind 16-core zero-Python fused C rollout for HalfCheetah-v4 after staggered warmup!
        # The index head's output weight starts at zero, so the warmup's base-actor host draws are the
        # indexed policy's exactly. From here every env acts with its own sphere z, redrawn at each reset in C.
        fused_rollout = None
        if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
                mean_action=args.act_noise == "mean",
            )
            resources.callback(fused_rollout.close)
        elif args.indexed or args.act_noise == "mean":
            raise ValueError("indexed behavior and act_noise=mean need the native MuJoCo vector env")

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            """Keep the accepted last-round move's old/half/new laws (lerp of rollback -> current weights, exact
            restore) plus G_hat and the seed of the step-time paired-gain draws. No host sync."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)  # train_rollout's last draw seed
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
                host_actor.refresh()
                for step in range(args.num_steps):
                    with timer.span("rollout", use_cuda=False):
                        observations = next_obs_np
                        raw_observations = obs_norm.raw.copy()
                        native, actions, behavior_alpha, behavior_beta = act(observations)
                    with timer.span("env", use_cuda=False):
                        raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                    with timer.span("normalize_transfer", use_cuda=False):
                        raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                        rewards = rew_norm.normalize(raw_rewards, terminated)
                        next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                        transfer.push(
                            step,
                            rewards,
                            terminated,
                            truncated,
                            transition_observations=transition,
                            observations=observations,
                            native_actions=native,
                            behavior_alpha=behavior_alpha,
                            behavior_beta=behavior_beta,
                            raw_observations=raw_observations,
                            raw_next=raw_transition,
                            raw_rewards=np.asarray(raw_rewards)[:, None],
                            env_ids=env_ids,
                        )
                    global_step += args.num_envs
                    for index, info in enumerate(infos.get("final_info", ())):
                        if info and "episode" in info:
                            if suppress[index]:
                                suppress[index] = False
                                continue
                            value = float(info["episode"]["r"])
                            writer.add_scalar("charts/episodic_return", value, global_step)
                            writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                            print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            with torch.no_grad():  # behavior (per-env z) vs the mean head at the same, pre-update weights
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
