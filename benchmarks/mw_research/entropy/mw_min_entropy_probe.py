# Entropy probe of mw_min_v1 (diagnostic only; the training path is mw_min_v1's, bitwise, by construction).
# Question: why does the meta-writer lower action entropy far faster per nat of write KL than PG does?
# Per write and agent it records (benchmarks/mw_research/entropy/data/<exp>.npz, plus entdiag/* tags):
#   h = d(mean native action entropy)/d(weights) on the consumed rollout (same layout/tangent/env-mean as g);
#   the write's route split d = d_W (W m) + d_G ((G m) * g) and each route's first-order entropy change h.d;
#   second-order (curvature) entropy change of d, d_W, d_G and of d's g-orthogonal part (H(+x)+H(-x)-2H(0));
#   same-KL controls: plain PG g, EMA_0.9(g), EMA_0.99(g) and the undecayed sum of g (an integrator of PG),
#   each solved onto the writer's trust region: finite and first-order entropy change;
#   lag-k cosines of g, split along h-hat and orthogonal to it, per group; the next PG along the last h-hat;
#   the meta-credit on the raw proposal c = -d(next loss)/d(raw), projected on h-hat;
#   the effect of the meta-step itself: the write recomputed under the pre-step rule, h.(d - d_old).
import importlib.util
import math
import os
import sys
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "mw_min_v1", ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_min_v1.py")
M = importlib.util.module_from_spec(_spec)
sys.modules["mw_min_v1"] = M
_spec.loader.exec_module(M)

from dataclasses import dataclass  # noqa: E402

from torch.utils.tensorboard import SummaryWriter  # noqa: E402


@dataclass
class ProbeArgs(M.Args):
    write_rule: str = "learned"
    """learned (mw_min_v1) | ema: the fixed, never-trained rule raw = EMA_beta(g) (beta = 1: the undecayed sum),
    through the same tangent projection, size normalization and trust solve: an integrator of PG"""
    ema_beta: float = 0.99
    """decay of the ema rule's running sum of g"""
    entropy_match: bool = False
    """DIAGNOSTIC harm test, not a method: after each learned write, shift it along the entropy gradient h (inside the
    kept graph, constant shift) so its entropy change equals that of the same-KL plain PG write"""

GROUPS, PROBE_RMS = M.GROUPS, M.PROBE_RMS


class ProbedMetaWriter(M.MetaWriter):
    """mw_min_v1's MetaWriter, also keeping each write's raw proposal (in graph) for the meta-credit probe."""

    fixed_raw = None

    def forward(self, state, gradient, data, noise):
        if self.fixed_raw is None:
            memory, raw = self.flat(gradient, state["memory"])
        else:
            memory, raw = state["memory"], self.fixed_raw.pop(0)
        self.kept_raw.append(raw)
        delta = {name: step if name == "scalars" else M.tangent(state[name], step)
                 for name, step in self.layout.unflatten(raw).items()}
        flat = self.layout.flatten(delta)
        size = (flat.square().mean(1) + 1e-24).sqrt()
        unit = self.layout.unflatten(flat * (PROBE_RMS / size)[:, None])

        def kl_at(scale):
            return self.policy_kl(M.retract(state, unit, scale.float())[0], noise, data)

        scale, info = M.solve_trust(kl_at, self.write_kl, torch.ones_like(size, dtype=torch.float64))
        written, angle = M.retract(state, unit, scale.float())
        info.update(raw_rms=size.detach(), angle=angle.detach())
        return {"memory": memory, **written}, info


def tangent_flat(layout, state, flat):
    groups = layout.unflatten(flat)
    return layout.flatten({n: v if n == "scalars" else M.tangent(state[n], v) for n, v in groups.items()})


def unit_of(layout, state, raw):
    """The writer's normalization of a raw proposal: tangent, then per-element rms PROBE_RMS."""
    flat = tangent_flat(layout, state, raw)
    return flat * (PROBE_RMS / (flat.square().mean(1, keepdim=True) + 1e-24).sqrt())


def entropy_gradient(meta, weights, state, data, num_agents):
    """(A, W) d(mean per-state entropy)/d(weights): the policy_gradient construction with the entropy objective."""
    leaves = {key: value.detach().requires_grad_() for key, value in weights.items()}
    with torch.enable_grad():
        alpha, beta, _ = meta.policy(meta.actor(leaves, data["obs"]), data["native"])
        objective = Beta(alpha, beta, validate_args=False).entropy().sum(-1).mean(1).sum()
        grads = dict(zip(M.WEIGHT_KEYS, torch.autograd.grad(objective, [leaves[k] for k in M.WEIGHT_KEYS])))
    groups = {"narrow": torch.cat((grads["first_gate"], grads["first_up"]), 1),
              "wide": torch.cat([grads[k] for k in ("first_down", "second_gate", "second_up", "second_down",
                                                    "head")], 1),
              "scalars": torch.cat((grads["log_gain"], grads["bias"]), 1)[..., None]}
    groups = {n: v.unflatten(0, (num_agents, -1)).mean(1) for n, v in groups.items()}
    for n in ("narrow", "wide"):
        groups[n] = M.tangent(state[n].detach(), groups[n])
    return meta.layout.flatten(groups)


def cos(a, b):
    return F.cosine_similarity(a, b, dim=1, eps=1e-30)


class Probe:
    def __init__(self, meta, layout, args, num_agents, path):
        self.meta, self.layout, self.args, self.P, self.path = meta, layout, args, num_agents, path
        self.rows, self.hist = [], deque(maxlen=8)
        self.ema09 = self.ema099 = self.cum = None
        self.prev_hhat = self.prev_dW = None
        self.pending = {}
        idx = np.arange(layout.weights)
        off = sum(layout.sizes[:2])
        self.masks = {"narrow": (idx >= 0) & (idx < layout.sizes[0]),
                      "wide": (idx >= layout.sizes[0]) & (idx < off),
                      "log_gain": (idx >= off) & (idx < off + layout.logits),
                      "bias": idx >= off + layout.logits}
        h, L, w = layout.hidden, layout.logits, layout.width
        head0 = layout.sizes[0] + 4 * h * w
        self.masks["head"] = (idx >= head0) & (idx < off)
        self.masks["scalars"] = idx >= off
        self.masks = {k: torch.as_tensor(v, device="cuda") for k, v in self.masks.items()}

    def _entropy(self, state, noise, data):
        meta = self.meta
        alpha, beta, _ = meta.policy(meta.actor(meta.sample(state, noise), data["obs"]), data["native"])
        ent = Beta(alpha, beta, validate_args=False).entropy().sum(-1) + meta.log_action_scale.sum()
        return ent.unflatten(0, (self.P, meta.num_envs)).flatten(1).mean(1).double()

    def moved(self, state, d):
        ones = torch.ones(self.P, device=d.device)
        return M.retract(state, self.layout.unflatten(d), ones)[0]

    def dH(self, state, d, noise, data, base):
        return self._entropy(self.moved(state, d), noise, data) - base

    def curvature(self, state, d, noise, data, base):
        return (self._entropy(self.moved(state, d), noise, data) + self._entropy(self.moved(state, -d), noise, data)
                - 2 * base)

    def control(self, state, u, noise, data, h, base):
        unit = unit_of(self.layout, state, u)
        units = self.layout.unflatten(unit)
        ones = torch.ones(self.P, device=u.device, dtype=torch.float64)
        scale, info = M.solve_trust(lambda s: self.meta.policy_kl(M.retract(state, units, s.float())[0], noise, data),
                                    self.meta.write_kl, ones)
        d = unit * scale.float()[:, None]
        return self.dH(state, d, noise, data, base), (h * d).sum(1), info["written_kl"], d

    @torch.no_grad()
    def on_write(self, step, prev, new, graphs, gradient, weights, data, noise, snapshot, orig_flat, conc):
        lay, P = self.layout, self.P
        r = {"step": np.full(P, step, dtype=np.float64)}
        h = entropy_gradient(self.meta, weights, prev, data, P)
        hhat = h / h.norm(dim=1, keepdim=True).clamp_min(1e-30)
        base = self._entropy(prev, noise, data)
        r["H"] = base
        r["conc"] = conc
        r["h_norm"] = h.norm(dim=1)
        r["cos_g_h"] = cos(gradient, h)
        for k, m in self.masks.items():
            r[f"hshare_{k}"] = h[:, m].square().sum(1) / h.square().sum(1)
        # routes of the actual write
        memory = torch.cat([g["memory"] for g in graphs])
        if self.meta.fixed_raw is not None:  # the ema rule: one fixed route
            rawW = self.fixed_used
            rawG = torch.zeros_like(rawW)
        else:
            rawW = orig_flat.delta(memory)
            rawG = orig_flat.gate(memory) * gradient if hasattr(orig_flat, "gate") else torch.zeros_like(rawW)
        raw = rawW + rawG
        tW, tG = tangent_flat(lay, prev, rawW), tangent_flat(lay, prev, rawG)
        size = ((tW + tG).square().mean(1, keepdim=True) + 1e-24).sqrt()
        scale = self.last_scale.float()[:, None]
        dW, dG = tW * (PROBE_RMS / size) * scale, tG * (PROBE_RMS / size) * scale
        d = dW + dG
        recon = self.moved(prev, d)
        r["recon_err"] = torch.stack([(recon[n] - new[n]).abs().flatten(1).max(1).values for n in GROUPS]).max(0).values
        r["dH_write"] = self._entropy(new, noise, data) - base
        r["fo_write"], r["fo_W"], r["fo_G"] = (h * d).sum(1), (h * dW).sum(1), (h * dG).sum(1)
        for k, m in self.masks.items():
            r[f"fo_write_{k}"] = (h[:, m] * d[:, m]).sum(1)
        r["share_W"] = dW.square().sum(1) / d.square().sum(1)
        r["share_G"] = dG.square().sum(1) / d.square().sum(1)
        r["cos_dW_dG"], r["cos_d_g"], r["cos_dW_g"], r["cos_dG_g"] = cos(dW, dG), cos(d, gradient), cos(dW, gradient), cos(dG, gradient)
        r["cos_d_h"], r["cos_dW_h"], r["cos_dG_h"] = cos(d, h), cos(dW, h), cos(dG, h)
        r["cos_dW_prev"] = cos(dW, self.prev_dW) if self.prev_dW is not None else torch.full((P,), float("nan"), device=d.device)
        self.prev_dW = dW
        ghat = gradient / gradient.norm(dim=1, keepdim=True)
        dperp = d - (d * ghat).sum(1, keepdim=True) * ghat
        r["fo_perp"] = (h * dperp).sum(1)
        r["perp_share"] = dperp.square().sum(1) / d.square().sum(1)
        r["curv_write"] = self.curvature(prev, d, noise, data, base)
        r["curv_W"] = self.curvature(prev, dW, noise, data, base)
        r["curv_G"] = self.curvature(prev, dG, noise, data, base)
        r["curv_perp"] = self.curvature(prev, dperp, noise, data, base)
        r["dH_perp"] = self.dH(prev, dperp, noise, data, base)
        # gate along h
        if hasattr(orig_flat, "gate") and self.meta.fixed_raw is None:
            gam = orig_flat.gate(memory)
            r["gate_mean"], r["gate_std"] = gam.mean(1), gam.std(1)
            for k in ("log_gain", "bias", "head", "narrow"):
                r[f"gate_mean_{k}"] = gam[:, self.masks[k]].mean(1)
            r["hg_dot"] = (h * gradient).sum(1)
            r["h_gam_g"] = (h * gam * gradient).sum(1)
            hg = h * gradient
            r["corr_gate_hg"] = cos(gam - gam.mean(1, keepdim=True), hg - hg.mean(1, keepdim=True))
        # same-KL controls
        g_t = gradient
        self.ema09 = g_t if self.ema09 is None else 0.9 * self.ema09 + g_t
        self.ema099 = g_t if self.ema099 is None else 0.99 * self.ema099 + g_t
        self.cum = g_t if self.cum is None else self.cum + g_t
        for name, u in (("pg", g_t), ("ema09", self.ema09), ("ema099", self.ema099), ("cum", self.cum)):
            dh, fo, kl, du = self.control(prev, u, noise, data, h, base)
            r[f"dH_{name}"], r[f"fo_{name}"], r[f"kl_{name}"] = dh, fo, kl
            r[f"cos_d_{name}"] = cos(d, du)
        # lags of g, split along h-hat
        gh = (gradient * hhat).sum(1, keepdim=True)
        gperp = gradient - gh * hhat
        r["g_along_h"] = gh[:, 0]
        for k, (g_old, hh_old, gperp_old, gh_old) in enumerate(reversed(self.hist), start=1):
            r[f"lag{k}_cos"] = cos(gradient, g_old)
            if k == 1:
                r["lag1_perp_cos"] = cos(gperp, gperp_old)
                r["g_along_prev_h"] = (gradient * hh_old).sum(1)
                r["prev_g_along_prev_h"] = gh_old[:, 0]
                r["hhat_lag1_cos"] = (hhat * hh_old).sum(1)
                for name, m in self.masks.items():
                    r[f"lag1_cos_{name}"] = cos(gradient[:, m], g_old[:, m])
        self.hist.append((gradient, hhat, gperp, gh))
        # meta-credit from this iteration's meta-step (on the previous write; c along that write's h-hat)
        for key, value in self.pending.items():
            r[key] = value
        self.pending = {}
        # effect of this iteration's meta-step on the write
        if snapshot is not None:
            raw_old = functional_call(orig_flat, snapshot, (gradient, prev["memory"]))[1]
            u_new, u_old = unit_of(lay, prev, raw), unit_of(lay, prev, raw_old)
            r["meta_turn_cos"] = cos(u_new, u_old)
            r["fo_metastep"] = (h * (u_new - u_old)).sum(1) * self.last_scale.float()
        self.prev_hhat = hhat
        self.rows.append({k: (v.detach().double().cpu().numpy() if torch.is_tensor(v) else v) for k, v in r.items()})
        return {f"entdiag/{k}": v.float().mean() for k, v in r.items()
                if torch.is_tensor(v) and k in TB_KEYS}

    def meta_credit(self, credit_raw, prev_states):
        """c = -d loss/d raw per agent (tangent at the write's prior state), projected on that write's h-hat."""
        if self.prev_hhat is None:
            return
        c = tangent_flat(self.layout, prev_states, credit_raw)
        self.pending["c_cos_h"] = cos(c, self.prev_hhat)
        self.pending["c_along_h_rel"] = (c * self.prev_hhat).sum(1) / c.norm(dim=1).clamp_min(1e-30)

    def dump(self):
        keys = sorted({k for row in self.rows for k in row})
        out = {}
        for k in keys:
            out[k] = np.stack([row[k] if k in row else np.full(self.P, np.nan) for row in self.rows])
        np.savez_compressed(self.path, **out)


TB_KEYS = {"H", "fo_write", "fo_W", "fo_G", "dH_write", "share_W", "share_G", "cos_d_g", "cos_g_h", "dH_pg", "dH_cum",
           "dH_ema09", "dH_ema099", "lag1_cos", "lag1_perp_cos", "c_cos_h", "fo_metastep", "curv_write", "fo_perp"}


def main(args=None):
    args = M.validate_args(tyro.cli(ProbeArgs) if args is None else args)
    M.configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    P, E, T = args.num_agents, args.num_envs, args.num_steps
    N = P * E
    horizon = M.episode_horizon(args.env_id)
    args.num_iterations = (args.total_timesteps // E - horizon) // T
    stamp = int(time.time())
    names = [args.exp_name] + [f"{args.exp_name}_a{k}" for k in range(1, P)]
    run_names = [f"{args.env_id}__{name}__{args.seed}__{stamp}" for name in names]
    resources = ExitStack()
    writers = []
    for run_name in run_names:
        writers.append(SummaryWriter(f"runs/{run_name}"))
        resources.callback(writers[-1].close)
    log = writers[0]
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)
    try:
        envs = M.make_split_mujoco_vector_env(args.env_id, N, num_groups=args.env_groups,
                                              num_threads=args.env_threads, capture_video=False,
                                              run_name=run_names[0])
        resources.callback(envs.close)
        space = envs.single_action_space
        low, high = np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)
        obs_shape = envs.single_observation_space.shape
        obs_dim, act_dim = int(np.prod(obs_shape)), int(np.prod(space.shape))
        layout = M.Layout(obs_dim, 2 * act_dim, max(1, round(2.0 * (M.WIDTH + 1) / 3.0)))
        state = M.initial_state(layout, args, device, [M.agent_seed(args.seed, k) for k in range(P)])
        meta = ProbedMetaWriter(layout, args, torch.as_tensor(np.log(high - low), device=device)).to(device)
        meta.kept_raw = []
        meta_optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, betas=(0.9, 0.99), fused=True)
        critic = M.Critic(obs_dim).to(device)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=args.critic_learning_rate, eps=1e-5, fused=True)
        value_loss_fn = M.critic_loss
        orig_flat = meta.flat
        if args.compile:
            meta.actor = torch.compile(M.actor_forward, dynamic=False)
            meta.flat = torch.compile(meta.flat, dynamic=False)
            value_loss_fn = torch.compile(M.critic_loss, dynamic=False)
        parameters = dict(meta.named_parameters())
        gae_fn = M.get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        bootstraps = M.TruncationBootstrapCache(T, N, obs_shape)
        noise_generator = torch.Generator(device=device).manual_seed(args.seed + 1000 * args.noise_seed)
        host_actor = M.make_population_actor(N, obs_dim, layout.logits, layout.hidden, M.WIDTH)
        policy = M.GroupedBetaPolicy(host_actor, np.random.default_rng(args.seed), envs.bounds, act_dim, low, high)
        transfer = M.RolloutTransfer(T, N, obs_shape, device, fields={"observations": obs_shape,
                                                                       "native_actions": (act_dim,)})
        resources.callback(transfer.close)
        obs_norm = M.SplitObsNorm(envs.group_sizes, obs_shape)
        rew_norm = M.SplitRewardNorm(envs.group_sizes, args.gamma)
        rollout = M.PipelinedRollout(envs, policy, obs_norm, rew_norm)
        resources.callback(rollout.close)
        probe = Probe(meta, layout, args, P, data_dir / f"{args.exp_name}.npz")
        rule_sum = None

        with torch.no_grad():
            noise = meta.draw_noise(P, noise_generator)
            weights = meta.sample(state, noise)
        host_actor.load(weights)
        offsets = np.concatenate([M.compute_phase_offsets(E, horizon, M.agent_seed(args.seed, k)) for k in range(P)])
        warm = M.run_phase_warmup(envs, obs_norm=obs_norm, act_fn=lambda obs: policy.full(obs)[1], horizon=horizon,
                                  phase_offsets=offsets, seed=args.seed, rew_norm=rew_norm)
        suppress = warm.suppress_mask.copy()
        rollout.start(warm.next_obs)
        global_step = E * horizon
        start_time = time.perf_counter()
        graphs, raws, write_prev = None, None, None
        params = list(parameters.values())

        for iteration in range(1, args.num_iterations + 1):
            for step in range(T):
                tr = rollout.step(prefetch=step < T - 1)
                bootstraps.push_normalized(step, tr.truncations, tr.transition_observations)
                transfer.push(step, tr.rewards, tr.terminations, tr.truncations, observations=tr.observations,
                              native_actions=tr.native)
                global_step += E
                finished = tr.infos.get("_final_info")
                if finished is not None and finished.any():
                    for index in np.flatnonzero(finished):
                        info = tr.infos["final_info"][index]
                        if not info or "episode" not in info:
                            continue
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        writers[index // E].add_scalar("charts/episodic_return", float(info["episode"]["r"]),
                                                       global_step)

            with torch.no_grad():
                batch = transfer.upload()
                obs = batch.fields["observations"]
                values = critic(obs)
                truncation_values = torch.zeros_like(values)
                final_obs, slots = bootstraps.entries(device)
                bootstraps.reset()
                if slots.numel():
                    truncation_values.view(-1).index_copy_(0, slots, critic(final_obs))
                tail_value = critic(transfer.observation(rollout.observations))
                outer_adv, returns = M.outer_advantage(gae_fn, batch.rewards, values, batch.terminations,
                                                       batch.truncations, truncation_values, tail_value,
                                                       args.gamma, args.gae_lambda, P)
                data = {"obs": obs.transpose(0, 1).contiguous(),
                        "native": batch.fields["native_actions"].transpose(0, 1).contiguous(),
                        "outer_adv": outer_adv}
                alpha, beta, logp = meta.policy(meta.actor(weights, data["obs"]), data["native"])
                data.update(alpha=alpha, beta=beta, exec_logp=logp.sum(-1))
                concentration = (alpha + beta).unflatten(0, (P, E)).mean((1, 2, 3))
                named = {"policy/concentration": concentration.mean()}

            snapshot = None
            if args.write_rule == "ema":
                graphs = None
            if graphs is not None:
                # mw_min_v1.meta_gradient, plus d loss / d raw for the credit probe (same param gradients)
                sums = torch.zeros(2, sum(p.numel() for p in params), device=device)
                count = torch.zeros((), device=device)
                credits = []
                for k, new in enumerate(graphs):
                    now = M.agent_data(data, k, meta.num_envs)
                    lp = meta.logp(meta.sample(new, M.agent_rows(noise, k)), now)
                    loss = -(now["outer_adv"] * lp).mean()
                    grads = torch.autograd.grad(loss, params + [raws[k]], allow_unused=True)
                    credits.append(-grads[-1].detach())
                    flat = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                      for g, p in zip(grads[:-1], params)])
                    norm = flat.norm()
                    valid = norm.isfinite() & (norm > 0)
                    sums[k % 2] += torch.where(valid, flat / norm.clamp_min(1e-30), 0.0)
                    count += valid
                mean = sums.sum(0) / count.clamp_min(1)
                graphs = None
                with torch.no_grad():
                    probe.meta_credit(torch.cat(credits), write_prev)
                if count.item():
                    snapshot = {n: p.detach().clone() for n, p in orig_flat.named_parameters()}
                    for parameter, grad in zip(params, mean.split([p.numel() for p in params])):
                        parameter.grad = grad.view_as(parameter)
                    meta_optimizer.step()
                    meta_optimizer.zero_grad(set_to_none=True)
            flat_obs, flat_returns, flat_values = obs.flatten(0, 1), returns.flatten(), values.flatten()
            for _ in range(args.critic_epochs):
                value_loss = value_loss_fn(critic, flat_obs, flat_returns, flat_values, args.value_clip)
                critic_optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), args.critic_max_grad_norm, foreach=True)
                critic_optimizer.step()
                critic.normalize()

            with torch.no_grad():
                gradient = M.policy_gradient(meta, weights, state, data, P)
            meta.kept_raw = []
            if args.write_rule == "ema":
                rule_sum = gradient if rule_sum is None else args.ema_beta * rule_sum + gradient
                meta.fixed_raw = [rule_sum[k:k + 1] for k in range(P)]
                probe.fixed_used = rule_sum
                with torch.no_grad():
                    graphs, aux = M.write_population(meta, state, gradient, data, noise, P)
                meta.fixed_raw = []  # non-None: the probe's fixed-route mode; nothing to differentiate
            else:
                graphs, aux = M.write_population(meta, state, gradient, data, noise, P)
                if args.entropy_match:
                    with torch.no_grad():
                        h_now = entropy_gradient(meta, weights, state, data, P)
                        base = probe._entropy(state, noise, data)
                        written = {n: torch.cat([g[n] for g in graphs]).detach() for n in GROUPS}
                        dh_write = probe._entropy(written, noise, data) - base
                        dh_pg = probe.control(state, gradient, noise, data, h_now, base)[0]
                        lam = ((dh_pg - dh_write) / h_now.double().square().sum(1).clamp_min(1e-30)).float()
                        shift = tangent_flat(layout, written, h_now * lam[:, None])
                        named["entdiag/match_shift_rms"] = shift.square().mean().sqrt()
                        named["entdiag/match_gap"] = (dh_pg - dh_write).mean()
                    ones = torch.ones(1, device=device)
                    graphs = [{"memory": g["memory"],
                               **M.retract({n: g[n] for n in GROUPS},
                                           layout.unflatten(shift[k:k + 1]), ones)[0]}
                              for k, g in enumerate(graphs)]
            raws = meta.kept_raw
            meta.kept_raw = []
            with torch.no_grad():
                previous = state
                state = {name: torch.cat([new[name] for new in graphs]).detach() for name in previous}
                probe.last_scale = aux["trust_scale"]
                named.update(probe.on_write(global_step, previous, state, graphs, gradient, weights, data, noise,
                                            snapshot, orig_flat, concentration))
                write_prev = previous
                noise = meta.draw_noise(P, noise_generator)
                weights = meta.sample(state, noise)
            host_actor.load(weights)
            named["write/kl"] = aux["written_kl"].mean()
            logged = M.gather_metrics(named)
            for name, value in logged.items():
                log.add_scalar(name, value, global_step)
            if iteration % 20 == 0:
                probe.dump()
                sps = int((global_step - E * horizon) / (time.perf_counter() - start_time))
                print(f"step={global_step} SPS={sps} H={logged['entdiag/H']:.3f}", flush=True)
        probe.dump()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
