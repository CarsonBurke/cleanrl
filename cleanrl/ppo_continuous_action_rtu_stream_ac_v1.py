# Stream AC(lambda)-RTU v1 (Farr et al. 2605.24709v2 Alg. 2 with Elsayed et al. 2410.14606v2 ObGD). NOT PPO.
# One environment, one parameter update after every environment step, eligibility traces, no replay,
# rollout, epochs or Adam. Separate actor and critic: encoder -> RTU (h = Lambda h + W x, exact RTRL
# sensitivities S for W, nu, omega; one-step credit for the encoder) -> head. Gradients are derived by
# hand, so one branchless graph holds the whole step and one call per env step is the only round trip.
# Hypothesis: exact RTRL credit (--history rtrl) helps a true streaming learner against the one-step
# control (--history onestep); see docs/rtu-streaming-design-20261101.md for equations and limits.
import random
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

POSITION_DIMS = {"HalfCheetah-v4": 8, "Hopper-v4": 5, "Walker2d-v4": 8}
LAYER_NORM_EPS = 1e-5


@dataclass
class Args:
    exp_name: str = "rtu_stream_ac_v1"
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 2_000_000
    history: Literal["rtrl", "onestep", "off"] = "rtrl"
    """rtrl: S_t = Lambda S_{t-1} + I_t. onestep: S_t = I_t, state still carried. off: no carried state."""
    mask_velocities: bool = False
    recurrent_heads: Literal["both", "critic", "actor"] = "both"
    rtu_units: int = 32
    """Complex units."""
    rtu_input_dim: int = 16
    mlp_width: int = 64
    sparsity: float = 0.9
    trace_lambda: float = 0.8
    gamma: float = 0.99
    alpha_pi: float = 1.0
    alpha_v: float = 1.0
    kappa_pi: float = 1.5
    kappa_v: float = 1.0
    ent_coef: float = 0.01
    device: Literal["cuda", "cpu"] = "cuda"
    compile: bool = True
    env_threads: int = 1
    log_interval_steps: int = 16384
    staleness_interval_steps: int = 262144
    """Sec. 4.4 staleness replay and lag-64 update cosine; 0 disables."""
    staleness_window: int = 256


def layer_norm(y):
    """Non-affine LayerNorm of a vector, returning what its vector-Jacobian product needs."""
    centered = y - y.mean()
    scale = (centered.square().mean() + LAYER_NORM_EPS).sqrt()
    return centered / scale, centered, scale


def layer_norm_vjp(cotangent, centered, scale):
    return (cotangent - cotangent.mean()) / scale - centered * (cotangent * centered).mean() / scale ** 3


def sparse_uniform(generator, outputs, fan_in, sparsity):
    """Elsayed Alg. 1: U[-1/sqrt(fan_in), 1/sqrt(fan_in)] with a sparsity share of each unit's inputs zeroed."""
    bound = fan_in ** -0.5
    weight = (2.0 * torch.rand(outputs, fan_in, generator=generator) - 1.0) * bound
    zeros = int(sparsity * fan_in)
    for row in weight:
        row[torch.randperm(fan_in, generator=generator)[:zeros]] = 0.0
    return weight


def obgd_step(theta, z, g, delta, discount, alpha, kappa):
    """Eligibility trace then ObGD (Elsayed Alg. 3); returns (M, alpha_t, ||delta theta||_1)."""
    z.mul_(discount).add_(g)
    z_norm = z.abs().sum()
    effective = alpha * kappa * delta.abs().clamp(min=1.0) * z_norm
    step_size = alpha / effective.clamp(min=1.0)
    theta.add_(step_size * delta * z)
    return effective, step_size, step_size * delta.abs() * z_norm


class RTUNetwork(nn.Module):
    """encoder -> RTU -> head, with flat parameters and hand-derived credit.

    All state is a requires_grad=False Parameter: CUDA graphs treat those as static inputs, so nothing
    is re-copied per replay. Everything is mutated in place; nothing here branches on data.
    """

    def __init__(self, obs_dim, out_dim, units, input_dim, width, *, history, recurrent, sparsity, generator,
                 log_std=False, dtype=torch.float32):
        super().__init__()
        self.units, self.input_dim, self.out_dim = units, input_dim, out_dim
        self.has_log_std = log_std
        self.carry = 1.0 if recurrent and history != "off" else 0.0
        self.keep = 1.0 if recurrent and history == "rtrl" else 0.0

        def linear(outputs, fan_in):
            return sparse_uniform(generator, outputs, fan_in, sparsity), torch.zeros(outputs)

        enc1_w, enc1_b = linear(width, obs_dim)
        enc2_w, enc2_b = linear(input_dim, width)
        head_w, head_b = linear(width, 2 * units)
        out_w, out_b = linear(out_dim, width)
        # LRU/Memorax initialization, as in sepclip RTU-RTRL v4: r^2 ~ U(1e-4, 0.998), phase ~ U(0, 2 pi).
        nu = -0.5 * (torch.rand(units, generator=generator) * (0.998 - 1e-4) + 1e-4).log()
        omega = 2.0 * np.pi * (torch.rand(units, generator=generator) * (1.0 - 1e-4) + 1e-4)
        initial = {
            "enc1_w": enc1_w, "enc1_b": enc1_b, "enc2_w": enc2_w, "enc2_b": enc2_b,
            "w_re": sparse_uniform(generator, units, input_dim, sparsity),
            "w_im": sparse_uniform(generator, units, input_dim, sparsity),
            "nu_log": nu.log(), "omega_log": omega.log(),
            "head_w": head_w, "head_b": head_b, "out_w": out_w, "out_b": out_b,
        }
        if log_std:
            initial["log_std"] = torch.zeros(out_dim)
        self.slices, start = [], 0
        for name, value in initial.items():
            self.slices.append((name, start, start + value.numel(), value.shape))
            start += value.numel()
        self.size = start

        def store(value):
            return nn.Parameter(value.to(dtype), requires_grad=False)

        def zeros(*shape):
            return store(torch.zeros(shape))

        self.theta = store(torch.cat([value.flatten() for value in initial.values()]))
        self.z, self.g = zeros(start), zeros(start)
        self.h_re, self.h_im = zeros(units), zeros(units)
        self.q_re, self.q_im = zeros(units, input_dim), zeros(units, input_dim)
        self.n_re, self.n_im = zeros(units), zeros(units)
        self.o_re, self.o_im = zeros(units), zeros(units)

    def params(self):
        return {name: self.theta[start:end].view(shape) for name, start, end, shape in self.slices}

    def block_norms(self, flat):
        """L1 of a flat vector per named block."""
        return {name: flat[start:end].abs().sum().item() for name, start, end, _ in self.slices}

    def sensitivities(self):
        return self.q_re, self.q_im, self.n_re, self.n_im, self.o_re, self.o_im

    @staticmethod
    def eigenvalue(p):
        nu, omega = p["nu_log"].exp(), p["omega_log"].exp()
        r = (-nu).exp()
        return r * omega.cos(), r * omega.sin(), nu, omega

    @staticmethod
    def encode(p, obs):
        a1, c1, s1 = layer_norm(p["enc1_w"] @ obs + p["enc1_b"])
        t1 = a1.tanh()
        a2, c2, s2 = layer_norm(p["enc2_w"] @ t1 + p["enc2_b"])
        return a2.tanh(), (t1, c1, s1, c2, s2)

    @staticmethod
    def head(p, re, im):
        state = torch.cat((re, im))
        a, c, s = layer_norm(p["head_w"] @ state + p["head_b"])
        t = a.tanh()
        return p["out_w"] @ t + p["out_b"], (state, t, c, s)

    def peek(self, obs):
        """Output at the next step from the committed h under the current parameters; commits nothing."""
        p = self.params()
        x, _ = self.encode(p, obs)
        a, b, _, _ = self.eigenvalue(p)
        re, im = self.carry * self.h_re, self.carry * self.h_im
        return self.head(p, a * re - b * im + p["w_re"] @ x, a * im + b * re + p["w_im"] @ x)[0]

    def advance(self, obs):
        """Commit h_t and S_t (Eq. 5, 6, 7) under the current parameters, then return the head output."""
        p = self.params()
        x, tape = self.encode(p, obs)
        a, b, nu, omega = self.eigenvalue(p)
        lam_re = a * self.carry * self.h_re - b * self.carry * self.h_im
        lam_im = a * self.carry * self.h_im + b * self.carry * self.h_re
        keep = self.keep
        a_q, b_q = a[:, None], b[:, None]
        q_re = keep * (a_q * self.q_re - b_q * self.q_im) + x
        q_im = keep * (a_q * self.q_im + b_q * self.q_re)
        n_re = keep * (a * self.n_re - b * self.n_im) - nu * lam_re
        n_im = keep * (a * self.n_im + b * self.n_re) - nu * lam_im
        o_re = keep * (a * self.o_re - b * self.o_im) - omega * lam_im
        o_im = keep * (a * self.o_im + b * self.o_re) + omega * lam_re
        for store, value in zip(self.sensitivities(), (q_re, q_im, n_re, n_im, o_re, o_im)):
            store.copy_(value)
        self.h_re.copy_(lam_re + p["w_re"] @ x)
        self.h_im.copy_(lam_im + p["w_im"] @ x)
        out, head_tape = self.head(p, self.h_re, self.h_im)
        return out, (p, obs, x, tape, head_tape)

    def credit(self, cotangent, forward, log_std_gradient=None):
        """Write g: backprop through head and one RTU step and encoder, RTRL credit for psi (Farr Sec. 3)."""
        p, obs, x, (t1, c1, s1, c2, s2), (state, t, c, s) = forward
        out_w = torch.outer(cotangent, t)
        head_cotangent = layer_norm_vjp((p["out_w"].T @ cotangent) * (1.0 - t.square()), c, s)
        head_w = torch.outer(head_cotangent, state)
        state_cotangent = p["head_w"].T @ head_cotangent
        g_re, g_im = state_cotangent[:self.units], state_cotangent[self.units:]
        g_re_q, g_im_q = g_re[:, None], g_im[:, None]
        w_re = g_re_q * self.q_re + g_im_q * self.q_im
        w_im = g_im_q * self.q_re - g_re_q * self.q_im
        nu_log = g_re * self.n_re + g_im * self.n_im
        omega_log = g_re * self.o_re + g_im * self.o_im
        x_cotangent = p["w_re"].T @ g_re + p["w_im"].T @ g_im
        enc2_cotangent = layer_norm_vjp(x_cotangent * (1.0 - x.square()), c2, s2)
        enc2_w = torch.outer(enc2_cotangent, t1)
        enc1_cotangent = layer_norm_vjp((p["enc2_w"].T @ enc2_cotangent) * (1.0 - t1.square()), c1, s1)
        enc1_w = torch.outer(enc1_cotangent, obs)
        blocks = [enc1_w.flatten(), enc1_cotangent, enc2_w.flatten(), enc2_cotangent, w_re.flatten(), w_im.flatten(),
                  nu_log, omega_log, head_w.flatten(), head_cotangent, out_w.flatten(), cotangent]
        if log_std_gradient is not None:
            blocks.append(log_std_gradient)
        self.g.copy_(torch.cat(blocks))

    def clear(self, live):
        """Zero z, h and S when live is 0."""
        for store in (self.z, self.h_re, self.h_im, *self.sensitivities()):
            store.mul_(live)


class StreamActorCritic(nn.Module):
    """Update for step t, boundary clear, then act at step t+1, all in one graph with no data branches."""

    STATS = ("M_pi", "alpha_pi", "over_pi", "step_l1_pi", "M_v", "alpha_v", "over_v", "step_l1_v", "abs_delta",
             "step_l1_pi_max", "step_l1_v_max")

    def __init__(self, obs_dim, act_dim, args, dtype=torch.float32):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.discount, self.gamma = args.gamma * args.trace_lambda, args.gamma
        self.alpha_pi, self.alpha_v, self.kappa_pi, self.kappa_v = args.alpha_pi, args.alpha_v, args.kappa_pi, args.kappa_v
        self.ent_coef = args.ent_coef
        generator = torch.Generator().manual_seed(args.seed)
        common = dict(history=args.history, sparsity=args.sparsity, generator=generator, dtype=dtype)
        self.actor = RTUNetwork(obs_dim, act_dim, args.rtu_units, args.rtu_input_dim, args.mlp_width,
                                recurrent=args.recurrent_heads != "critic", log_std=True, **common)
        self.critic = RTUNetwork(obs_dim, 1, args.rtu_units, args.rtu_input_dim, args.mlp_width,
                                 recurrent=args.recurrent_heads != "actor", **common)
        self.log_std_start = self.actor.size - act_dim

        def zeros(*shape):
            return nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)

        # Staged layout: transition obs, next obs, noise, reward, terminated, done.
        self.inputs = zeros(2 * obs_dim + act_dim + 3)
        self.action, self.value, self.delta = zeros(act_dim), zeros(1), zeros(1)
        self.stats = zeros(len(self.STATS))

    def act(self):
        """Advance both networks on the staged next obs, sample from the staged noise, compute g."""
        with torch.no_grad():
            obs = self.inputs[self.obs_dim:2 * self.obs_dim]
            noise = self.inputs[2 * self.obs_dim:2 * self.obs_dim + self.act_dim]
            mean, forward = self.actor.advance(obs)
            std = forward[0]["log_std"].exp()
            self.action.copy_(mean + std * noise)
            # log pi(A): d/d mean = (A - mean)/std^2 = noise/std; d/d log_std = noise^2 - 1. The action
            # stays unclipped here: the log-density is of the sampled action, the env gets it clipped.
            self.actor.credit(noise / std, forward, noise.square() - 1.0)
            value, forward = self.critic.advance(obs)
            self.value.copy_(value)
            self.critic.credit(torch.ones_like(value), forward)

    def update(self):
        """Apply step t's update from (transition obs, reward, terminated, done), then clear on done."""
        with torch.no_grad():
            transition_obs = self.inputs[:self.obs_dim]
            reward, terminated, done = self.inputs[-3], self.inputs[-2], self.inputs[-1]
            delta = reward + self.gamma * (1.0 - terminated) * self.critic.peek(transition_obs)[0] - self.value[0]
            self.delta.copy_(delta[None])
            # d/d log_std of H = sum(log_std) + const is one per dimension; sign(delta) only reaches here.
            self.actor.g[self.log_std_start:].add_(self.ent_coef * delta.sign())
            m_pi, a_pi, l_pi = obgd_step(self.actor.theta, self.actor.z, self.actor.g, delta, self.discount,
                                         self.alpha_pi, self.kappa_pi)
            m_v, a_v, l_v = obgd_step(self.critic.theta, self.critic.z, self.critic.g, delta, self.discount,
                                      self.alpha_v, self.kappa_v)
            self.stats.add_(torch.stack((m_pi, a_pi, (m_pi > 1.0).to(m_pi.dtype), l_pi, m_v, a_v,
                                         (m_v > 1.0).to(m_v.dtype), l_v, delta.abs(), torch.zeros_like(l_pi),
                                         torch.zeros_like(l_v))))
            self.stats[-2:].copy_(torch.maximum(self.stats[-2:], torch.stack((l_pi, l_v))))
            live = 1.0 - done
            self.actor.clear(live)
            self.critic.clear(live)

    def step(self):
        self.update()
        self.act()

    def stage_array(self):
        """Host array to stage inputs into; pinned so uploads stay asynchronous on CUDA."""
        device = self.inputs.device
        if device.type == "cpu":
            return self.inputs.data.numpy(), None
        pinned = torch.empty_like(self.inputs.data, device="cpu", pin_memory=True)
        return pinned.numpy(), pinned

    def stage(self, array, transition_obs, next_obs, noise, reward, terminated, done):
        o, a = self.obs_dim, self.act_dim
        array[:o] = transition_obs
        array[o:2 * o] = next_obs
        array[2 * o:2 * o + a] = noise
        array[-3:] = reward, terminated, done

    @torch.no_grad()
    def staleness(self, network, observations):
        """Relative error of the online S against Eq. 8: S replayed from zero at the current parameters.

        Replays with the network's own recursion, so the online S is compared to its frozen-parameter self.
        """
        online = [value.clone() for value in network.sensitivities()]
        state = network.h_re.clone(), network.h_im.clone()
        for value in (network.h_re, network.h_im, *network.sensitivities()):
            value.zero_()
        for obs in observations:
            network.advance(obs)
        exact = list(network.sensitivities())
        squared_error = sum((left - right).square().sum() for left, right in zip(online, exact))
        squared_norm = sum(right.square().sum() for right in exact)
        error = (squared_error / squared_norm.clamp(min=1e-30)).sqrt().item()
        for store, value in zip(network.sensitivities(), online):
            store.copy_(value)
        network.h_re.copy_(state[0])
        network.h_im.copy_(state[1])
        return error


def mask_velocities(next_obs, transition_obs, position_dims):
    """Zero velocities after normalization; matches v4's VelocityMask without position differences."""
    next_obs[:, position_dims:] = 0.0
    transition_obs[:, position_dims:] = 0.0


def group_cosine(left, right):
    return (torch.dot(left, right) / (left.norm() * right.norm()).clamp(min=1e-30)).item()


def main():
    args = tyro.cli(Args)
    position_dims = POSITION_DIMS[args.env_id] if args.mask_velocities else None
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device(args.device)
    noise_rng = np.random.Generator(np.random.PCG64(args.seed))

    envs = make_mujoco_vector_env(args.env_id, 1, num_threads=args.env_threads)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    low, high = envs.single_action_space.low, envs.single_action_space.high
    obs_norm = VectorObsNorm(1, envs.single_observation_space.shape)
    reward_norm = VectorRewardNorm(1, args.gamma)
    model = StreamActorCritic(obs_dim, act_dim, args).to(device)
    print(f"parameters: actor {model.actor.size}, critic {model.critic.size}")

    stage_array, pinned = model.stage_array()

    def upload():
        if pinned is not None:
            model.inputs.data.copy_(pinned, non_blocking=True)

    noise = np.empty(act_dim, dtype=np.float32)
    raw_obs, _ = envs.reset(seed=args.seed)
    next_obs = obs_norm.normalize(raw_obs)
    if position_dims is not None:
        next_obs = next_obs.copy()
        next_obs[:, position_dims:] = 0.0
    noise_rng.standard_normal(out=noise, dtype=np.float32)
    model.stage(stage_array, next_obs[0], next_obs[0], noise, 0.0, 0.0, 0.0)
    upload()
    model.act()

    step_fn = model.step
    if args.compile:
        started = time.perf_counter()
        step_fn = torch.compile(model.step, mode="reduce-overhead" if device.type == "cuda" else None)
        print(f"wrapped compile in {time.perf_counter() - started:.2f}s; first replay compiles")

    timer = PhaseTimer()
    run_start = time.perf_counter()
    staleness_next = cosine_next = args.staleness_interval_steps or None
    recorded, recording = [], False
    cosine_target, cosine_baseline = None, None
    gradient_baseline = None
    last_log_step, first_replay_done = 0, False
    window_start = time.perf_counter()
    clipped = np.empty((1, act_dim), dtype=np.float32)

    for global_step in range(1, args.total_timesteps + 1):
        with timer.span("env", use_cuda=False):
            # The only per-step read: on CUDA this is the sync that the next graph launch needs anyway.
            np.maximum(np.minimum(model.action.cpu().numpy(), high), low, out=clipped[0])
            raw_obs, rewards, terms, truncs, infos = envs.step(clipped)
        with timer.span("rollout", use_cuda=False):
            terminated, truncated = bool(terms[0]), bool(truncs[0])
            done = terminated or truncated
            next_obs, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
            reward = reward_norm.normalize(rewards, terms)[0]
            if position_dims is not None:
                next_obs, transition_obs = next_obs.copy(), transition_obs.copy()
                mask_velocities(next_obs, transition_obs, position_dims)
            noise_rng.standard_normal(out=noise, dtype=np.float32)
            model.stage(stage_array, transition_obs[0], next_obs[0], noise, reward, float(terminated), float(done))
            upload()
        with timer.span("update", use_cuda=False):
            step_fn()
        if not first_replay_done:
            # Exclude graph compilation from the step-cost figures.
            model.action.cpu()
            first_replay_done = True
            print(f"first update finished {time.perf_counter() - run_start:.2f}s after start", flush=True)
            timer.reset()
            window_start, last_log_step = time.perf_counter(), global_step

        if done:
            for info in infos.get("final_info", ()):
                if info and "episode" in info:
                    episode_return = float(info["episode"]["r"])
                    print(f"global_step={global_step}, episodic_return={episode_return}", flush=True)
                    writer.add_scalar("charts/episodic_return", episode_return, global_step)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

        if staleness_next is not None:
            # Diagnostic replay window: never used for a parameter update.
            if done:
                recorded, recording = [], global_step >= staleness_next
            if recording:
                recorded.append(model.inputs[model.obs_dim:2 * model.obs_dim].clone())
                if len(recorded) >= args.staleness_window:
                    writer.add_scalar("stream/staleness_pi", model.staleness(model.actor, recorded), global_step)
                    writer.add_scalar("stream/staleness_v", model.staleness(model.critic, recorded), global_step)
                    recorded, recording = [], False
                    staleness_next += args.staleness_interval_steps
            if not done:
                if cosine_target is None and global_step >= cosine_next:
                    cosine_baseline = (model.delta * model.critic.z).clone(), (model.delta * model.actor.z).clone()
                    cosine_target = global_step + 64
                elif cosine_target is not None and global_step >= cosine_target:
                    writer.add_scalar("stream/update_cosine_lag64_v",
                                      group_cosine(cosine_baseline[0], model.delta * model.critic.z), global_step)
                    writer.add_scalar("stream/update_cosine_lag64_pi",
                                      group_cosine(cosine_baseline[1], model.delta * model.actor.z), global_step)
                    cosine_target = None
                    cosine_next += args.staleness_interval_steps

        if gradient_baseline is not None:
            if not done:
                # Consecutive committed gradients approximate Elsayed Eq. 3's |gamma grad v' - grad v| entry bound.
                writer.add_scalar("stream/eq3_entry_max_proxy",
                                  (args.gamma * model.critic.g - gradient_baseline).abs().max().item(), global_step)
            gradient_baseline = None

        if global_step % args.log_interval_steps == 0 or global_step == args.total_timesteps:
            interval = max(global_step - last_log_step, 1)
            summary = timer.summary()
            elapsed = time.perf_counter() - window_start
            stats = model.stats.detach().cpu().numpy().copy()
            model.stats.data.zero_()
            for name, value in zip(model.STATS, stats):
                writer.add_scalar(f"stream/{name}", value if name.endswith("_max") else value / interval, global_step)
            for label, network in (("pi", model.actor), ("v", model.critic)):
                blocks = network.block_norms(network.z)
                total = sum(blocks.values()) or 1.0
                for name, value in blocks.items():
                    writer.add_scalar(f"stream/z_share_{label}/{name}", value / total, global_step)
                writer.add_scalar(f"stream/z_l1_{label}", total, global_step)
                memory = network.params()["nu_log"].neg().exp()  # 1/nu, the unit's decay time in steps.
                writer.add_scalar(f"stream/median_memory_{label}", memory.median().item(), global_step)
            if not (torch.isfinite(model.actor.theta).all() and torch.isfinite(model.critic.theta).all()):
                raise FloatingPointError(f"non-finite parameters at step {global_step}")
            gradient_baseline = model.critic.g.clone()
            sps = interval / elapsed
            phases = {name: summary[name]["total_s"] / interval * 1e6 for name in ("env", "rollout", "update")}
            writer.add_scalar("charts/SPS", sps, global_step)
            for name, value in phases.items():
                writer.add_scalar(f"time/{name}_us_per_step", value, global_step)
                writer.add_scalar(f"time/{name}_s", summary[name]["total_s"], global_step)
            writer.add_scalar("time/wall_s", time.perf_counter() - run_start, global_step)
            writer.flush()
            print(f"step={global_step} SPS={sps:.0f} wall={time.perf_counter() - run_start:.0f}s "
                  + " ".join(f"{name}={value:.0f}us" for name, value in phases.items()), flush=True)
            timer.reset()
            window_start, last_log_step = time.perf_counter(), global_step

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
