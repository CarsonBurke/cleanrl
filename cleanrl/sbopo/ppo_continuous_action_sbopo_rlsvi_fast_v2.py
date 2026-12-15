# RLSVI fast v2: v4 posterior with checked, active-column FP64 solves.
# Fuse the two actor batches, reuse projections across successor draws, and
# optionally evaluate only the wide target critic layers in BF16.
# SBOPO-RLSVI v4 — exact per-draw Bellman-residual (GPTD) posterior on compact cell x action-knot features.
#
# v4 vs v3. v3's fitted-RLSVI sweeps diverged at the first refit (job 750: weight norm 1.7e10 at 32k steps,
# spread ~1e5 beta). Least squares onto hat features is not an averager: a feature touched at s only by a
# tiny hat weight gets w ~ y / psi_small, while at s' the same feature fires ~1, so every sweep multiplies
# by psi'/psi. v4 drops the iteration and solves each draw's posterior exactly, once per rollout, in the
# Bellman-residual form (exact for MuJoCo's deterministic transitions):
#     D_k = psi(s, a) - g psi(s', a_k(s')),   y_k = r + s c_k + g Q(s', a_k(s')) - Q(s, a),
#     w_k = (D_k^T D_k + l I)^-1 (D_k^T y_k + l w0_k),   l = s^2 / beta^2,
# with Q the target twin min on both sides. Stability by construction: one SPD solve, no backup operator
# to iterate, and Cov(w_k) = s^2 (D_k^T D_k + l I)^-1 <= beta^2 I (the posterior never exceeds the prior).
# Non-myopic: D_k chains every transition to the draw's OWN next action, so optimism (or a reward) at a
# far state reaches upstream states along that draw's path. The Gram couples cell(s) with cell(s'), so it
# is no longer block diagonal: it is assembled by a fused sparse FP64 scatter (cleanrl.shared.rlsvi_sparse,
# 24 nonzeros per row) and factored over its active columns only; a feature no row touches is an exact zero
# row/column and keeps w0_k.
#
# Features (fixed, unchanged from v3). psi(s, a) = onehot(cell(s)) (x) [hat_1(a_1), ..., hat_M(a_A)] * c:
# cell(s) hashes frozen-standardized raw s by P random hyperplanes (long state lengthscale), hats are 1-D
# piecewise-linear on M knots per joint (compact, partition of unity), c sets the prior std of psi^T w to
# beta. Within a cell a draw is additive over joints: "in this region of states, joint j wants value x".
#
# Belief. K = num_envs - 1 draws Q_k = Q + psi^T w_k; c_{i,k} ~ N(0, 1) per transition and w0_k ~ N(0,
# beta^2 I) make w_k an exact posterior sample. beta = prior_scale (r_max - r_min) / (1 - g); s = the mean
# critic's TD RMS.
#
# Decision. Env e >= 1 holds draw k = e - 1 for one episode; at its reset it draws a new w0_k on the host
# and acts at once with code z_k = R w0_k / beta (the draw's identity, so the design of the next refit
# already uses the new draw's policy). A separate code-conditioned Thompson actor amortizes argmax_a Q_k;
# the exploit actor (env 0, critic target policy) is its own network trained on Q only, so beta-scale
# sample gradients never reach it. No action noise, entropy, schedule, trust region or target clamp.
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rlsvi_sparse import SolveStats, assemble, solve_cg_checked, solve_draws
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    env_backend: str = "auto"
    env_threads: int = 2
    staggered_starts: bool = True
    compile: bool = True
    """compile the critic and bootstrap, capture the merged actor eagerly. Both training steps use GPU graphs"""

    # mean critic: twin Q over SALE features, trained on the re-expressed window
    zs_dim: int = 256
    hidden_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    critic_batch_size: int = 256
    critic_updates: int = 1024
    target_refresh: int = 256
    """hard-refresh target critic and SALE encoder stages every N critic steps (divides critic_updates)"""
    window: int = 8
    """rollouts of transitions the critic and the posterior use, re-expressed under the current policy"""

    # posterior over w_k
    hash_planes: int = 7
    """random hyperplanes hashing standardized raw s into 2^P cells (the state lengthscale)"""
    action_knots: int = 5
    """hat knots per action dimension over [-1, 1] (action lengthscale 2 / (M - 1))"""
    prior_scale: float = 0.5
    """beta = prior_scale * (r_max - r_min) / (1 - gamma)"""
    block_cg: bool = False
    """warm-start FP64 block-preconditioned CG with residual-checked direct fallback"""
    solve_group: int = 5
    """draws assembled and factored together (bounds the FP64 Gram memory to group x d^2)"""
    posterior_chunk: int = 16384
    bootstrap_bf16: bool = False
    """use BF16 on the wide target-critic layers in the bootstrap only"""
    code_dim: int = 16
    sample_belief: bool = True
    """False: every env runs the exploit actor and no posterior is fit (the greedy control)"""

    # actors
    actor_hidden: int = 256
    actor_lr: float = 1e-4
    thompson_lr: float = 1e-4
    actor_batch_size: int = 1024
    actor_updates: int = 256


class ContinuousChain(gym.Env):
    """Deep-exploration probe with a known answer.

    x in [0, 10] starts at 0 and moves by 0.2 a. Every step costs 0.05 a^2 and pays +1 while x >= 9.5.
    Driving right at full speed returns ~50.6; standing still returns 0. Uniform or Gaussian dithering
    random-walks with std ~1 per episode and never reaches the goal, so only directed exploration can.
    """

    metadata = {"render_modes": []}

    def __init__(self):
        self.observation_space = gym.spaces.Box(0.0, 1.0, (2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.x, self.t = 0.0, 0

    def _obs(self):
        return np.array([self.x / 10.0, self.t / 100.0], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x, self.t = 0.0, 0
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action[0], -1.0, 1.0))
        self.x = min(max(self.x + 0.2 * a, 0.0), 10.0)
        self.t += 1
        reward = -0.05 * a * a + (1.0 if self.x >= 9.5 else 0.0)
        return self._obs(), reward, False, False, {}


if "ContinuousChain-v0" not in gym.registry:
    gym.register("ContinuousChain-v0", entry_point=ContinuousChain, max_episode_steps=100)


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


class Encoder(nn.Module):
    """SALE state and state-action encoders (TD7)."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.zs1, self.zs2, self.zs3 = nn.Linear(state_dim, hdim), nn.Linear(hdim, hdim), nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2, self.zsa3 = nn.Linear(hdim, hdim), nn.Linear(hdim, zs_dim)

    def zs(self, state):
        return avg_l1_norm(self.zs3(F.elu(self.zs2(F.elu(self.zs1(state))))))

    def zsa(self, zs, action):
        return self.zsa3(F.elu(self.zsa2(F.elu(self.zsa1(torch.cat([zs, action], 1))))))


class Critic(nn.Module):
    """TD7 twin critic; forward returns (B, 2) values."""

    def __init__(self, state_dim, action_dim, zs_dim, hdim):
        super().__init__()
        self.q01, self.q02 = nn.Linear(state_dim + action_dim, hdim), nn.Linear(state_dim + action_dim, hdim)
        self.q1, self.q4 = nn.Linear(2 * zs_dim + hdim, hdim), nn.Linear(2 * zs_dim + hdim, hdim)
        self.q2, self.q5 = nn.Linear(hdim, hdim), nn.Linear(hdim, hdim)
        self.q3, self.q6 = nn.Linear(hdim, 1), nn.Linear(hdim, 1)

    def forward(self, state, action, zsa, zs):
        sa, emb = torch.cat((state, action), 1), torch.cat((zsa, zs), 1)
        h1 = F.elu(self.q2(F.elu(self.q1(torch.cat((avg_l1_norm(self.q01(sa)), emb), 1)))))
        h2 = F.elu(self.q5(F.elu(self.q4(torch.cat((avg_l1_norm(self.q02(sa)), emb), 1)))))
        return torch.cat((self.q3(h1), self.q6(h2)), 1)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, outputs))


class ExploitActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, hidden, action_dim)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


class ThompsonActor(nn.Module):
    """a(s, z) = tanh(net([s, z])), z the code of a posterior draw."""

    def __init__(self, obs_dim, code_dim, action_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim + code_dim, hidden, action_dim)

    def forward(self, obs, code):
        return torch.tanh(self.net(torch.cat([obs, code], -1)))


class Features(nn.Module):
    """psi(s, a) = onehot(cell(s)) (x) hats(a); stored as (cell index, (B,) hats) with B = A * M."""

    def __init__(self, obs_dim, action_dim, planes, knots):
        super().__init__()
        self.cells, self.block = 2 ** planes, action_dim * knots
        self.register_buffer("planes", torch.randn(obs_dim, planes))
        self.register_buffer("powers", 2 ** torch.arange(planes))
        self.register_buffer("knots", torch.linspace(-1.0, 1.0, knots))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_scale", torch.ones(obs_dim))
        self.spacing = 2.0 / (knots - 1)
        self.scale = 1.0 / math.sqrt(action_dim * 2.0 / 3.0)  # E_uniform |hats|^2 = A * 2/3 -> prior std beta

    def cell(self, raw_obs):
        bits = (((raw_obs - self.obs_mean) / self.obs_scale) @ self.planes) > 0
        return (bits.long() * self.powers).sum(-1)

    def hats(self, action):
        return (1.0 - (action[..., None] - self.knots).abs() / self.spacing).relu().flatten(-2) * self.scale

    def sparse_hats(self, action):
        """The <= 2 live knots per joint: (..., 2A) indices into the block and values, equal to ``hats``."""
        knots = self.knots.numel()
        position = ((action + 1.0) / self.spacing).clamp(0.0, knots - 1.0)
        low = position.floor().clamp(max=knots - 2)
        local = torch.stack([low, low + 1], -1).long()
        # evaluated exactly as ``hats`` does, so sparse and dense bases agree bit for bit
        value = (1.0 - (action[..., None] - self.knots[local]).abs() / self.spacing).relu() * self.scale
        index = torch.arange(action.shape[-1], device=action.device)[:, None] * knots + local
        return index.flatten(-2), value.flatten(-2)

    @torch.no_grad()
    def start(self, raw_obs):
        self.obs_mean.copy_(raw_obs.mean(0))
        self.obs_scale.copy_(raw_obs.std(0) + 1e-6)


class Agent(nn.Module):
    def __init__(self, obs_dim, action_dim, args):
        super().__init__()
        self.exploit = ExploitActor(obs_dim, action_dim, args.actor_hidden)
        self.thompson = ThompsonActor(obs_dim, args.code_dim, action_dim, args.actor_hidden)
        self.critic = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.features = Features(obs_dim, action_dim, args.hash_planes, args.action_knots)
        # TD7 staging: critic inputs come from fixed_encoder, targets from the *_target copies.
        self.critic_target = Critic(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        self.fixed_encoder_target = Encoder(obs_dim, action_dim, args.zs_dim, args.hidden_dim)
        for module in (self.critic_target, self.fixed_encoder, self.fixed_encoder_target):
            module.requires_grad_(False)
        self.refresh_targets()

    def q_values(self, obs, action, target=False):
        encoder = self.fixed_encoder_target if target else self.fixed_encoder
        zs = encoder.zs(obs)
        return (self.critic_target if target else self.critic)(obs, action, encoder.zsa(zs, action), zs)

    @torch.no_grad()
    def refresh_targets(self):
        for destination, source in ((self.critic_target, self.critic),
                                    (self.fixed_encoder_target, self.fixed_encoder),
                                    (self.fixed_encoder, self.encoder)):
            torch._foreach_copy_(list(destination.parameters()), list(source.parameters()))


def epistemic(weights, cell, hats):
    """psi^T w_k for every draw: weights (K, C, B), cell (n,), hats (n, B) or (K, n, B) -> (K, n)."""
    return (weights[:, cell] * hats).sum(-1)


def critic_loss(agent, obs, action, next_obs, reward, discount):
    """The mean critic: TD7 twin on its own exploit targets."""
    with torch.no_grad():
        next_zs = agent.encoder.zs(next_obs)
        target = reward + discount * agent.q_values(next_obs, agent.exploit(next_obs), target=True).min(1).values
    encoder_loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(obs), action), next_zs)
    q = agent.q_values(obs, action)
    return encoder_loss, (q - target[:, None]).square().mean(), q.detach().mean(), \
        (target - q.detach().mean(1)).square().mean()


def actor_loss(agent, obs, thompson_obs, raw_cell, sample, codes, weights):
    """Exploit rows ascend the target twin mean (TD7); Thompson rows ascend Q_k = twin min + psi^T w_k.

    The two actors share no parameters, so each loss only reaches its own network."""
    exploit = agent.exploit(obs)
    action = agent.thompson(thompson_obs, codes[sample])
    twin = agent.q_values(torch.cat((obs, thompson_obs)), torch.cat((exploit, action)), target=True)
    exploit_q = twin[:obs.shape[0]].mean(1)
    base = twin[obs.shape[0]:].min(1).values
    epi = (weights[sample, raw_cell] * agent.features.hats(action)).sum(-1)
    return -exploit_q.mean() - (base + epi).mean(), exploit_q.mean(), (base + epi).mean(), epi.std()


def shared_linear(layer, fixed, varying):
    """Apply a linear map to [fixed, varying] without tiling fixed across draws."""
    split = fixed.shape[-1]
    return F.linear(fixed, layer.weight[:, :split], layer.bias) + F.linear(varying, layer.weight[:, split:])


def bootstrap_chunk(agent, next_obs, codes, *, bf16=False):
    """Return (K, N, A) actions and (K, N) target minima. Only the state axis is shared."""
    encoder, critic = agent.fixed_encoder_target, agent.critic_target
    net = agent.thompson.net
    # [N, H] + [K, 1, H] broadcasts before the first nonlinearity.
    hidden = F.silu(shared_linear(net[0], next_obs, codes[:, None, :]))
    action = torch.tanh(net[4](F.silu(net[2](hidden))))
    zs = encoder.zs(next_obs)
    h = F.elu(shared_linear(encoder.zsa1, zs, action))
    with torch.autocast("cuda", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False):
        zsa = encoder.zsa3(F.elu(encoder.zsa2(h)))

    def branch(first, wide, second, head):
        sa = avg_l1_norm(shared_linear(first, next_obs, action))
        # The critic consumes [normalized sa, zsa, zs]. Only the final
        # columns are constant across all K draws of the next action.
        split = wide.in_features - zs.shape[-1]
        state = F.linear(zs, wide.weight[:, split:], wide.bias)
        with torch.autocast("cuda", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False):
            inputs = torch.cat((sa.to(zsa.dtype), zsa), dim=-1)
            varying = F.linear(inputs, wide.weight[:, :split])
            hidden = F.elu(second(F.elu(varying + state)))
        return head(hidden.float()).squeeze(-1)

    left = branch(critic.q01, critic.q1, critic.q2, critic.q3)
    right = branch(critic.q02, critic.q4, critic.q5, critic.q6)
    return action, torch.minimum(left, right)


def residual_design(features, cell, action, next_cell, next_action, discount):
    """Sparse rows of D_k = psi(s, a) - discount psi(s', a_k(s')): (K, n, 4A) global indices, FP64 values.

    cell/action/discount (n,) and (n, A) are shared; next_action (K, n, A) is each draw's own."""
    block, samples = features.block, next_action.shape[0]
    index, value = features.sparse_hats(action)
    next_index, next_value = features.sparse_hats(next_action)
    index = (cell[:, None] * block + index).expand(samples, -1, -1)
    next_index = next_cell[:, None] * block + next_index
    return (torch.cat([index, next_index], -1),
            torch.cat([value.double().expand(samples, -1, -1), -discount.double()[:, None] * next_value.double()], -1))


@torch.no_grad()
def fit_draws(agent, bootstrap, window, cell, next_cell, prior, sigma, lam, group, chunk, codes, diagnose=False,
              stats=None, initial=None):
    """The exact per-draw posterior (see header). ``window`` holds obs, action, next_obs, reward, discount,
    noise (n, K); prior (K, C, B) is w0. Each draw's active block is factored by the shared checked FP64
    solver (one Cholesky per draw, true-residual check, refinement, retry on ROCm's sporadic potrf faults;
    the ridge is never inflated); inactive columns keep w0 exactly. Returns (K, C, B) FP32 weights and draw
    0's constrained count d_active - l tr((G + l I)^-1) when ``diagnose``; solver counts go to ``stats``."""
    if group < 1 or chunk < 1:
        raise ValueError("solve_group and posterior_chunk must be positive")
    stats = SolveStats() if stats is None else stats
    samples, cells, block = prior.shape
    n, dim = cell.shape[0], cells * block
    q_base = torch.empty(n, device=cell.device)
    next_action = torch.empty(samples, n, window["action"].shape[1], device=cell.device)
    q_next = torch.empty(samples, n, device=cell.device)
    for start in range(0, n, chunk):
        part = slice(start, start + chunk)
        q_base[part] = agent.q_values(window["obs"][part], window["action"][part], target=True).min(1).values
        next_action[:, part], q_next[:, part] = bootstrap(agent, window["next_obs"][part], codes)
    weights, constrained = torch.empty_like(prior), 0.0
    for first in range(0, samples, group):
        draws = slice(first, min(first + group, samples))
        index, value = residual_design(agent.features, cell, window["action"], next_cell, next_action[draws],
                                       window["discount"])
        y = (window["reward"] + sigma * window["noise"][:, draws].T + window["discount"] * q_next[draws]
             - q_base)
        gram, rhs = assemble(index, value, y, dim)
        if initial is None:
            fitted, count = solve_draws(gram, rhs, prior[draws].flatten(1), lam, diagnose and first == 0, stats=stats)
        else:
            fitted, count = solve_cg_checked(
                gram, rhs, prior[draws].flatten(1), lam, cell, next_cell, block, initial[draws].flatten(1),
                diagnose and first == 0, stats=stats)
        del gram, rhs
        weights[draws] = fitted.view(-1, cells, block).float()
        constrained = count if first == 0 else constrained
    return weights, constrained


class TrackingObsNorm(PooledObsNorm):
    """Pooled normalization that also keeps the raw current observations."""

    def __init__(self, num_envs, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


def raw_transition_observations(raw_next, terminations, truncations, infos):
    """Replace autoreset states with the final states that generated each reward."""
    done = np.logical_or(terminations, truncations)
    if not done.any():
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals = infos["final_observation"]
    for index in np.flatnonzero(done):
        transition[index] = finals[index]
    return transition


def main():
    args = tyro.cli(Args)
    assert torch.cuda.is_available(), "CUDA is required"
    assert args.critic_updates % args.target_refresh == 0, "actor and refit read targets refreshed at the end"
    configure_runtime()
    if torch.version.hip:
        # PyTorch uses the "cusolver" preference for hipSOLVER on ROCm.
        torch.backends.cuda.preferred_linalg_library("cusolver")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                    "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))

    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    envs = make_mujoco_vector_env(args.env_id, args.num_envs, backend=backend,
                                  num_threads=min(args.env_threads, args.num_envs))
    resources.callback(envs.close)
    obs_shape = envs.single_observation_space.shape
    obs_dim, action_dim = int(np.prod(obs_shape)), int(np.prod(envs.single_action_space.shape))
    action_high = float(envs.single_action_space.high[0])
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    batch = args.num_envs * args.num_steps
    num_iterations = (args.total_timesteps - horizon * args.num_envs) // batch
    samples = args.num_envs - 1

    agent = Agent(obs_dim, action_dim, args).to(device)
    cells, block = agent.features.cells, agent.features.block
    feature_dim = cells * block
    adam = dict(fused=True)
    encoder_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, **adam)
    critic_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, **adam)
    exploit_optimizer = torch.optim.Adam(agent.exploit.parameters(), lr=args.actor_lr, **adam)
    thompson_optimizer = torch.optim.Adam(agent.thompson.parameters(), lr=args.thompson_lr, **adam)

    f32 = dict(device=device, dtype=torch.float32)
    rows = args.window * batch  # slot j holds rows [j * batch, (j + 1) * batch)
    data = {name: torch.zeros(rows, width, **f32) for name, width in (
        ("obs", obs_dim), ("next_obs", obs_dim), ("raw_obs", obs_dim), ("raw_next", obs_dim),
        ("action", action_dim), ("noise", samples))}
    data.update(reward=torch.zeros(rows, **f32), discount=torch.zeros(rows, **f32))
    slots = {name: tensor.view(args.window, batch, *tensor.shape[1:]) for name, tensor in data.items()}
    cell = torch.zeros(rows, dtype=torch.long, device=device)
    next_cell = torch.zeros(rows, dtype=torch.long, device=device)
    data["noise"].normal_()  # c_{i,k}
    filled_rows = torch.zeros((), **f32)
    # posterior state read by the captured actor step
    weights = torch.zeros(samples, cells, block, **f32)
    constrained = float("nan")
    codes = torch.zeros(samples, args.code_dim, **f32)
    draw_rng = np.random.default_rng(args.seed + 101)
    projection = draw_rng.standard_normal((args.code_dim, feature_dim)).astype(np.float32) / math.sqrt(feature_dim)
    prior_host = draw_rng.standard_normal((samples, feature_dim)).astype(np.float32)  # w0_k / beta
    codes_host = prior_host @ projection.T
    fresh = np.ones(samples, dtype=bool)  # draws whose (c_k, w0_k) changed since the last refit
    # encoder, critic loss, q, td | exploit q, thompson q, epi std, actor loss
    metrics = torch.zeros(8, **f32)

    maybe_compile = ((lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
                     if args.compile else (lambda fn: fn))
    compiled_critic_loss = maybe_compile(critic_loss)

    def bootstrap(model, obs, codes):
        return bootstrap_chunk(model, obs, codes, bf16=args.bootstrap_bf16)

    compiled_bootstrap = maybe_compile(bootstrap)

    def critic_step():
        index = (torch.rand(args.critic_batch_size, device=device) * filled_rows).long()
        encoder_optimizer.zero_grad(set_to_none=False)
        critic_optimizer.zero_grad(set_to_none=False)
        encoder_loss, loss, q, td = compiled_critic_loss(
            agent, data["obs"][index], data["action"][index], data["next_obs"][index], data["reward"][index],
            data["discount"][index])
        (encoder_loss + loss).backward()
        encoder_optimizer.step()
        critic_optimizer.step()
        with torch.no_grad():
            metrics[:4].add_(torch.stack([encoder_loss.detach(), loss.detach(), q, td]))

    def actor_step():
        index = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        other = (torch.rand(args.actor_batch_size, device=device) * filled_rows).long()
        sample = torch.randint(0, samples, (args.actor_batch_size,), device=device)
        exploit_optimizer.zero_grad(set_to_none=False)
        thompson_optimizer.zero_grad(set_to_none=False)
        loss, exploit_q, thompson_q, epi_std = actor_loss(
            agent, data["obs"][index], data["obs"][other], cell[other], sample, codes, weights)
        loss.backward(inputs=list(agent.exploit.parameters()) + list(agent.thompson.parameters()))
        exploit_optimizer.step()
        thompson_optimizer.step()
        with torch.no_grad():
            metrics[4:].add_(torch.stack([exploit_q.detach(), thompson_q.detach(), epi_std.detach(), loss.detach()]))

    replay_window = ReplayWindow()
    critic_graph, actor_graph = capture_steps(
        [critic_step, actor_step],
        optimizers=[encoder_optimizer, critic_optimizer, exploit_optimizer, thompson_optimizer],
        state_tensors=[metrics])

    @torch.no_grad()
    def refit(filled, slot, beta, sigma, diagnose):
        """The exact per-draw posterior over the whole re-expressed window (see header)."""
        nonlocal constrained
        n = filled * batch
        prior = beta * torch.as_tensor(prior_host, device=device).view(samples, cells, block)
        codes.copy_(torch.as_tensor(codes_host, device=device))
        for k in np.flatnonzero(fresh):
            data["noise"][:, k].normal_()  # a new draw's perturbation of every window target
        initial = None
        if args.block_cg:
            # Continuing draws keep their previous solution. A new identity
            # starts at the corresponding fresh prior, never the previous draw.
            mask = torch.as_tensor(fresh.copy(), device=device)
            initial = torch.where(mask[:, None, None], prior, weights)
        fresh[:] = False
        lam = max(sigma * sigma, 1e-12) / (beta * beta)  # the prior precision (in units of the noise)
        stats = SolveStats()
        fitted, count = fit_draws(agent, compiled_bootstrap, {name: data[name][:n] for name in data}, cell[:n],
                                  next_cell[:n], prior, sigma, lam, args.solve_group, args.posterior_chunk, codes,
                                  diagnose, stats, initial)
        weights.copy_(fitted)
        if diagnose:
            constrained = count
        # spread of Q_k - Q across draws on the newest rollout: exploit action vs uniform random actions
        part = slice(slot * batch, slot * batch + 4096)
        obs, newest = data["obs"][part], cell[part]
        exploit = agent.exploit(obs)
        on = epistemic(weights, newest, agent.features.hats(exploit)).std(0).mean()
        off = epistemic(weights, newest, agent.features.hats(torch.rand_like(exploit) * 2 - 1)).std(0).mean()
        return {"belief/spread_on_policy": float(on), "belief/spread_random_action": float(off),
                "belief/spread_on_over_beta": float(on) / beta, "belief/spread_random_over_beta": float(off) / beta,
                "belief/constrained_dims": constrained, **stats.scalars(), "belief/feature_dim": float(feature_dim),
                "belief/weight_norm": float(weights.flatten(1).norm(dim=1).mean()),
                "belief/weight_norm_over_prior": float(weights.flatten(1).norm(dim=1).mean())
                / (beta * math.sqrt(feature_dim))}

    exploit_host = make_host_mirror(agent.exploit.net, args.num_envs)
    thompson_host = make_host_mirror(agent.thompson.net, samples)
    joint = np.zeros((samples, obs_dim + args.code_dim), dtype=np.float32)
    reward_low, reward_high = math.inf, -math.inf
    sigma = 0.0

    @torch.no_grad()
    def reexpress(order, mean, scale):
        for k in order:
            slots["obs"][k].copy_(((slots["raw_obs"][k] - mean) / scale).clamp(-10.0, 10.0))
            slots["next_obs"][k].copy_(((slots["raw_next"][k] - mean) / scale).clamp(-10.0, 10.0))

    def act(observations):
        action = np.tanh(exploit_host(observations))
        if args.sample_belief:
            joint[:, :obs_dim] = observations[1:]
            joint[:, obs_dim:] = codes_host
            action[1:] = np.tanh(thompson_host(joint))
        if not np.isfinite(action).all():
            raise FloatingPointError("actor produced nonfinite actions")
        return action.astype(np.float32)

    def redraw(done):
        """A Thompson env whose episode ended takes a fresh draw now (code from its prior draw)."""
        for k in np.flatnonzero(done[1:]):
            prior_host[k] = draw_rng.standard_normal(feature_dim)
            codes_host[k] = projection @ prior_host[k]
            fresh[k] = True

    transfer = RolloutTransfer(args.num_steps, args.num_envs, obs_shape, device,
                               fields={"raw_obs": obs_shape, "raw_next": obs_shape, "action": (action_dim,)})
    resources.callback(transfer.close)
    obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
    timer = PhaseTimer()
    start_time = time.perf_counter()
    suppress = np.zeros(args.num_envs, dtype=bool)
    try:
        exploit_host.refresh()
        thompson_host.refresh()
        if horizon:
            warm = run_phase_warmup(envs, obs_norm=obs_norm, act_fn=lambda obs: act(obs) * action_high,
                                    horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                                    seed=args.seed)
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            next_obs_np, global_step = obs_norm.normalize(envs.reset(seed=args.seed)[0]), 0
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, num_iterations + 1):
            exploit_host.refresh()
            thompson_host.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_obs = obs_norm.raw.copy()
                    action = act(next_obs_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_reward, terminated, truncated, infos = envs.step(action * action_high)
                with timer.span("rollout", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    next_obs_np, _ = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(step, raw_reward, terminated, truncated,
                                  raw_obs=raw_obs, raw_next=raw_transition, action=action)
                    redraw(np.logical_or(terminated, truncated))
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        writer.add_scalar("charts/exploit_return" if index == 0 else "charts/thompson_return",
                                          float(info["episode"]["r"]), global_step)

            with timer.span("data"), torch.no_grad():
                rollout = transfer.upload()
                mean = torch.as_tensor(obs_norm.means[0], **f32)
                scale = torch.as_tensor(np.sqrt(obs_norm.variances[0] + 1e-8), **f32)
                raw_o = rollout.fields["raw_obs"].flatten(0, 1)
                slot = (iteration - 1) % args.window
                part = slice(slot * batch, (slot + 1) * batch)
                slots["raw_obs"][slot].copy_(raw_o)
                slots["raw_next"][slot].copy_(rollout.fields["raw_next"].flatten(0, 1))
                slots["action"][slot].copy_(rollout.fields["action"].flatten(0, 1))
                slots["reward"][slot].copy_(rollout.rewards.flatten())
                slots["discount"][slot].copy_(args.gamma * (1.0 - rollout.terminations.flatten()))
                slots["noise"][slot].normal_()
                if iteration == 1:
                    agent.features.start(raw_o)
                cell[part] = agent.features.cell(slots["raw_obs"][slot])
                next_cell[part] = agent.features.cell(slots["raw_next"][slot])
                filled = min(iteration, args.window)
                filled_rows.fill_(filled * batch)
                order = [(slot - filled + 1 + k) % args.window for k in range(filled)]  # newest last
                reexpress(order, mean, scale)
                low, high = torch.aminmax(slots["reward"][slot])
                reward_low, reward_high = min(reward_low, float(low)), max(reward_high, float(high))
                beta = args.prior_scale * (reward_high - reward_low) / (1.0 - args.gamma)
                # behavior divergence: the actions each env took vs today's exploit action at the same states
                exploit = agent.exploit(slots["obs"][slot])
                divergence = (slots["action"][slot] - exploit).abs().mean(1).view(args.num_steps, args.num_envs).mean(0)
                divergence = divergence.tolist()

            with timer.span("critic"):
                metrics.zero_()
                for update in range(1, args.critic_updates + 1):
                    replay_window.replay(critic_graph)
                    if update % args.target_refresh == 0:
                        agent.refresh_targets()
                values = metrics[:4].tolist()
                sigma = math.sqrt(values[3] / args.critic_updates)  # the mean critic's TD residual scale

            belief = {}
            if args.sample_belief:
                with timer.span("posterior"):
                    belief = refit(filled, slot, beta, sigma, iteration % 10 == 1)

            with timer.span("actors"):
                for _ in range(args.actor_updates):
                    replay_window.replay(actor_graph)
                values += metrics[4:].tolist()

            critic_n, actor_n = args.critic_updates, args.actor_updates
            scalars = {
                "losses/encoder_loss": values[0] / critic_n, "losses/critic_loss": values[1] / critic_n,
                "losses/q_values": values[2] / critic_n, "belief/td_rms": sigma,
                "losses/actor_q": values[4] / actor_n, "losses/thompson_q": values[5] / actor_n,
                "belief/actor_epi_std": values[6] / actor_n, "losses/actor_loss": values[7] / actor_n,
                "belief/beta": beta,
                "belief/behavior_divergence": float(np.mean(divergence[1:])),
                "belief/behavior_divergence_max": float(np.max(divergence[1:])),
                "belief/exploit_divergence": divergence[0], **belief,
            }
            for name, value in scalars.items():
                writer.add_scalar(name, value, global_step)
            elapsed = time.perf_counter() - interval_start
            writer.add_scalar("charts/SPS", int((global_step - interval_step) / elapsed), global_step)
            totals = {name: stats["total_s"] for name, stats in timer.summary().items()}
            totals["update"] = totals["critic"] + totals["actors"]
            for name, seconds in totals.items():
                writer.add_scalar(f"time/{name}_s", seconds, global_step)
            timer.reset()
            interval_start, interval_step = time.perf_counter(), global_step
            if iteration % 10 == 0 or iteration == 1:
                print(f"iter={iteration} step={global_step} sps={int((global_step) / (time.perf_counter() - start_time))} "
                      + " ".join(f"{k.split('/')[-1]}={v:.4g}" for k, v in scalars.items()), flush=True)
    finally:
        resources.close()


if __name__ == "__main__":
    main()
