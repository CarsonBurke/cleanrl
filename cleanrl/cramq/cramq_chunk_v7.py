# CRAM-Q CHUNK v7 — off-policy chunk-Q energy acted on by Gibbs search (no actor).
#
# Cells are an H-step action chunk (H x d cells, 64 bins each). The critic is a pairwise energy
# over cells, Q(s, A) = V + sum_c U_c phi(a_c) + sum_banded psi^T W psi (cleanrl/shared/cram_q.py),
# trained on replayed executed chunks with the exact H-step return
#     y = sum_k gamma^k r_{t+k} + gamma^H Vbar(s_{t+H}),
# which needs no importance weights because Q conditions on every executed action. Vbar is the
# mean-field free energy of the target energy (a lower bound on tau log Z: the soft value of the
# Gibbs policy). Acting is receding-horizon test-time search: a persistent chain per env is shifted
# one step, swept K times by exact chromatic Gibbs at temperature tau, and its first step executed.
# Evaluation spends more inference (M chains, more sweeps, lower tau, best by energy).
# Optional CRAM pseudolikelihood on data chunks (cell-local CQL). tau is dual-tuned so the per-cell
# conditional entropy matches a target. SALE encoder and LAP replay follow TD7.
# Hypothesis: a search-able, exactly-trained chunk energy turns test-time compute into return,
# like reasoning in LLMs, where a one-shot actor leaves search gain on the table.
import json
import math
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.cram_q import ChunkEnergy
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """save the critic and encoder into `runs/{run_name}` (needed for offline scaling studies)"""
    compile: bool = True
    """compile the losses with Inductor before capturing the train-step graphs"""

    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_starts: int = 25000
    """timesteps of uniform random-bin exploration before training starts"""
    eval_freq: int = 25000
    """evaluate every N env steps"""
    eval_eps: int = 10
    """number of evaluation episodes (one batched lockstep rollout)"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    batch_size: int = 256
    """the batch size (chunks) sampled from replay"""
    gamma: float = 0.99
    """the discount factor gamma"""
    target_update_rate: int = 250
    """hard-update the target networks and fixed encoders every N training steps"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority (and Huber loss threshold)"""
    zs_dim: int = 256
    """dimensionality of the SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    encoder_lr: float = 3e-4
    """the learning rate of the encoder optimizer"""
    critic_lr: float = 3e-4
    """the learning rate of the critic optimizer"""

    # chunk energy
    horizon: int = 4
    """chunk length H (H=1 is the per-step energy ablation)"""
    bins: int = 64
    """grid values per action cell"""
    mean_field_iters: int = 3
    """coordinate-ascent mean-field sweeps for the soft value of the target energy"""
    pl_coef: float = 0.0
    """weight of the CRAM pseudolikelihood (cell-local conservative) term on data chunks"""
    target_std: float = 0.1
    """per-cell conditional entropy target, as the std of an equal-entropy Gaussian in action units"""
    tau_lr: float = 3e-3
    """learning rate of log tau (dual ascent on the conditional-entropy constraint)"""
    initial_tau: float = 0.1
    """initial temperature, in reward units (the action head starts at zero, so fields start flat)"""

    # search
    sweeps: int = 2
    """Gibbs sweeps per env step while training (warm-started, shifted chain)"""
    cold_sweeps: int = 8
    """sweeps from a random chain at the first step of an episode"""
    eval_chains: int = 4
    """parallel chains per env at evaluation; the lowest-energy chain acts"""
    eval_sweeps: int = 4
    """Gibbs sweeps per env step at evaluation"""
    eval_tau_scale: float = 0.25
    """evaluation temperature as a fraction of tau (0 = greedy coordinate ascent)"""
    scaling_eval: bool = True
    """after training, evaluate a grid of sweeps x chains x temperatures (test-time scaling curve)"""


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    return torch.where(td_loss < min_priority, 0.5 * td_loss.pow(2), min_priority * td_loss).sum(1).mean()


class Encoder(nn.Module):
    """TD7's SALE encoder; zsa is only used by its own dynamics loss (Q must stay pairwise in A)."""

    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state):
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        return avg_l1_norm(self.zs3(zs))

    def zsa(self, zs, action):
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        return self.zsa3(zsa)


class EnsembleLinear(nn.Module):
    """``members`` independent nn.Linear layers applied to (members, batch, in) as one baddbmm."""

    def __init__(self, members, in_features, out_features):
        super().__init__()
        bound = in_features**-0.5
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class ChunkCritic(nn.Module):
    """Twin state-only networks emitting the chunk-energy coefficients (members, N, head_size)."""

    def __init__(self, state_dim, head_size, zs_dim=256, hdim=256, members=2):
        super().__init__()
        self.members = members
        self.l0 = EnsembleLinear(members, state_dim, hdim)
        self.l1 = EnsembleLinear(members, zs_dim + hdim, hdim)
        self.l2 = EnsembleLinear(members, hdim, hdim)
        self.l3 = EnsembleLinear(members, hdim, head_size)

    def forward(self, state, zs):
        x = state.expand(self.members, -1, -1)
        h = avg_l1_norm(self.l0(x))
        h = torch.cat([h, zs.expand(self.members, -1, -1)], -1)
        h = F.elu(self.l1(h))
        h = F.elu(self.l2(h))
        return self.l3(h)


class CramQAgent:
    def __init__(self, state_dim, action_dim, max_episode_steps, args: Args, device):
        self.args, self.device = args, device
        self.state_dim, self.action_dim = state_dim, action_dim
        self.energy = ChunkEnergy(args.horizon, action_dim, args.bins, device)
        adam = dict(fused=True)

        def critic():
            return ChunkCritic(state_dim, self.energy.head_size, args.zs_dim, args.hidden_dim).to(device)

        def encoder():
            return Encoder(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)

        self.critic, self.critic_target = critic(), critic()
        with torch.no_grad():  # action coefficients start at zero: Q = V(s) and flat conditionals
            self.critic.l3.weight[..., 1:].zero_()
            self.critic.l3.bias[..., 1:].zero_()
        self.encoder, self.fixed_encoder, self.fixed_encoder_target = encoder(), encoder(), encoder()
        for target, source in ((self.critic_target, self.critic), (self.fixed_encoder, self.encoder), (self.fixed_encoder_target, self.encoder)):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, **adam)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, **adam)
        self._hard_updates = [
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]
        # Entropy of a Gaussian with std target_std, discretised at bin width 2 / bins.
        target_entropy = math.log(args.target_std * math.sqrt(2 * math.pi * math.e) * args.bins / 2)
        self.target_entropy = min(target_entropy, self.energy.max_entropy - 0.1)
        self.log_tau = torch.full((), math.log(args.initial_tau), device=device, requires_grad=True)
        self.tau_optimizer = torch.optim.Adam([self.log_tau], lr=args.tau_lr, **adam)

        # Replay rows; `remaining` counts the rows left in the episode, this one included. A chunk
        # starting here is sampleable if it fits (remaining >= H) or the episode terminated: a short
        # terminal chunk repeats its last row's cells with zero reward and no bootstrap.
        s, d = state_dim, action_dim
        self._fields, offset = {}, 0
        for name, width in (("state", s), ("bins", d), ("next_state", s), ("reward", 1), ("not_done", 1), ("remaining", 1)):
            self._fields[name] = slice(offset, offset + width)
            offset += width
        self.row_dim = offset
        self.storage = torch.zeros(args.buffer_size, self.row_dim, device=device)
        self.priority = torch.zeros(args.buffer_size, device=device)  # zero == never sampled
        self.last = torch.zeros(1, dtype=torch.long, device=device)
        self.ptr, self.size = 0, 0
        self.staging = torch.zeros(max_episode_steps, self.row_dim, pin_memory=True)
        self.staging_np = self.staging.numpy()
        self.staged = 0
        self.chunk_offsets = torch.arange(args.horizon, device=device)
        self.discounts = args.gamma ** torch.arange(args.horizon, device=device, dtype=torch.float32)

        f32 = dict(device=device, dtype=torch.float32)
        self.max_priority = torch.ones((), **f32)
        self.running_max = torch.full((), -1e8, **f32)
        self.running_min = torch.full((), 1e8, **f32)
        self.max_target = torch.zeros((), **f32)
        self.min_target = torch.zeros((), **f32)
        self.metric_names = [
            "encoder_loss", "critic_loss", "td_loss", "pl_loss", "q_values", "soft_value",
            "mf_entropy", "data_conditional_entropy", "data_logit_gap", "field_spread",
        ]
        self.metrics = torch.zeros(len(self.metric_names), **f32)

        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._encoder_loss = maybe_compile(self._encoder_loss_fn)
        self._critic_loss = maybe_compile(self._critic_loss_fn)
        self.graph = capture_steps(
            [self._step],
            optimizers=[self.encoder_optimizer, self.critic_optimizer, self.tau_optimizer],
            state_tensors=[self.priority, self.max_priority, self.running_max, self.running_min, self.metrics],
        )[0]
        self.training_steps = 0

    # ---- replay -------------------------------------------------------------------------------
    def stage(self, **values):
        row = self.staging_np[self.staged]
        for name, value in values.items():
            row[self._fields[name]] = value
        self.staged += 1

    def flush(self):
        """Upload the staged episode; chunk starts that fit in the episode get LAP's max priority."""
        n = self.staged
        self.staging_np[:n, self._fields["remaining"]] = np.arange(n, 0, -1, dtype=np.float32)[:, None]
        index = (self.ptr + torch.arange(n, device=self.device)) % self.args.buffer_size
        rows = self.staging[:n].to(self.device)
        self.storage.index_copy_(0, index, rows)
        terminated = self.staging_np[n - 1, self._fields["not_done"]][0] == 0.0
        valid = rows[:, self._fields["remaining"]].squeeze(1) >= (1 if terminated else self.args.horizon)
        self.priority.index_put_((index,), torch.where(valid, self.max_priority, 0.0))
        self.ptr = (self.ptr + n) % self.args.buffer_size
        self.size = min(self.size + n, self.args.buffer_size)
        self.last.fill_(self.size - 1)
        self.staged = 0

    # ---- losses -------------------------------------------------------------------------------
    def coefficients(self, out):
        """(members, N, head) -> V, U, W, J flattened over members."""
        value, unary, pair = self.energy.split(out.flatten(0, 1))
        return value, unary, pair, self.energy.coupling(pair)

    def _encoder_loss_fn(self, rows):
        f = self._fields
        rows = rows.flatten(0, 1)
        with torch.no_grad():
            next_zs = self.encoder.zs(rows[:, f["next_state"]])
        action = self.energy.centers[rows[:, f["bins"]].long()]
        pred_zs = self.encoder.zsa(self.encoder.zs(rows[:, f["state"]]), action)
        return F.mse_loss(pred_zs, next_zs)

    def _critic_loss_fn(self, rows, inside, min_target, max_target, log_tau):
        f, args, energy = self._fields, self.args, self.energy
        batch, members = rows.shape[0], self.critic.members
        state = rows[:, 0, f["state"]]
        chunk = rows[:, :, f["bins"]].long().flatten(1)  # (B, C), cell = t * d + j
        reward = rows[:, :, f["reward"]].squeeze(-1) * inside
        last = rows[:, -1]
        tau = log_tau.detach().exp()
        inv_tau = (1 / tau).expand(members * batch)
        with torch.no_grad():
            next_state = last[:, f["next_state"]]
            value, unary, pair, coupling = self.coefficients(self.critic_target(next_state, self.fixed_encoder_target.zs(next_state)))
            soft, marginals = energy.mean_field(value, unary, pair, coupling, inv_tau, args.mean_field_iters)
            soft = soft.view(members, batch).min(0)[0].clamp(min_target, max_target)
            target = (reward * self.discounts).sum(1) + args.gamma**args.horizon * last[:, f["not_done"]].squeeze(1) * soft
            mf_entropy = -(marginals * torch.log(marginals.clamp_min(1e-30))).sum(-1).mean()  # per cell

        value, unary, pair, coupling = self.coefficients(self.critic(state, self.fixed_encoder.zs(state)))
        data = chunk.repeat(members, 1)
        q = energy.q_value(value, unary, pair, data).view(members, batch)
        td = (q - target).abs()
        td_loss = lap_huber(td.T, args.min_priority)

        # CRAM pseudolikelihood of the data chunk, in reward units: sum_c tau*logsumexp(f_c/tau) - f_c(a_c).
        def pseudolikelihood(fields):
            data_field = fields.gather(-1, data.unsqueeze(-1)).squeeze(-1)
            return (tau * torch.logsumexp(fields / tau, -1) - data_field).sum(-1).mean() * members

        if args.pl_coef > 0:
            fields = energy.conditionals(unary, coupling, data)  # (members*B, C, bins)
            pl = pseudolikelihood(fields)
            loss = td_loss + args.pl_coef * pl
        else:
            loss = td_loss
        with torch.no_grad():
            if args.pl_coef <= 0:
                fields = energy.conditionals(unary.detach(), coupling.detach(), data)
                pl = pseudolikelihood(fields)
            mean_fields = fields.view(members, batch, energy.cells, energy.bins).mean(0) / tau
            log_p = torch.log_softmax(mean_fields, -1)
            data_entropy = -(log_p.exp() * log_p).sum(-1).mean()
            data_gap = (mean_fields.max(-1)[0] - mean_fields.gather(-1, chunk.unsqueeze(-1)).squeeze(-1)).mean()
            spread = (fields.max(-1)[0] - fields.min(-1)[0]).mean()
            # The dual constrains the mean-field marginal entropy: the policy whose soft value is the
            # bootstrap, near the chain's operating point rather than at stale data neighbours.
            diagnostics = torch.stack([td_loss, pl, q.mean(), soft.mean(), mf_entropy, data_entropy, data_gap, spread, target.max(), target.min()])
        return loss, td, diagnostics

    # ---- train step ---------------------------------------------------------------------------
    def _step(self):
        args, device = self.args, self.device
        csum = torch.cumsum(self.priority, 0)
        ind = torch.searchsorted(csum, torch.rand(args.batch_size, device=device) * csum.gather(0, self.last), right=True)
        ind = torch.minimum(ind, self.last)
        remaining = self.storage[ind, self._fields["remaining"].start].long()
        offsets = torch.minimum(self.chunk_offsets, remaining[:, None] - 1)
        rows = self.storage[(ind[:, None] + offsets) % args.buffer_size]  # (B, H, row)
        inside = (self.chunk_offsets < remaining[:, None]).float()  # (B, H)

        self.encoder_optimizer.zero_grad(set_to_none=False)
        encoder_loss = self._encoder_loss(rows)
        encoder_loss.backward()
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        critic_loss, td, diagnostics = self._critic_loss(rows, inside, self.min_target, self.max_target, self.log_tau)
        critic_loss.backward(inputs=list(self.critic.parameters()))
        self.critic_optimizer.step()

        # Dual ascent: raise tau while the per-cell mean-field entropy is below target.
        self.tau_optimizer.zero_grad(set_to_none=False)
        tau_loss = self.log_tau * (diagnostics[4] - self.target_entropy)
        tau_loss.backward()
        self.tau_optimizer.step()

        with torch.no_grad():
            torch.maximum(self.running_max, diagnostics[8], out=self.running_max)
            torch.minimum(self.running_min, diagnostics[9], out=self.running_min)
            priority = td.max(0)[0].clamp(min=args.min_priority).pow(args.lap_alpha)
            self.priority[ind] = priority
            torch.maximum(self.max_priority, priority.max(), out=self.max_priority)
            self.metrics[0].copy_(encoder_loss.detach())
            self.metrics[1].copy_(critic_loss.detach())
            self.metrics[2:10].copy_(diagnostics[:8])

    def hard_update(self):
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.max_priority.copy_(self.priority.max())
            self.max_target.copy_(self.running_max)
            self.min_target.copy_(self.running_min)

    def train(self, writer):
        self.training_steps += 1
        self.graph.replay()
        if self.training_steps % self.args.target_update_rate == 0:
            self.hard_update()
        if self.training_steps % 1000 == 0:
            for name, value in zip(self.metric_names, self.metrics.tolist()):
                writer.add_scalar(f"losses/{name}", value, self.training_steps)
            writer.add_scalar("charts/tau", self.log_tau.exp().item(), self.training_steps)
            writer.add_scalar("charts/max_target", self.max_target.item(), self.training_steps)


class GibbsActor:
    """Receding-horizon search for E envs x M chains, captured as one CUDA graph per call.

    Each call: coefficients for the current states, the persistent chain shifted one step (the
    last step duplicated) unless `shift` is off, K chromatic Gibbs sweeps at tau * tau_scale, and the
    first step of the highest-Q chain per env written to `action`."""

    def __init__(self, agent: CramQAgent, envs, chains, sweeps, tau_scale):
        self.agent, self.envs, self.chains, self.sweeps = agent, envs, chains, sweeps
        self.tau_scale = tau_scale
        energy, device = agent.energy, agent.device
        n = envs * chains
        self.obs = torch.zeros(envs, agent.state_dim, device=device)
        self.chain = torch.zeros(n, energy.cells, dtype=torch.long, device=device)
        self.shift = torch.ones((), dtype=torch.bool, device=device)
        self.action = torch.zeros(envs, agent.action_dim, device=device)
        self.action_host = torch.zeros(envs, agent.action_dim, pin_memory=True)
        self.stats = torch.zeros(3, device=device)  # sum of search gain, of best-chain margin, count
        self.uniforms = torch.empty(sweeps, n, energy.cells, energy.bins, device=device)
        self.rows = torch.arange(envs, device=device)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._call()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._call()
        self.stats.zero_()

    @torch.no_grad()
    def _call(self):
        agent, energy, d = self.agent, self.agent.energy, self.agent.action_dim
        out = agent.critic(self.obs, agent.fixed_encoder.zs(self.obs)).mean(0)
        value, unary, pair = energy.split(out.repeat_interleave(self.chains, 0))
        coupling = energy.coupling(pair)
        shifted = torch.cat([self.chain[:, d:], self.chain[:, -d:]], 1)
        start = torch.where(self.shift, shifted, self.chain)
        tau = agent.log_tau.detach().exp() * self.tau_scale
        inv_tau = (1 / tau.clamp_min(1e-6)).expand(start.shape[0])
        energy.gumbel_(self.uniforms.uniform_())
        new = energy.gibbs(unary, coupling, start, inv_tau, self.uniforms, self.sweeps)
        q0 = energy.q_value(value, unary, pair, start)
        q1 = energy.q_value(value, unary, pair, new).view(self.envs, self.chains)
        best = q1.argmax(1)
        self.chain.copy_(new)
        self.action.copy_(energy.centers[new.view(self.envs, self.chains, -1)[self.rows, best, :d]])
        margin = q1.max(1)[0] - q1.mean(1)
        self.stats += torch.stack([(q1.flatten() - q0).mean(), margin.mean(), torch.ones((), device=q0.device)])

    def reset(self):
        """Random chains, then cold_sweeps worth of unshifted calls at the next `act`."""
        self.chain.random_(0, self.agent.energy.bins)
        self._cold = True

    def act(self, obs):
        self.obs.copy_(torch.as_tensor(obs, dtype=torch.float32).view(self.envs, -1), non_blocking=True)
        if getattr(self, "_cold", False):
            self.shift.fill_(False)
            for _ in range(max(1, math.ceil(self.agent.args.cold_sweeps / self.sweeps))):
                self.graph.replay()
            self.shift.fill_(True)
            self._cold = False
        else:
            self.graph.replay()
        self.action_host.copy_(self.action, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.action_host.numpy()

    def read_stats(self):
        gain, margin, count = self.stats.tolist()
        self.stats.zero_()
        return gain / max(count, 1), margin / max(count, 1)


def evaluate(actor: GibbsActor, eval_envs, max_action):
    states = np.stack([env.reset()[0] for env in eval_envs]).astype(np.float32)
    returns = np.zeros(len(eval_envs))
    active = np.ones(len(eval_envs), dtype=bool)
    actor.reset()
    while active.any():
        actions = actor.act(states)
        for i in np.flatnonzero(active):
            state, reward, terminated, truncated, _ = eval_envs[i].step(actions[i] * max_action)
            states[i] = state
            returns[i] += reward
            active[i] = not (terminated or truncated)
    return returns.mean()


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    eval_envs = [gym.make(args.env_id) for _ in range(args.eval_eps)]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"
    state_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    agent = CramQAgent(state_dim, action_dim, env.spec.max_episode_steps, args, device)
    actor = GibbsActor(agent, 1, 1, args.sweeps, 1.0)
    eval_actor = GibbsActor(agent, args.eval_eps, args.eval_chains, args.eval_sweeps, args.eval_tau_scale)
    centers = agent.energy.centers.cpu().numpy()
    timer = PhaseTimer()

    start_time = time.time()
    allow_train = False
    obs, _ = env.reset(seed=args.seed)
    obs = obs.astype(np.float32)
    actor.reset()
    ep_return, ep_length = 0.0, 0
    next_timing_log = 10000
    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                eval_return = evaluate(eval_actor, eval_envs, max_action)
            writer.add_scalar("eval/episodic_return", eval_return, global_step)
            gain, margin = eval_actor.read_stats()
            writer.add_scalar("eval/search_gain", gain, global_step)
            writer.add_scalar("eval/chain_margin", margin, global_step)
            print(f"global_step={global_step}, eval_return={eval_return:.3f}")

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = actor.act(obs)[0]
            else:
                action = centers[rng.integers(0, args.bins, action_dim)]
        bins = ((action + 1) * (args.bins / 2) - 0.5).round()
        with timer.span("env", use_cuda=False):
            next_obs, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = next_obs.astype(np.float32)
        agent.stage(state=obs, bins=bins, next_state=next_obs, reward=reward, not_done=1.0 - float(terminated and not truncated))
        obs = next_obs
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            print(f"global_step={global_step}, episodic_return={ep_return:.3f}")
            writer.add_scalar("charts/episodic_return", ep_return, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            if allow_train:
                gain, margin = actor.read_stats()
                writer.add_scalar("charts/search_gain", gain, global_step)
            with timer.span("update"):
                agent.flush()
                if allow_train:
                    for _ in range(ep_length):
                        agent.train(writer)
            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            obs, _ = env.reset()
            obs = obs.astype(np.float32)
            actor.reset()
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(
            {"critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(), "log_tau": agent.log_tau.detach().cpu(), "args": vars(args)},
            model_path,
        )
        print(f"model saved to {model_path}")

    if args.scaling_eval:
        # Test-time scaling of the frozen final energy: return vs sweeps, chains and temperature.
        results = []
        for tau_scale in (1.0, 0.25, 0.0):
            for chains in (1, 8):
                for sweeps in (1, 4, 16):
                    scaled = GibbsActor(agent, args.eval_eps, chains, sweeps, tau_scale)
                    ret = float(evaluate(scaled, eval_envs, max_action))
                    gain, margin = scaled.read_stats()
                    results.append(dict(tau_scale=tau_scale, chains=chains, sweeps=sweeps, eval_return=ret, search_gain=gain, chain_margin=margin))
                    writer.add_scalar(f"scaling/t{tau_scale}_m{chains}_k{sweeps}", ret, args.total_timesteps)
                    print(f"scaling tau_scale={tau_scale} chains={chains} sweeps={sweeps}: {ret:.1f} (gain {gain:.3f})")
                    del scaled
        with open(f"runs/{run_name}/scaling.json", "w") as fh:
            json.dump(results, fh, indent=1)

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()
