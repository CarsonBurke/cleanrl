# Whole-life TD7, v4. One objective: pay over the life with the learner's own later writes in it. State: (obs, weights with
# their doubt). No act noise; whatever is tried is the actor's own weights climbing that objective.
#
#   doubt   C = (Sum psi psi' / v + prior)^-1 over lived rows, for the critic's last weights w. A lived turn is one equation
#           psi'w = r, psi = phi(s,a) - g phi(s',mu(s')), retargeted to today's actor. v = mean squared miss, times how much
#           the misses of an episode hang together (read off the rows). Prior: the size of w itself.
#   telling i(row) = Sum over the turns s still to come of the expected gain in pay, over lived places, of re-choosing each
#           joint's act then with this row than without it, the other rows to come (same mix as so far, F a turn) known in both:
#           C_s = (C^-1 + s F)^-1, H(m, sqrt(b_s + t_s^2)) - H(m, sqrt(b_s)), t_s = |phi_a' C_s psi| / sqrt(v + psi' C_s psi),
#           b_s = phi_a'(C - C_s)phi_a the news that comes anyway, H the best reply inside the act box, closed form. Exact for a
#           Gaussian last layer with F fixed. How long a row stays of use, and that later rows repeat it, are both in C_s.
#           One s is drawn per place and weighed by its chance, unbiased for the sum.
#   critic of telling, two outputs, both bootstrapped on lived rows: T = i(row) + g T(next), and R = i(row) - b(s,a) + g T(next)
#           with b(s,a) the telling of phi(s,a) - g phi(s,mu(s)), a stand-in with no landing in it. So b + R = T, b carries the
#           pull of the act in closed form and R what the landing and the rows after it add.
# The actor climbs Q + b + R. Hypothesis: from birth, with no noise and hardly any random opening, this closes the gap TD7 has
# without them. --no-later keeps this turn's own telling only; --no-tell is TD7 with neither.
# v1 differentiated i with the landing held, which can reverse its slope, and priced doubt without the box (both Astra's).
# v2 took n uses for every row and let later rows count as if they told something new (sum over C_s is Astra's).
# v3 let the better-told actor climb pay alone, while the actor climbs pay plus telling. Here the re-chosen act climbs the same
# objective: m and K are the slope and bend of Q + b + R at the lived places. Then what is known here is also worth what the
# act it allows will go on to teach, which is how one place opens the next. Doubt is still doubt about Q's weights only.
# Limits: last-layer weights only; the mix of rows to come is held at what it has been; places not yet lived enter only through the rows they bring.
import copy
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


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments (TD7 requires 1, see header)"""
    learning_starts: int = 1000
    """timesteps of uniform-random actions before training starts"""
    use_checkpoints: bool = True
    """train in episode-boundary bursts and evaluate the checkpointed best-worst-case policy"""
    eval_freq: int = 5000
    """evaluate every N env steps"""
    eval_eps: int = 10
    """number of evaluation episodes"""
    buffer_size: int = 1000000
    """the replay memory buffer size"""
    batch_size: int = 256
    """the batch size of sample from the replay memory"""
    gamma: float = 0.99
    """the discount factor gamma"""
    target_update_rate: int = 250
    """hard-update the target networks and fixed encoders every N training steps"""
    exploration_noise: float = 0.0
    """the scale of exploration noise"""
    target_policy_noise: float = 0.2
    """the scale of target policy smoothing noise"""
    noise_clip: float = 0.5
    """noise clip parameter of the Target Policy Smoothing Regularization"""
    policy_freq: int = 2
    """the frequency of training the policy (delayed)"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority (and Huber loss threshold)"""
    max_eps_when_checkpointing: int = 20
    """episodes to assess a policy before checkpointing (after steps_before_checkpointing)"""
    steps_before_checkpointing: int = 750000
    """training steps of early exploration before full-length checkpoint assessment begins"""
    reset_weight: float = 0.9
    """discount applied to best_min_return when switching to full checkpoint assessment"""
    zs_dim: int = 256
    """dimensionality of the SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    tell: bool = True
    """whether what a row teaches counts as pay"""
    later: bool = True
    """whether what later rows teach counts too"""
    doubt_rows: int = 50000
    """rows (whole episodes) read for the doubt at each refresh, scaled up to all lived rows; a budget, not a design choice"""
    price_places: int = 64
    """lived places the price is averaged over in each call, drawn afresh; a budget, not a design choice"""
    encoder_lr: float = 3e-4
    """the learning rate of the encoder optimizer"""
    critic_lr: float = 3e-4
    """the learning rate of the critic optimizer"""
    actor_lr: float = 3e-4
    """the learning rate of the actor optimizer"""


def make_env(env_id, seed, idx, capture_video, run_name):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


def avg_l1_norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber(td_loss, min_priority=1.0):
    return torch.where(td_loss < min_priority, 0.5 * td_loss.pow(2), min_priority * td_loss).sum(1).mean()


class LAPBuffer:
    """LAP replay buffer: priorities live on-device, sampling by inverse-CDF over the priority cumsum."""

    def __init__(self, state_dim, action_dim, device, max_size, batch_size, max_action):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0

        self.device = device
        self.batch_size = batch_size

        self.state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((self.max_size, action_dim), dtype=np.float32)
        self.next_state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.reward = np.zeros((self.max_size, 1), dtype=np.float32)
        self.not_done = np.zeros((self.max_size, 1), dtype=np.float32)

        self.priority = torch.zeros(self.max_size, device=device)
        self.max_priority = 1.0

        self.normalize_actions = float(max_action)

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action / self.normalize_actions
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1.0 - done

        self.priority[self.ptr] = self.max_priority

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self):
        csum = torch.cumsum(self.priority[: self.size], 0)
        val = torch.rand(size=(self.batch_size,), device=self.device) * csum[-1]
        self.ind = torch.searchsorted(csum, val).cpu().data.numpy()

        return (
            torch.tensor(self.state[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.action[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.next_state[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.reward[self.ind], dtype=torch.float, device=self.device),
            torch.tensor(self.not_done[self.ind], dtype=torch.float, device=self.device),
        )

    def update_priority(self, priority):
        self.priority[self.ind] = priority.reshape(-1).detach()
        self.max_priority = max(float(priority.max()), self.max_priority)

    def reset_max_priority(self):
        self.max_priority = float(self.priority[: self.size].max())


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.l0 = nn.Linear(state_dim, hdim)
        self.l1 = nn.Linear(zs_dim + hdim, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)

    def forward(self, state, zs):
        a = avg_l1_norm(self.l0(state))
        a = torch.cat([a, zs], 1)
        a = F.relu(self.l1(a))
        a = F.relu(self.l2(a))
        return torch.tanh(self.l3(a))


class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        # state-action encoder
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state):
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        zs = avg_l1_norm(self.zs3(zs))
        return zs

    def zsa(self, zs, action):
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        self.q01 = nn.Linear(state_dim + action_dim, hdim)
        self.q1 = nn.Linear(2 * zs_dim + hdim, hdim)
        self.q2 = nn.Linear(hdim, hdim)
        self.q3 = nn.Linear(hdim, 1)

        self.q02 = nn.Linear(state_dim + action_dim, hdim)
        self.q4 = nn.Linear(2 * zs_dim + hdim, hdim)
        self.q5 = nn.Linear(hdim, hdim)
        self.q6 = nn.Linear(hdim, 1)

    def last(self, state, action, zsa, zs):
        """what each head's last weights read, a one appended for the level: (2, batch, hdim + 1)"""
        sa, emb = torch.cat([state, action], 1), torch.cat([zsa, zs], 1)
        f1 = F.elu(self.q2(F.elu(self.q1(torch.cat([avg_l1_norm(self.q01(sa)), emb], 1)))))
        f2 = F.elu(self.q5(F.elu(self.q4(torch.cat([avg_l1_norm(self.q02(sa)), emb], 1)))))
        return F.pad(torch.stack([f1, f2]), (0, 1), value=1.0)

    def last_weights(self):
        return torch.stack([torch.cat([q.weight[0], q.bias]) for q in (self.q3, self.q6)])

    def forward(self, state, action, zsa, zs):
        sa = torch.cat([state, action], 1)
        embeddings = torch.cat([zsa, zs], 1)

        q1 = avg_l1_norm(self.q01(sa))
        q1 = torch.cat([q1, embeddings], 1)
        q1 = F.elu(self.q1(q1))
        q1 = F.elu(self.q2(q1))
        q1 = self.q3(q1)

        q2 = avg_l1_norm(self.q02(sa))
        q2 = torch.cat([q2, embeddings], 1)
        q2 = F.elu(self.q4(q2))
        q2 = F.elu(self.q5(q2))
        q2 = self.q6(q2)
        return torch.cat([q1, q2], 1)


def best_reply(m, t, a0, K):
    """E max of g z - K z^2 / 2 over z in [-1 - a0, 1 - a0], g ~ N(m, t^2)"""
    lo, hi = -1 - a0, 1 - a0

    def part(r):  # E max(r + t Z, 0)^2
        x = (r / t.clamp(min=1e-20)).clamp(-1e6, 1e6)
        cdf = 0.5 * torch.erfc(-x / 2**0.5)
        pdf = torch.exp(-0.5 * x.clamp(-1e4, 1e4).pow(2)) / (2 * np.pi) ** 0.5
        return (r.pow(2) + t.pow(2)) * cdf + r * t * pdf

    return lo * m - 0.5 * K * lo.pow(2) + (part(m - K * lo) - part(m - K * hi)) / (2 * K)


class TD7Agent:
    def __init__(self, state_dim, action_dim, max_action, args: Args, device, writer: SummaryWriter):
        self.args = args
        self.device = device
        self.writer = writer

        self.actor = Actor(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=args.actor_lr)
        self.actor_target = copy.deepcopy(self.actor)

        self.critic = Critic(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr)
        self.critic_target = copy.deepcopy(self.critic)

        # what later rows teach
        self.later = Critic(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.later_optimizer = torch.optim.Adam(self.later.parameters(), lr=args.critic_lr)
        self.later_target = copy.deepcopy(self.later)
        self.doubt = None

        self.encoder = Encoder(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr)
        self.fixed_encoder = copy.deepcopy(self.encoder)
        self.fixed_encoder_target = copy.deepcopy(self.encoder)

        self.checkpoint_actor = copy.deepcopy(self.actor)
        self.checkpoint_encoder = copy.deepcopy(self.encoder)

        self.replay_buffer = LAPBuffer(state_dim, action_dim, device, args.buffer_size, args.batch_size, max_action)

        self.max_action = max_action
        self.training_steps = 0

        # checkpointing tracked values
        self.eps_since_update = 0
        self.timesteps_since_update = 0
        self.max_eps_before_update = 1
        self.min_return = 1e8
        self.best_min_return = -1e8

        # target value clipping tracked values
        self.max = -1e8
        self.min = 1e8
        self.max_target = 0.0
        self.min_target = 0.0

    def select_action(self, state, use_checkpoint=False, use_exploration=True):
        with torch.no_grad():
            state = torch.tensor(state.reshape(1, -1), dtype=torch.float, device=self.device)

            if use_checkpoint:
                zs = self.checkpoint_encoder.zs(state)
                action = self.checkpoint_actor(state, zs)
            else:
                zs = self.fixed_encoder.zs(state)
                action = self.actor(state, zs)

            if use_exploration:
                action = action + torch.randn_like(action) * self.args.exploration_noise

            return action.clamp(-1, 1).cpu().data.numpy().flatten() * self.max_action

    def rows(self, S, A, S2, ND):
        """(2, n, d): the equation each lived turn puts on the critic's last weights, under today's actor"""
        zs, zs2 = self.fixed_encoder.zs(S), self.fixed_encoder.zs(S2)
        A2 = self.actor(S2, zs2)
        now = self.critic.last(S, A, self.fixed_encoder.zsa(zs, A), zs)
        nxt = self.critic.last(S2, A2, self.fixed_encoder.zsa(zs2, A2), zs2)
        return now - self.args.gamma * ND * nxt

    def stand_in(self, state, zs, now, draws=None):
        """telling of phi(s,a) - g phi(s,mu(s)), now = phi(s,a): depends on the act only through the act itself"""
        with torch.no_grad():
            a = self.actor(state, zs)
            ref = self.critic.last(state, a, self.fixed_encoder.zsa(zs, a), zs)
        return self.telling(now - self.args.gamma * ref, draws)

    def telling_slope(self, S, zs, A, draws):
        """slope in the act of what the actor climbs beside Q"""
        with torch.enable_grad():
            a = A.detach().requires_grad_(True)
            zsa = self.fixed_encoder.zsa(zs, a)
            told = self.stand_in(S, zs, self.critic.last(S, a, zsa, zs), draws)
            if self.args.later:
                told = told + self.later(S, a, zsa, zs)[:, 1:]
            return torch.autograd.grad(told.sum(), a)[0].double()

    @torch.no_grad()
    def refresh_doubt(self):
        b, dev = self.replay_buffer, self.device
        n = b.size
        # whole episodes: ends are where the next lived turn does not start from this landing
        ends = np.flatnonzero(np.any(b.next_state[: n - 1] != b.state[1:n], 1)) + 1
        cuts = np.r_[0, ends, n]
        order, take, got = np.random.permutation(len(cuts) - 1), [], 0
        for e in order:
            take.append(np.arange(cuts[e], cuts[e + 1]))
            got += len(take[-1])
            if got >= self.args.doubt_rows:
                break
        up = lambda x, i: torch.as_tensor(x[i], device=dev)
        w = self.critic.last_weights().double()
        d = w.shape[1]
        G = torch.zeros(2, d, d, device=dev, dtype=torch.double)
        miss, each, joint = torch.zeros(2, device=dev, dtype=torch.double), [], []
        for idx in take:
            psi = self.rows(up(b.state, idx), up(b.action, idx), up(b.next_state, idx), up(b.not_done, idx)).double()
            e = up(b.reward, idx).double()[None, :, 0] - torch.einsum("hnd,hd->hn", psi, w)
            G += psi.mT @ psi
            miss += e.pow(2).sum(1)
            each.append((psi * e[..., None]).pow(2))
            joint.append((psi * e[..., None]).sum(1))
            each[-1] = each[-1].sum(1)
        # how much the misses of one episode hang together, on the scale of the rows' own spread
        size = torch.diagonal(G, dim1=1, dim2=2).clamp(min=1e-12)
        hang = ((torch.stack(joint).pow(2).sum(0) / size).sum(1) / (torch.stack(each).sum(0) / size).sum(1)).clamp(min=1.0)
        v = miss / got * hang
        prior = 1.0 / w.pow(2).mean(1)
        eye = torch.eye(d, device=dev, dtype=torch.double)
        # one basis for the doubt now and at every later turn: precision p + (n + s) f
        f, U = torch.linalg.eigh(G / got / v[:, None, None])
        f = f.clamp(min=0)
        c = 1.0 / (prior[:, None] + n * f)

        # what being wrong costs, on lived places
        S = up(b.state, np.random.randint(0, n, 2048))
        zs = self.fixed_encoder.zs(S)
        A = self.actor(S, zs)
        read = lambda a, s, z: self.critic.last(s[None], a[None], self.fixed_encoder.zsa(z[None], a[None]), z[None])[:, 0]
        J = torch.func.vmap(torch.func.jacfwd(read))(A, S, zs).double()  # places, heads, d, acts
        wf = w.float()
        bend = torch.func.vmap(torch.func.hessian(lambda a, s, z: (read(a, s, z) * wf).sum() / 2))(A[:512], S[:512], zs[:512])
        m_pay = torch.einsum("nhda,hd->nha", J, w)
        J, bend = torch.einsum("nhda,hde->nhae", J, U), bend.double()
        left = max(self.args.total_timesteps - n, 1)
        size = lambda x: torch.linalg.eigvalsh((x + x.mT) / 2).abs().mean().clamp(min=1e-12)
        self.doubt = dict(U=U.float(), f=f, p=prior, v=v.float(), n=float(n), left=float(left), J=J.float(), m=m_pay, A=A, K=size(bend))
        # the re-chosen act climbs pay and telling, and telling is priced by such acts: go round twice from pay alone
        for _ in range(2):
            draws, h, both = self.draw_uses(), 0.05, bend.clone()
            m = m_pay + self.telling_slope(S, zs, A, draws)[:, None]
            for q in range(A.shape[1]):
                e = h * torch.eye(A.shape[1], device=dev)[q]
                there, back = (self.telling_slope(S[:512], zs[:512], A[:512] + x, draws) for x in (e, -e))
                both[:, :, q] += (there - back) / (2 * h)
            K = size(both)
            self.doubt.update(m=m, K=K)
        if self.training_steps % 5000 < self.args.target_update_rate:
            log = self.writer.add_scalar
            sd = torch.einsum("nhae,he->nha", J.pow(2), c).sqrt()
            gain = best_reply(m, sd, A[:, None].double(), K) - best_reply(m, sd * 0, A[:, None].double(), K)
            log("doubt/loss_from_doubt_a_turn", gain.sum(2).mean().item(), self.training_steps)
            log("doubt/slope_known_over_spread", (m_pay.abs() / sd.clamp(min=1e-12)).median().item(), self.training_steps)
            log("doubt/noise", v.mean().item(), self.training_steps)
            log("doubt/hang_together", hang.mean().item(), self.training_steps)
            log("doubt/pay_slope", m_pay.abs().mean().item(), self.training_steps)
            log("doubt/telling_slope", (m - m_pay).abs().mean().item(), self.training_steps)
            log("doubt/bend", K.item(), self.training_steps)

    def draw_uses(self):
        """lived places, and for each a later turn s with one over its chance; half the draws even over the life ahead, half
        as 1 / (n + s)(n + s + 1), which is how the worth of a row falls where the rows lived carry the doubt"""
        k, P, dev = self.doubt, self.args.price_places, self.device
        n, left = k["n"], k["left"]
        i = torch.randint(0, len(k["A"]), (P,), device=dev)
        u = torch.rand(P, device=dev, dtype=torch.double)
        whole = 1 / n - 1 / (n + left)
        falling = (1 / (1 / n - u * whole)).floor() - n
        s = torch.where(torch.rand(P, device=dev) < 0.5, (u * left).floor(), falling).clamp(0, left - 1)
        chance = 0.5 / left + 0.5 / ((n + s) * (n + s + 1) * whole)
        return i, s, 1 / chance

    def telling(self, psi, draws=None):
        """worth of one more such row over the turns still to come, (n, 1)"""
        k = self.doubt
        i, s, weight = self.draw_uses() if draws is None else draws
        J, m, a0, K = k["J"][i], k["m"][i], k["A"][i].double(), k["K"]
        now = 1 / (k["p"][:, None] + k["n"] * k["f"])
        then = 1 / (k["p"][:, None] + (k["n"] + s[:, None, None]) * k["f"])  # places, heads, d
        news = torch.einsum("phae,phe->pha", J.double().pow(2), now - then).clamp(min=0)
        psi = psi @ k["U"]
        width = k["v"][:, None, None] + torch.einsum("hne,phe->hnp", psi.pow(2), then.to(psi.dtype))
        t2 = torch.einsum("phae,hne->nhpa", J * then.to(psi.dtype)[:, :, None], psi).pow(2) / width.transpose(0, 1)[..., None]
        # the gain is a small difference of large numbers and is multiplied by the turns ahead: double precision
        m, news, t2 = m.transpose(0, 1)[None], news.transpose(0, 1)[None], t2.double()
        without = best_reply(m, news.clamp(min=1e-30).sqrt(), a0[None, None], K)
        gain = best_reply(m, (news + t2).clamp(min=1e-30).sqrt(), a0[None, None], K) - without
        return (gain.sum(3) * weight).mean((1, 2))[:, None].float()

    def train(self):
        self.training_steps += 1
        if self.args.tell and self.doubt is None:
            self.refresh_doubt()

        state, action, next_state, reward, not_done = self.replay_buffer.sample()

        # update encoder: predict the next state's embedding from (zs, action)
        with torch.no_grad():
            next_zs = self.encoder.zs(next_state)
        zs = self.encoder.zs(state)
        pred_zs = self.encoder.zsa(zs, action)
        encoder_loss = F.mse_loss(pred_zs, next_zs)

        self.encoder_optimizer.zero_grad()
        encoder_loss.backward()
        self.encoder_optimizer.step()

        # update critic
        with torch.no_grad():
            fixed_target_zs = self.fixed_encoder_target.zs(next_state)

            noise = (torch.randn_like(action) * self.args.target_policy_noise).clamp(
                -self.args.noise_clip, self.args.noise_clip
            )
            next_action = (self.actor_target(next_state, fixed_target_zs) + noise).clamp(-1, 1)

            fixed_target_zsa = self.fixed_encoder_target.zsa(fixed_target_zs, next_action)

            Q_target = self.critic_target(next_state, next_action, fixed_target_zsa, fixed_target_zs).min(
                1, keepdim=True
            )[0]
            Q_target = reward + not_done * self.args.gamma * Q_target.clamp(self.min_target, self.max_target)

            self.max = max(self.max, float(Q_target.max()))
            self.min = min(self.min, float(Q_target.min()))

            fixed_zs = self.fixed_encoder.zs(state)
            fixed_zsa = self.fixed_encoder.zsa(fixed_zs, action)

        Q = self.critic(state, action, fixed_zsa, fixed_zs)
        td_loss = (Q - Q_target).abs()
        critic_loss = lap_huber(td_loss, self.args.min_priority)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.args.tell and self.args.later:
            with torch.no_grad():
                # first output: all that is told from this row on; second: that less the stand-in the actor climbs in closed form
                T_next = self.later_target(next_state, next_action, fixed_target_zsa, fixed_target_zs)[:, :1]
                after = not_done * self.args.gamma * T_next
                draws = self.draw_uses()  # the same for both, so that their difference is not mostly luck
                told = self.telling(self.rows(state, action, next_state, not_done), draws)
                stand_in = self.stand_in(state, fixed_zs, self.critic.last(state, action, fixed_zsa, fixed_zs), draws)
                T_target = torch.cat([told + after, told - stand_in + after], 1)
            T = self.later(state, action, fixed_zsa, fixed_zs)
            later_loss = F.mse_loss(T, T_target)
            self.later_optimizer.zero_grad()
            later_loss.backward()
            self.later_optimizer.step()

        # update LAP priorities
        priority = td_loss.max(1)[0].clamp(min=self.args.min_priority).pow(self.args.lap_alpha).detach()
        self.replay_buffer.update_priority(priority)

        # update actor (delayed)
        if self.training_steps % self.args.policy_freq == 0:
            actor_action = self.actor(state, fixed_zs)
            actor_fixed_zsa = self.fixed_encoder.zsa(fixed_zs, actor_action)
            actor_Q = self.critic(state, actor_action, actor_fixed_zsa, fixed_zs)
            actor_loss = -actor_Q.mean()
            if self.args.tell:
                told_now = self.stand_in(state, fixed_zs, self.critic.last(state, actor_action, actor_fixed_zsa, fixed_zs))
                actor_loss = actor_loss - told_now.mean()
                if self.args.later:
                    told_later = self.later(state, actor_action, actor_fixed_zsa, fixed_zs)[:, 1:]
                    actor_loss = actor_loss - told_later.mean()
                if self.training_steps % 500 == 0:
                    self.writer.add_scalar("doubt/told_now", told_now.mean().item(), self.training_steps)
                    if self.args.later:
                        self.writer.add_scalar("doubt/told_later", told_later.mean().item(), self.training_steps)

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            if self.training_steps % 500 == 0:
                self.writer.add_scalar("losses/actor_loss", actor_loss.item(), self.training_steps)

        # hard target/fixed-encoder updates + target clip range snapshot
        if self.training_steps % self.args.target_update_rate == 0:
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())
            self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
            self.fixed_encoder.load_state_dict(self.encoder.state_dict())

            self.later_target.load_state_dict(self.later.state_dict())
            if self.args.tell:
                self.refresh_doubt()

            self.replay_buffer.reset_max_priority()

            self.max_target = self.max
            self.min_target = self.min

        # losses are logged against training_steps: with checkpointing, training happens in
        # episode-boundary bursts, so global_step would clump thousands of points at one x value
        if self.training_steps % 500 == 0:
            self.writer.add_scalar("losses/encoder_loss", encoder_loss.item(), self.training_steps)
            self.writer.add_scalar("losses/critic_loss", critic_loss.item(), self.training_steps)
            self.writer.add_scalar("losses/q_values", Q.mean().item(), self.training_steps)
            self.writer.add_scalar("charts/max_target", self.max_target, self.training_steps)
            self.writer.add_scalar("charts/min_target", self.min_target, self.training_steps)

    # if using checkpoints: run when each episode terminates
    def maybe_train_and_checkpoint(self, ep_timesteps, ep_return):
        self.eps_since_update += 1
        self.timesteps_since_update += ep_timesteps

        self.min_return = min(self.min_return, ep_return)

        # end assessment of the current policy early: it already lost to the checkpoint
        if self.min_return < self.best_min_return:
            self.train_and_reset()

        # update checkpoint
        elif self.eps_since_update == self.max_eps_before_update:
            self.best_min_return = self.min_return
            self.checkpoint_actor.load_state_dict(self.actor.state_dict())
            self.checkpoint_encoder.load_state_dict(self.fixed_encoder.state_dict())

            self.train_and_reset()

    # batch training at episode boundaries
    def train_and_reset(self):
        for _ in range(self.timesteps_since_update):
            if self.training_steps == self.args.steps_before_checkpointing:
                self.best_min_return *= self.args.reset_weight
                self.max_eps_before_update = self.args.max_eps_when_checkpointing

            self.train()

        self.eps_since_update = 0
        self.timesteps_since_update = 0
        self.min_return = 1e8


def evaluate(agent: TD7Agent, eval_env, eval_eps, use_checkpoint):
    returns = np.zeros(eval_eps)
    for ep in range(eval_eps):
        state, _ = eval_env.reset()
        done = False
        while not done:
            action = agent.select_action(np.array(state), use_checkpoint=use_checkpoint, use_exploration=False)
            state, reward, terminated, truncated, _ = eval_env.step(action)
            returns[ep] += reward
            done = terminated or truncated
    return returns.mean()


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.num_envs == 1, "TD7 requires num_envs=1 (1:1 train/env-step ratio and episodic checkpointing)"
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    eval_env = gym.make(args.env_id)
    eval_env.action_space.seed(args.seed + 100)

    state_dim = np.array(envs.single_observation_space.shape).prod()
    action_dim = np.prod(envs.single_action_space.shape)
    max_action = float(envs.single_action_space.high[0])

    agent = TD7Agent(state_dim, action_dim, max_action, args, device, writer)

    start_time = time.time()
    allow_train = False

    obs, _ = envs.reset(seed=args.seed)
    eval_seeded = False
    # total_timesteps + 1 so the final evaluation at exactly total_timesteps fires (as in the original)
    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            if not eval_seeded:
                eval_env.reset(seed=args.seed + 100)
                eval_seeded = True
            eval_return = evaluate(agent, eval_env, args.eval_eps, use_checkpoint=args.use_checkpoints)
            writer.add_scalar("eval/episodic_return", eval_return, global_step)
            print(f"global_step={global_step}, eval_return={eval_return:.3f}")

        # ALGO LOGIC: put action logic here
        if allow_train:
            actions = agent.select_action(np.array(obs[0]))[None]
        else:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # save data to replay buffer; handle `final_observation`. The original bootstraps at the
        # timeout step even when the env truly terminated there (`done = ep_finished if
        # ep_timesteps < max_episode_steps else 0`), hence `and not truncations[0]`
        real_next_obs = next_obs[0]
        if truncations[0] or terminations[0]:
            real_next_obs = infos["final_observation"][0]
        done = float(terminations[0] and not truncations[0])
        agent.replay_buffer.add(obs[0], actions[0], real_next_obs, rewards[0], done)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training (per-step when not checkpointing)
        if allow_train and not args.use_checkpoints:
            agent.train()

        # episode boundary: log return, run burst training/checkpointing, enable training
        if "final_info" in infos:
            for info in infos["final_info"]:
                if info is not None:
                    ep_return = float(info["episode"]["r"])
                    ep_length = int(info["episode"]["l"])
                    print(f"global_step={global_step}, episodic_return={ep_return:.3f}")
                    writer.add_scalar("charts/episodic_return", ep_return, global_step)
                    writer.add_scalar("charts/episodic_length", ep_length, global_step)
                    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                    if allow_train and args.use_checkpoints:
                        agent.maybe_train_and_checkpoint(ep_length, ep_return)

                    if global_step >= args.learning_starts:
                        allow_train = True
                    break

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(
            {
                "actor": agent.actor.state_dict(),
                "encoder": agent.encoder.state_dict(),
                "critic": agent.critic.state_dict(),
                "checkpoint_actor": agent.checkpoint_actor.state_dict(),
                "checkpoint_encoder": agent.checkpoint_encoder.state_dict(),
            },
            model_path,
        )
        print(f"model saved to {model_path}")

    envs.close()
    eval_env.close()
    writer.close()
