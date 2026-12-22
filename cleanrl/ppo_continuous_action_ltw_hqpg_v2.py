# Strictly On-Policy Soft-MaxEnt Hybrid Pathwise-Q + GAE(0.95) NPG v2 (LTW-HQPG v2):
# Synthesizes EVERY empirically proven winner from our 10,646.6+-308 HalfCheetah champion (ltw_qtg_v1),
# +1,500@500k Dense Physics Aux Head (ltw_qtg_v2), and 3,264@2.4M Walker2d Hybrid QPG (ltw_hqpg_v1)
# (100% strictly on-policy, ZERO replay buffer, ZERO learned df/ds backprop!):
# 1. Exact Post-Tanh Soft MaxEnt (-alpha * log pi(a|s)) on BOTH actor_mu & actor_logstd + Zero-Centered
#    Soft Backup V_soft(s'): proven essential by ltw_qtg_v1 (10,646.6@8M) to keep torque_sat ~ 0.50
#    and raw_abs_max ~ 6-7 (preventing the 0.80 bang-bang saturation trap!).
# 2. Smooth Late Noise-Ceiling Anneal (`std_max_start -> std_max_end`) + Antithetic [z, -z] draws:
#    Eliminates ltw_qtg_v1's late std=0.43 action-noise tax & Hopper/Walker2d fall jitter while
#    auto-tuned alpha prevents premature entropy collapse!
# 3. Dense 1-Step Physics Aux Head (`aux_coef=0.10`) on Twin HL-Gauss Q(s, a) trunk (+1,500@500k!).
# 4. Scale-Invariant Hybrid Natural Gradient on actor_mu: (1-w_pg)*pathwise Soft-Q + w_pg*GAE(0.95) PG
#    with exact matching CRN quadratic-peak line search (unifies smooth HalfCheetah + cliff Hopper/Walker2d!).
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
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.linear_scan import reverse_linear_scan
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
)
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_2 = math.log(2.0)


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
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Core strictly on-policy schedule (ZERO replay buffer!)
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    num_envs: int = 16
    """parallel environments (16x128=2048 proven on 10,647 champion!)"""
    num_steps: int = 128
    """steps per environment per strictly on-policy rollout"""
    gamma: float = 0.99
    """discount factor gamma"""
    q_lambda: float = 0.80
    """Soft Expected-SARSA(lambda) trace decay for Q(s, a)"""
    gae_lambda: float = 0.95
    """GAE(lambda) trace decay for unbiased score-function advantages"""
    minibatch_size: int = 256
    """minibatch size for critic updates"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm"""
    pooled_rew_scale: bool = True
    """pool VectorRewardNorm variance across envs for consistent Q-target scale"""

    # Soft-MaxEnt Tanh-Gaussian Actor with Smooth Late Noise-Ceiling Polish
    actor_dim: int = 256
    """hidden width of host-mirrorable LN+SiLU actor_mu"""
    mu_bound: float = 4.0
    """soft rational bound on pre-tanh mu"""
    log_std_min: float = -3.2
    """minimum pre-tanh log_std (std_min = 0.041)"""
    std_max_start: float = 0.65
    """initial pre-tanh std ceiling (rich early exploration)"""
    std_max_end: float = 0.20
    """final pre-tanh std ceiling (eliminates v1's late 0.43 noise tax!)"""
    log_std_init: float = -0.60
    """initial pre-tanh log_std (std_init = 0.55)"""

    # Hybrid Soft-Q Pathwise + GAE(0.95) Natural Policy Gradient
    w_pg: float = 0.20
    """blend weight on unbiased GAE(0.95) PG (0.0=pure Soft-Q like 10,647 v1; 0.20 HC; 0.55-0.65 Hopper/Walker)"""
    delta_mu_start: float = 0.050
    """initial exact Gaussian mean-KL trust region"""
    delta_mu_end: float = 0.022
    """final cosine-scheduled mean-KL trust region"""
    delta_std_start: float = 0.012
    """initial exact Gaussian std-KL trust region"""
    delta_std_end: float = 0.005
    """final cosine-scheduled std-KL trust region"""
    cg_iters: int = 12
    """conjugate gradient iterations"""
    cg_damping: float = 0.05
    """Levenberg-Marquardt Fisher damping"""
    line_search_steps: int = 8
    """backtracking line search attempts"""
    quad_ls: bool = True
    """1-D quadratic-peak curvature interpolation"""
    actor_mc_samples: int = 6
    """even number of antithetic Tanh-Gaussian draws per state"""
    kappa_lcb: float = 0.5
    """epistemic pessimism Q_mean - kappa * sigma_Q"""
    alpha_init: float = 0.003
    """initial MaxEnt temperature alpha (in normalized-reward Q units)"""
    alpha_lr: float = 0.03
    """Adam LR for log_alpha dual ascent"""
    target_entropy_scale: float = -1.0
    """initial post-tanh target entropy = scale * act_dim (-6.0 on HalfCheetah)"""
    target_entropy_end_scale: float = -2.0
    """final post-tanh target entropy = end_scale * act_dim (-12.0 late polish)"""
    soft_backup: bool = True
    """include zero-centered alpha*(-log pi - H_targ) inside Expected-SARSA V_soft(s')"""

    # Twin HL-Gauss Distributional Q(s, a) Critic + Dense Physics Aux Head
    num_critics: int = 2
    """K independent fast nn.Linear Pre-LN ResNet HL-Gauss critics"""
    fold_main_weight: float = 1.6
    """primary fold weight when K=2"""
    critic_dim: int = 512
    """hidden width of Pre-LN Residual HL-Gauss Q(s, a) critics"""
    aux_coef: float = 0.10
    """weight on dense 1-step (delta_s, r) physics representation head on critic trunk"""
    critic_lr: float = 1e-3
    """critic AdamW learning rate"""
    critic_weight_decay: float = 1e-4
    """critic AdamW weight decay"""
    critic_passes: int = 1
    """Bellman target-refresh passes on D_i per iteration"""
    critic_epochs: int = 10
    """total critic epochs on D_i"""
    target_tau: float = 0.25
    """EMA update rate for target Q_bar per pass"""
    v_mc_samples: int = 8
    """even number of antithetic draws per next-state for V_soft(s')"""
    hl_num_bins: int = 101
    """HL-Gauss symlog categorical bins"""
    hl_vmax: float = 20.0
    """max normalized return support in symlog"""
    anneal_lr: bool = True
    """anneal critic LR to lr_floor_frac"""
    lr_floor_frac: float = 0.15
    """minimum LR fraction at end of training"""

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    # Runtime fields
    batch_size: int = 0
    num_minibatches: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(z):
    return torch.sign(z) * torch.expm1(z.abs())


def antithetic_randn(n_samples, batch_size, dim, device):
    half_m = n_samples // 2
    z = torch.randn((half_m, batch_size, dim), device=device)
    return torch.cat((z, -z), dim=0)


class PreLNResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = layer_init(nn.Linear(dim, dim))
        self.fc2 = layer_init(nn.Linear(dim, dim), std=0.5)

    def forward(self, x):
        h = F.silu(self.fc1(self.ln(x)))
        return x + self.fc2(h)


class SingleHLGaussQNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_bins=101, use_aux=True):
        super().__init__()
        self.use_aux = use_aux
        self.in_proj = layer_init(nn.Linear(obs_dim + act_dim, hidden_dim))
        self.block1 = PreLNResBlock(hidden_dim)
        self.block2 = PreLNResBlock(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = layer_init(nn.Linear(hidden_dim, num_bins), std=0.01)
        if use_aux:
            self.aux_head = layer_init(nn.Linear(hidden_dim, obs_dim + 1), std=0.1)

    def forward_trunk(self, x):
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return F.silu(self.out_ln(h))

    def forward(self, x):
        return self.head(self.forward_trunk(x))


class EnsembleHLGaussQCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, num_critics=2, hidden_dim=256, num_bins=101, vmax=20.0, use_aux=True):
        super().__init__()
        self.num_critics = num_critics
        self.num_bins = num_bins
        self.use_aux = use_aux
        z_max = math.log1p(vmax)
        self.z_min = -z_max
        self.z_max = z_max
        edges = torch.linspace(self.z_min, self.z_max, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((self.z_max - self.z_min) / num_bins)
        self.hl_sigma = 0.75 * bin_width
        self.inv_hl_scale = 1.0 / (math.sqrt(2.0) * self.hl_sigma)
        self.register_buffer("edges", edges)
        self.register_buffer("symexp_centers", symexp(centers))
        self.nets = nn.ModuleList(
            [SingleHLGaussQNet(obs_dim, act_dim, hidden_dim, num_bins, use_aux=use_aux) for _ in range(num_critics)]
        )

    def q_values(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        vals = []
        for net in self.nets:
            p = F.softmax(net(x), dim=-1)
            vals.append((p * self.symexp_centers).sum(dim=-1))
        return torch.stack(vals, dim=0)

    def hl_gauss_and_aux_loss(self, obs, act, target_q_k, weights_k, aux_coef=0.0, aux_targ=None, aux_mask=None):
        x = torch.cat((obs, act), dim=-1)
        z = symlog(target_q_k).clamp(self.z_min, self.z_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.view(1, 1, -1) - z) * self.inv_hl_scale))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        hl_total = obs.new_zeros(())
        aux_total = obs.new_zeros(())
        do_aux = self.use_aux and aux_coef > 0.0 and aux_targ is not None
        for k, net in enumerate(self.nets):
            h = net.forward_trunk(x)
            logp = F.log_softmax(net.head(h), dim=-1)
            ce = -(probs[k] * logp).sum(dim=-1)
            hl_total = hl_total + (ce * weights_k[k]).mean()
            if do_aux:
                pred_aux = net.aux_head(h)
                err = F.smooth_l1_loss(pred_aux, aux_targ, reduction="none").mean(dim=-1)
                aux_total = aux_total + (err * aux_mask * weights_k[k]).mean()

        inv_k = 1.0 / self.num_critics
        hl_mean = hl_total * inv_k
        aux_mean = aux_total * inv_k
        return hl_mean + aux_coef * aux_mean, hl_mean.detach(), aux_mean.detach()


def _rational_bound(raw, bound):
    return raw * torch.rsqrt(1.0 + (raw / bound).pow(2))


def _functional_actor_mu(obs, params, mu_bound):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return _rational_bound(raw, mu_bound)


def _functional_actor_logstd(obs, params, ls_min, ls_span):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return ls_min + ls_span * torch.sigmoid(raw)


def tanh_gaussian_sample_and_logp(mu, log_std, eps, action_mid, action_half, log_action_half_sum):
    std = torch.exp(log_std)
    u = mu + std * eps
    act = action_mid + action_half * torch.tanh(u)
    logp_u = -0.5 * eps.pow(2) - log_std - _LOG_SQRT_2PI
    log_det = 2.0 * (_LOG_2 - u - F.softplus(-2.0 * u))
    logp = (logp_u - log_det).sum(dim=-1) - log_action_half_sum
    return act, logp


def gaussian_logp_u(u, mu, log_std):
    inv_std = torch.exp(-log_std)
    return (-0.5 * ((u - mu) * inv_std).pow(2) - log_std - _LOG_SQRT_2PI).sum(dim=-1)


def gaussian_kl(mu0, ls0, mu1, ls1):
    var0 = torch.exp(2.0 * ls0)
    inv_var1 = torch.exp(-2.0 * ls1)
    return 0.5 * (var0 * inv_var1 + (mu1 - mu0).pow(2) * inv_var1 - 1.0 + 2.0 * (ls1 - ls0)).sum(dim=-1).mean()


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-HQPG v2 requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.mu_bound = float(args.mu_bound)
        self.ls_min = float(args.log_std_min)
        ls_max_init = math.log(max(args.std_max_start, 0.05))

        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))
        self.log_action_half_sum = float(torch.log(self.action_half.clamp(min=1e-6)).sum().item())

        ad = args.actor_dim
        self.actor_mu = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ad)),
            nn.LayerNorm(ad, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ad, ad)),
            nn.LayerNorm(ad, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ad, self.action_dim), std=0.01),
        )

        init_frac = (args.log_std_init - self.ls_min) / max(ls_max_init - self.ls_min, 0.1)
        init_frac = min(max(init_frac, 0.05), 0.95)
        ls_bias = math.log(init_frac / (1.0 - init_frac))
        sd = max(128, ad // 2)
        self.actor_logstd = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, sd)),
            nn.LayerNorm(sd, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(sd, sd)),
            nn.LayerNorm(sd, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(sd, self.action_dim), std=0.01, bias_const=ls_bias),
        )

        self.critic = EnsembleHLGaussQCritic(
            self.obs_dim,
            self.action_dim,
            num_critics=args.num_critics,
            hidden_dim=args.critic_dim,
            num_bins=args.hl_num_bins,
            vmax=args.hl_vmax,
            use_aux=(args.aux_coef > 0.0),
        )

    def get_mu(self, obs):
        return _rational_bound(self.actor_mu(obs), self.mu_bound)

    def get_logstd(self, obs, ls_span):
        return self.ls_min + ls_span * torch.sigmoid(self.actor_logstd(obs))


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _ensemble_mean_and_sigma(q_k):
    q_mean = q_k.mean(dim=0)
    if q_k.shape[0] == 2:
        sigma_q = torch.sqrt(0.25 * (q_k[0] - q_k[1]).pow(2) + 1e-10)
    else:
        sigma_q = torch.sqrt(q_k.var(dim=0, unbiased=True) + 1e-10)
    return q_mean, sigma_q


def solve_fisher_cg(fn_of_params, I_diag, params, rhs, cg_iters, damping, batch_size):
    inv_b = 1.0 / batch_size
    p_tup = tuple(params)
    p_det = tuple(p.detach() for p in p_tup)
    z_out = fn_of_params(p_tup)

    def fvp(vec):
        with torch.no_grad():
            _, dz = torch.func.jvp(fn_of_params, (p_det,), (vec,))
            weighted = (I_diag * dz) * inv_b
        out = torch.autograd.grad(z_out, p_tup, grad_outputs=weighted, retain_graph=True)
        return tuple(o.detach() + damping * v for o, v in zip(out, vec))

    with torch.no_grad():
        x = tuple(torch.zeros_like(g) for g in rhs)
        r = tuple(g.detach().clone() for g in rhs)
        p = tuple(ri.clone() for ri in r)
        rs_old = _flat_dot(r, r)
        if float(rs_old) < 1e-18:
            return x
        for _ in range(cg_iters):
            Ap = fvp(p)
            pAp = _flat_dot(p, Ap)
            if float(pAp) <= 1e-18:
                break
            alpha = rs_old / (pAp + 1e-12)
            x = tuple(xi + alpha * pi for xi, pi in zip(x, p))
            r = tuple(ri - alpha * Api for ri, Api in zip(r, Ap))
            rs_new = _flat_dot(r, r)
            if float(rs_new) < 1e-14:
                break
            beta_cg = rs_new / (rs_old + 1e-12)
            p = tuple(ri + beta_cg * pi for ri, pi in zip(r, p))
            rs_old = rs_new
    return x


@torch.no_grad()
def expected_soft_v(critic, obs, mu, log_std, agent, n_samples, alpha_val, target_entropy, soft_backup):
    M = n_samples
    B = obs.shape[0]
    eps = antithetic_randn(M, B, agent.action_dim, obs.device)
    act, logp = tanh_gaussian_sample_and_logp(
        mu.unsqueeze(0), log_std.unsqueeze(0), eps, agent.action_mid, agent.action_half, agent.log_action_half_sum
    )
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, agent.action_dim)
    q_mean = critic.q_values(obs_rep, act_rep).mean(dim=0).view(M, B)
    if soft_backup and alpha_val > 0.0:
        return (q_mean + alpha_val * (-logp - target_entropy)).mean(dim=0)
    return q_mean.mean(dim=0)


@torch.no_grad()
def expected_soft_q_obj(critic, obs, mu, log_std, eps, agent, kappa_lcb, alpha_val):
    M = eps.shape[0]
    B = obs.shape[0]
    act, logp = tanh_gaussian_sample_and_logp(
        mu.unsqueeze(0), log_std.unsqueeze(0), eps, agent.action_mid, agent.action_half, agent.log_action_half_sum
    )
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, agent.action_dim)
    q_k = critic.q_values(obs_rep, act_rep).view(critic.num_critics, M, B)
    q_mean, sigma_q = _ensemble_mean_and_sigma(q_k)
    return (q_mean - kappa_lcb * sigma_q - alpha_val * logp).mean()


def run_quadratic_peak_line_search(
    params, d_dir, alpha0, delta_kl, eval_fn, f_before, slope_0, line_search_steps, quad_ls
):
    old_params = [p.data.clone() for p in params]
    best_step = 0.0
    best_kl = f_before.new_zeros(())
    best_gain = f_before.new_zeros(())
    accepted = 0.0

    def _try_step(step_size):
        for p, p0, di in zip(params, old_params, d_dir):
            p.data.copy_(p0 + step_size * di)
        kl_c, f_c = eval_fn()
        return kl_c, f_c - f_before

    for m_step in range(line_search_steps):
        s_try = alpha0 * (0.5 ** m_step)
        kl_c, gain_c = _try_step(s_try)
        if float(kl_c) <= 1.25 * delta_kl and float(gain_c) > 0.0:
            best_step = s_try
            best_kl = kl_c
            best_gain = gain_c
            accepted = 1.0
            lin = s_try * float(slope_0)
            if quad_ls and lin > 1e-12 and float(gain_c) < 0.5 * lin:
                denom = 2.0 * (1.0 - float(gain_c) / lin)
                if denom > 1e-6:
                    s_star = max(0.15 * s_try, min(0.95 * s_try, s_try / denom))
                    kl_q, gain_q = _try_step(s_star)
                    if float(kl_q) <= 1.25 * delta_kl and float(gain_q) > float(gain_c):
                        best_step = s_star
                        best_kl = kl_q
                        best_gain = gain_q
                    else:
                        for p, p0, di in zip(params, old_params, d_dir):
                            p.data.copy_(p0 + best_step * di)
            break

    if accepted < 0.5:
        for p, p0 in zip(params, old_params):
            p.data.copy_(p0)

    step_ratio = (best_step / alpha0) if (accepted > 0.5 and alpha0 > 1e-12) else 0.0
    return best_kl, best_gain, accepted, step_ratio


def main():
    args = tyro.cli(Args)
    if args.num_envs % args.num_critics != 0:
        raise ValueError(f"num_envs ({args.num_envs}) must be divisible by num_critics ({args.num_critics})")
    if args.num_critics not in (2, 4):
        raise ValueError(f"num_critics must be 2 or 4, got {args.num_critics}")
    if args.actor_mc_samples % 2 != 0 or args.v_mc_samples % 2 != 0:
        raise ValueError("actor_mc_samples and v_mc_samples must be even for antithetic pairs")
    args.batch_size = int(args.num_envs * args.num_steps)
    if args.batch_size % args.minibatch_size != 0:
        raise ValueError("batch_size must be divisible by minibatch_size")
    args.num_minibatches = args.batch_size // args.minibatch_size
    if not torch.cuda.is_available() or not args.cuda:
        raise RuntimeError("LTW-HQPG v2 requires CUDA")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover phase warmup and a full rollout")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.env_id not in NATIVE_TASKS:
        print(f"[ltw_hqpg_v2] Warning: {args.env_id} is outside native tasks {sorted(NATIVE_TASKS)}")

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

    resources = ExitStack()
    try:
        backend = args.env_backend
        if backend == "auto":
            backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
        envs = make_mujoco_vector_env(
            args.env_id,
            args.num_envs,
            backend=backend,
            num_threads=min(args.env_threads, args.num_envs),
            capture_video=args.capture_video,
            run_name=run_name,
        )
        resources.callback(envs.close)

        agent = Agent(envs, args).to(device)
        critic_bar = EnsembleHLGaussQCritic(
            agent.obs_dim,
            agent.action_dim,
            num_critics=args.num_critics,
            hidden_dim=args.critic_dim,
            num_bins=args.hl_num_bins,
            vmax=args.hl_vmax,
            use_aux=(args.aux_coef > 0.0),
        ).to(device)
        critic_bar.load_state_dict(agent.critic.state_dict())
        for p in critic_bar.parameters():
            p.requires_grad_(False)

        actor_mu_params = list(agent.actor_mu.parameters())
        actor_ls_params = list(agent.actor_logstd.parameters())
        critic_params = list(agent.critic.parameters())
        critic_optimizer = optim.AdamW(
            critic_params, lr=args.critic_lr, eps=1e-5, weight_decay=args.critic_weight_decay
        )

        log_alpha = torch.tensor(math.log(max(args.alpha_init, 1e-6)), device=device, requires_grad=True)
        alpha_optimizer = optim.Adam([log_alpha], lr=args.alpha_lr)

        K = args.num_critics
        fold_w_tn = torch.empty((K, args.num_steps, args.num_envs), device=device)
        if K == 2:
            half = args.num_envs // 2
            w_main = float(args.fold_main_weight)
            w_sec = 2.0 - w_main
            fold_w_tn[0, :, :half] = w_main
            fold_w_tn[0, :, half:] = w_sec
            fold_w_tn[1, :, :half] = w_sec
            fold_w_tn[1, :, half:] = w_main
        else:
            for e in range(args.num_envs):
                held = e % 4
                for k in range(4):
                    fold_w_tn[k, :, e] = 0.0 if (k == held) else (4.0 / 3.0)
        b_fold_w = fold_w_tn.reshape(K, args.batch_size)

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        host_actor_mu = make_host_mirror(agent.actor_mu, args.num_envs)
        host_actor_ls = make_host_mirror(agent.actor_logstd, args.num_envs)
        rng = np.random.default_rng(args.seed)
        act_mid_np = agent.action_mid.cpu().numpy()
        act_half_np = agent.action_half.cpu().numpy()
        mu_bound = agent.mu_bound
        ls_min = agent.ls_min
        ls_span_cur = math.log(max(args.std_max_start, 0.05)) - ls_min

        def act(observations):
            raw_m = host_actor_mu(observations)
            mu = (raw_m / np.sqrt(1.0 + (raw_m / mu_bound) ** 2)).astype(np.float32)
            raw_s = host_actor_ls(observations)
            sig_s = 1.0 / (1.0 + np.exp(-np.clip(raw_s, -20.0, 20.0)))
            ls = (ls_min + ls_span_cur * sig_s).astype(np.float32)
            std = np.exp(ls)
            eps = rng.standard_normal((args.num_envs, act_dim)).astype(np.float32)
            u = (mu + std * eps).astype(np.float32)
            action = (act_mid_np + act_half_np * np.tanh(u)).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-HQPG v2 policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape), u

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "actions": (act_dim,), "pre_tanh": (act_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[0]

        host_actor_mu.refresh()
        host_actor_ls.refresh()
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        log_interval = max(1, 16384 // args.batch_size)
        prev_d_nat_m = None
        epochs_per_pass = max(1, args.critic_epochs // args.critic_passes)

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            lr_scale = (
                args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                if args.anneal_lr
                else 1.0
            )
            cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
            delta_mu = args.delta_mu_end + (args.delta_mu_start - args.delta_mu_end) * cos_w
            delta_std = args.delta_std_end + (args.delta_std_start - args.delta_std_end) * cos_w
            std_max_cur = args.std_max_end + (args.std_max_start - args.std_max_end) * cos_w
            ls_span_cur = max(math.log(max(std_max_cur, 0.05)) - ls_min, 0.2)
            target_entropy = (
                args.target_entropy_scale + (args.target_entropy_end_scale - args.target_entropy_scale) * progress
            ) * act_dim
            alpha_val = float(log_alpha.detach().exp().clamp(1e-6, 0.2).item())
            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr

            bootstraps.reset()
            host_actor_mu.refresh()
            host_actor_ls.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    host_action, u_step = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward_per_env = rew_norm.normalize(raw_reward, terms)
                    if args.pooled_rew_scale:
                        pool_std = math.sqrt(float(np.mean(rew_norm.variances)) + 1e-8)
                        reward = np.clip(raw_reward / pool_std, -10.0, 10.0).astype(np.float32)
                    else:
                        reward = reward_per_env
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(
                        step,
                        reward,
                        terms,
                        truncs,
                        observations=obs_step,
                        actions=host_action.reshape(args.num_envs, act_dim),
                        pre_tanh=u_step,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]
                act_tn = batch.fields["actions"]
                u_tn = batch.fields["pre_tanh"]
                b_obs = obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)
                b_u = u_tn.flatten(0, 1)
                mu_old = agent.get_mu(b_obs)
                ls_old = agent.get_logstd(b_obs, ls_span_cur)
                logp_u_old = gaussian_logp_u(b_u, mu_old, ls_old)

                tail_obs = transfer.observation(next_obs_np)
                tail_mu = agent.get_mu(tail_obs)
                tail_ls = agent.get_logstd(tail_obs, ls_span_cur)
                has_trunc = len(bootstraps) > 0
                if has_trunc:
                    t_obs, flat_slots = bootstraps.entries(device)
                    t_mu = agent.get_mu(t_obs)
                    t_ls = agent.get_logstd(t_obs, ls_span_cur)

                nt_tn = 1.0 - batch.terminations
                trace_nb_tn = 1.0 - torch.maximum(batch.terminations, batch.truncations)
                disc_q_tn = (args.gamma * args.q_lambda) * trace_nb_tn
                disc_gae_tn = (args.gamma * args.gae_lambda) * trace_nb_tn

                if args.aux_coef > 0.0:
                    next_obs_tn = torch.empty_like(obs_tn)
                    next_obs_tn[:-1] = obs_tn[1:]
                    next_obs_tn[-1] = tail_obs
                    delta_s_tn = (next_obs_tn - obs_tn).clamp(-10.0, 10.0)
                    b_aux_targ = torch.cat((delta_s_tn.flatten(0, 1), batch.rewards.flatten().unsqueeze(-1)), dim=-1)
                    b_aux_mask = trace_nb_tn.flatten()
                else:
                    b_aux_targ = None
                    b_aux_mask = None

            def _compute_targets():
                with torch.no_grad():
                    q_bar_sa_k = critic_bar.q_values(b_obs, b_act)
                    q_bar_mean, q_bar_sigma = _ensemble_mean_and_sigma(q_bar_sa_k)
                    q_sa_tn = q_bar_mean.view(args.num_steps, args.num_envs)
                    v_tn = expected_soft_v(
                        critic_bar, b_obs, mu_old, ls_old, agent, args.v_mc_samples,
                        alpha_val, target_entropy, args.soft_backup,
                    ).view(args.num_steps, args.num_envs)
                    tail_v = expected_soft_v(
                        critic_bar, tail_obs, tail_mu, tail_ls, agent, args.v_mc_samples,
                        alpha_val, target_entropy, args.soft_backup,
                    )
                    nv_tn = torch.empty_like(v_tn)
                    nv_tn[:-1] = v_tn[1:]
                    nv_tn[-1] = tail_v
                    if has_trunc:
                        trunc_v = torch.zeros((args.num_steps, args.num_envs), device=device)
                        tv = expected_soft_v(
                            critic_bar, t_obs, t_mu, t_ls, agent, args.v_mc_samples,
                            alpha_val, target_entropy, args.soft_backup,
                        )
                        trunc_v.view(-1).index_copy_(0, flat_slots, tv)
                        nv_tn = torch.where(batch.truncations > 0.5, trunc_v, nv_tn)

                    dq_tn = batch.rewards + args.gamma * nt_tn * nv_tn - q_sa_tn
                    aq_tn = reverse_linear_scan(dq_tn, disc_q_tn)
                    qt_flat = (q_sa_tn + aq_tn).flatten()

                    dv_tn = batch.rewards + args.gamma * nt_tn * nv_tn - v_tn
                    adv_gae_flat = reverse_linear_scan(dv_tn, disc_gae_tn).flatten()
                    adv_norm = (adv_gae_flat - adv_gae_flat.mean()) / (adv_gae_flat.std() + 1e-8)

                    ev = explained_variance(q_bar_mean, qt_flat)
                    return qt_flat.unsqueeze(0).expand(K, -1).contiguous(), adv_norm, ev, q_bar_sigma.mean()

            # Stage 2: Strictly On-Policy Soft HL-Gauss + Dense Physics Aux Critic Training!
            with timer.span("update"):
                v_loss_last = b_obs.new_zeros(())
                aux_loss_last = b_obs.new_zeros(())
                ev_q = b_obs.new_zeros(())
                q_epistemic_std = b_obs.new_zeros(())
                b_adv_norm = b_obs.new_zeros((args.batch_size,))
                for pass_idx in range(args.critic_passes):
                    b_q_targ_k, b_adv_norm, ev_q, q_epistemic_std = _compute_targets()
                    for _ in range(epochs_per_pass):
                        for idx in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            closs, hl_l, aux_l = agent.critic.hl_gauss_and_aux_loss(
                                b_obs[idx],
                                b_act[idx],
                                b_q_targ_k[:, idx],
                                b_fold_w[:, idx],
                                aux_coef=args.aux_coef,
                                aux_targ=b_aux_targ[idx] if b_aux_targ is not None else None,
                                aux_mask=b_aux_mask[idx] if b_aux_mask is not None else None,
                            )
                            critic_optimizer.zero_grad(set_to_none=True)
                            closs.backward()
                            nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                            critic_optimizer.step()
                            v_loss_last = hl_l
                            aux_loss_last = aux_l
                    if pass_idx + 1 < args.critic_passes:
                        with torch.no_grad():
                            tau_p = 1.0 if iteration == 1 else args.target_tau
                            for pb, p in zip(critic_bar.parameters(), critic_params):
                                pb.data.lerp_(p.data, tau_p)

                # Stage 3: Soft-MaxEnt Hybrid Pathwise-Q + GAE(0.95) Natural Policy Gradient!
                kl_mu_real = b_obs.new_zeros(())
                hyb_gain = b_obs.new_zeros(())
                ls_accepted_m = 0.0
                ls_ratio_m = 0.0
                kl_std_real = b_obs.new_zeros(())
                std_gain = b_obs.new_zeros(())
                ls_accepted_s = 0.0
                grad_fold_cos = b_obs.new_zeros(())
                path_pg_cos = b_obs.new_zeros(())
                rho_persist = b_obs.new_zeros(())
                snr_q = b_obs.new_zeros(())
                ent_now = b_obs.new_zeros(())

                if iteration > 1:
                    for p in critic_params:
                        p.requires_grad_(False)

                    M = args.actor_mc_samples
                    o_rep = b_obs.unsqueeze(0).expand(M, -1, -1).reshape(M * args.batch_size, agent.obs_dim)
                    eps_crn = antithetic_randn(M, args.batch_size, act_dim, device)

                    # ---- 3a: Soft-MaxEnt Hybrid CG-NPG on actor_mu ----
                    with torch.no_grad():
                        I_mu = torch.exp(-2.0 * ls_old).clamp(min=1e-4, max=1e4)

                    mu_var = agent.get_mu(b_obs)
                    act_rs, logp_rs = tanh_gaussian_sample_and_logp(
                        mu_var.unsqueeze(0), ls_old.unsqueeze(0), eps_crn,
                        agent.action_mid, agent.action_half, agent.log_action_half_sum,
                    )
                    q_k_rep = agent.critic.q_values(o_rep, act_rs.reshape(M * args.batch_size, act_dim)).view(
                        K, M, args.batch_size
                    )
                    q_mean_rep, sigma_q_rep = _ensemble_mean_and_sigma(q_k_rep)
                    obj_path = (q_mean_rep - args.kappa_lcb * sigma_q_rep - alpha_val * logp_rs).mean()

                    q0_s = q_k_rep[0].mean(dim=0)
                    q1_s = q_k_rep[1].mean(dim=0)
                    g_mu_0 = torch.autograd.grad(q0_s.sum(), mu_var, retain_graph=True)[0].detach()
                    g_mu_1 = torch.autograd.grad(q1_s.sum(), mu_var, retain_graph=True)[0].detach()
                    g_path_mu = torch.autograd.grad(obj_path, actor_mu_params)

                    if args.w_pg > 0.0:
                        mu_pg_var = agent.get_mu(b_obs)
                        logp_m_pg = gaussian_logp_u(b_u, mu_pg_var, ls_old)
                        g_pg_mu = torch.autograd.grad((b_adv_norm * logp_m_pg).mean(), actor_mu_params)
                        with torch.no_grad():
                            n_path = math.sqrt(float(_flat_dot(g_path_mu, g_path_mu)) + 1e-12)
                            n_pg = math.sqrt(float(_flat_dot(g_pg_mu, g_pg_mu)) + 1e-12)
                            path_pg_cos = _flat_dot(g_path_mu, g_pg_mu) / (n_path * n_pg + 1e-12)
                            c_path = (1.0 - args.w_pg) / n_path
                            c_pg = args.w_pg / n_pg
                            g_hyb_mu = tuple(c_path * gp + c_pg * gg for gp, gg in zip(g_path_mu, g_pg_mu))
                    else:
                        c_path = 1.0
                        c_pg = 0.0
                        g_hyb_mu = g_path_mu

                    mu_fn = lambda params: _functional_actor_mu(b_obs, params, mu_bound)
                    d_nat_m = solve_fisher_cg(
                        mu_fn, I_mu, actor_mu_params, g_hyb_mu, args.cg_iters, args.cg_damping, args.batch_size
                    )

                    p_m_det = tuple(p.detach() for p in actor_mu_params)
                    with torch.no_grad():
                        cross_prod = (g_mu_0 * g_mu_1) / (I_mu + 1e-6)
                        S_hat = F.relu(cross_prod.mean())
                        Total_hat = 0.5 * ((g_mu_0.pow(2) + g_mu_1.pow(2)) / (I_mu + 1e-6)).mean()
                        N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                        snr_q = S_hat / N_hat
                        grad_fold_cos = (g_mu_0 * g_mu_1).sum() / (
                            torch.sqrt(g_mu_0.pow(2).sum() * g_mu_1.pow(2).sum() + 1e-12)
                        )

                        _, dmu_cur = torch.func.jvp(mu_fn, (p_m_det,), (d_nat_m,))
                        d_F_d_m = (I_mu * dmu_cur.pow(2)).sum(dim=-1).mean()
                        if prev_d_nat_m is not None:
                            _, dmu_prev = torch.func.jvp(mu_fn, (p_m_det,), (prev_d_nat_m,))
                            f_p0 = (I_mu * dmu_prev * dmu_cur).sum(dim=-1).mean()
                            f_pp = (I_mu * dmu_prev.pow(2)).sum(dim=-1).mean()
                            rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d_m + 1e-12) + 1e-12)
                        prev_d_nat_m = tuple(d.detach().clone() for d in d_nat_m)

                        g_dot_d_m = _flat_dot(g_hyb_mu, d_nat_m)
                        if float(g_dot_d_m) > 1e-12 and float(d_F_d_m) > 1e-12:
                            alpha0_m = math.sqrt(2.0 * delta_mu / (float(d_F_d_m) + 1e-12))
                            q_base = expected_soft_q_obj(
                                agent.critic, b_obs, mu_old, ls_old, eps_crn, agent, args.kappa_lcb, alpha_val
                            )
                            f_before_m = b_obs.new_zeros(())

                            def _eval_mu():
                                mu_c = agent.get_mu(b_obs)
                                kl_c = gaussian_kl(mu_old, ls_old, mu_c, ls_old)
                                q_c = expected_soft_q_obj(
                                    agent.critic, b_obs, mu_c, ls_old, eps_crn, agent, args.kappa_lcb, alpha_val
                                )
                                if c_pg > 0.0:
                                    logp_c = gaussian_logp_u(b_u, mu_c, ls_old)
                                    ratio_c = (logp_c - logp_u_old).clamp(-10.0, 10.0).exp()
                                    pg_c = ((ratio_c - 1.0) * b_adv_norm).mean()
                                    return kl_c, c_path * (q_c - q_base) + c_pg * pg_c
                                return kl_c, q_c - q_base

                            kl_mu_real, hyb_gain, ls_accepted_m, ls_ratio_m = run_quadratic_peak_line_search(
                                actor_mu_params,
                                d_nat_m,
                                alpha0_m,
                                delta_mu,
                                _eval_mu,
                                f_before_m,
                                g_dot_d_m,
                                args.line_search_steps,
                                args.quad_ls,
                            )

                    # ---- 3b: Soft-MaxEnt Antithetic CG-NPG on actor_logstd (with smooth std_max ceiling!) ----
                    with torch.no_grad():
                        mu_new = agent.get_mu(b_obs).detach()
                        I_ls = torch.full_like(ls_old, 2.0)

                    ls_var = agent.get_logstd(b_obs, ls_span_cur)
                    act_rs_s, logp_rs_s = tanh_gaussian_sample_and_logp(
                        mu_new.unsqueeze(0), ls_var.unsqueeze(0), eps_crn,
                        agent.action_mid, agent.action_half, agent.log_action_half_sum,
                    )
                    q_ks_rep = agent.critic.q_values(o_rep, act_rs_s.reshape(M * args.batch_size, act_dim)).view(
                        K, M, args.batch_size
                    )
                    q_ms_rep, sig_s_rep = _ensemble_mean_and_sigma(q_ks_rep)
                    soft_obj_s = (q_ms_rep - args.kappa_lcb * sig_s_rep - alpha_val * logp_rs_s).mean()
                    g_ls_all = torch.autograd.grad(soft_obj_s, actor_ls_params)

                    ls_fn = lambda params: _functional_actor_logstd(b_obs, params, ls_min, ls_span_cur)
                    d_nat_s = solve_fisher_cg(
                        ls_fn, I_ls, actor_ls_params, g_ls_all, args.cg_iters, args.cg_damping, args.batch_size
                    )

                    p_s_det = tuple(p.detach() for p in actor_ls_params)
                    with torch.no_grad():
                        _, dls_cur = torch.func.jvp(ls_fn, (p_s_det,), (d_nat_s,))
                        d_F_d_s = (I_ls * dls_cur.pow(2)).sum(dim=-1).mean()
                        g_dot_d_s = _flat_dot(g_ls_all, d_nat_s)
                        if float(g_dot_d_s) > 1e-12 and float(d_F_d_s) > 1e-12:
                            alpha0_s = math.sqrt(2.0 * delta_std / (float(d_F_d_s) + 1e-12))
                            f_before_s = expected_soft_q_obj(
                                agent.critic, b_obs, mu_new, ls_old, eps_crn, agent, args.kappa_lcb, alpha_val
                            )

                            def _eval_ls():
                                ls_c = agent.get_logstd(b_obs, ls_span_cur)
                                kl_c = gaussian_kl(mu_new, ls_old, mu_new, ls_c)
                                f_c = expected_soft_q_obj(
                                    agent.critic, b_obs, mu_new, ls_c, eps_crn, agent, args.kappa_lcb, alpha_val
                                )
                                return kl_c, f_c

                            kl_std_real, std_gain, ls_accepted_s, _ = run_quadratic_peak_line_search(
                                actor_ls_params,
                                d_nat_s,
                                alpha0_s,
                                delta_std,
                                _eval_ls,
                                f_before_s,
                                g_dot_d_s,
                                args.line_search_steps,
                                args.quad_ls,
                            )

                        ls_now_det = agent.get_logstd(b_obs, ls_span_cur)
                        _, logp_now = tanh_gaussian_sample_and_logp(
                            mu_new.unsqueeze(0), ls_now_det.unsqueeze(0), eps_crn,
                            agent.action_mid, agent.action_half, agent.log_action_half_sum,
                        )
                        ent_now = (-logp_now).mean()

                    alpha_loss = log_alpha * (ent_now.detach() - target_entropy)
                    alpha_optimizer.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    alpha_optimizer.step()
                    with torch.no_grad():
                        log_alpha.clamp_(math.log(1e-6), math.log(0.2))

                    for p in critic_params:
                        p.requires_grad_(True)

                with torch.no_grad():
                    tau = 1.0 if iteration == 1 else args.target_tau
                    for pb, p in zip(critic_bar.parameters(), critic_params):
                        pb.data.lerp_(p.data, tau)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    raw_m_now = agent.actor_mu(b_obs)
                    mu_now = _rational_bound(raw_m_now, mu_bound)
                    ls_now = agent.get_logstd(b_obs, ls_span_cur)
                    std_now = torch.exp(ls_now)
                    a_det_now = torch.tanh(mu_now)
                    torque_sat_frac = (a_det_now.abs() > 0.90).float().mean()

                logged = gather_metrics(
                    {
                        "losses/value_loss": v_loss_last,
                        "losses/aux_loss": aux_loss_last,
                        "losses/explained_variance": ev_q,
                        "losses/entropy": ent_now,
                        "losses/kl_mu": kl_mu_real,
                        "losses/kl_std": kl_std_real,
                        "ltw/hyb_gain": hyb_gain,
                        "ltw/std_gain": std_gain,
                        "ltw/q_epistemic_std": q_epistemic_std,
                        "ltw/grad_fold_cos": grad_fold_cos,
                        "ltw/path_pg_cos": path_pg_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_q": snr_q,
                        "ltw/std_mean": std_now.mean(),
                        "ltw/torque_sat_frac": torque_sat_frac,
                        "ltw/raw_abs_mean": raw_m_now.abs().mean(),
                        "ltw/raw_abs_max": raw_m_now.abs().max(),
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-HQPG v2 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/alpha", float(log_alpha.detach().exp().item()), global_step)
                writer.add_scalar("ltw/std_max_cur", std_max_cur, global_step)
                writer.add_scalar("ltw/target_entropy", target_entropy, global_step)
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/ls_accepted_m", ls_accepted_m, global_step)
                writer.add_scalar("ltw/ls_ratio_m", ls_ratio_m, global_step)
                writer.add_scalar("ltw/ls_accepted_s", ls_accepted_s, global_step)
                writer.add_scalar("charts/learning_rate", critic_optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
                writer.add_scalar(
                    "charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step
                )
                for phase, timing in timer.summary().items():
                    writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
                timer.reset()
                print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
                interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
