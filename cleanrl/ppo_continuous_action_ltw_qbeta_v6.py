# Strictly On-Policy Learner-Time Dual-Geometry Q-Beta NPG v6 (LTW-Q-Beta v6):
# Built from first-principles diagnosis of our 10,341 / 10,140+-108 @ 8M champions (ZERO replay buffer, ZERO df/ds):
# 1. Log-Precision Mean-Orthogonal Beta (`p=sigmoid(zm)`, `nu=exp(zc)`, `S=1+2*cosh(zm)+nu`):
#    d(mu)/d(zc) === 0 identically (zero torque-precision entanglement!), AND `I_cc ≈ 0.5*(nu/S)^2 = O(1)`
#    is scale-invariant across nu in [0.05, 181] (std(zm=0) in [0.49, 0.074]), updated at full NPG speed via
#    Dual Exact FP64 Analytical Beta Fisher CG-NPG (`I_mm` on phi_m, `I_cc` on phi_c). Kills the bang-bang trap!
# 2. 1-D Quadratic-Peak Curvature Line Search (CRN) + Optional Restarted Fisher Momentum:
#    Stops fixed-radius trust-region overshoot (`r < L < 2r`) of the concave Q-ridge that caused rho_persist = -0.20.
# 3. Critic-Side grad_psi W: Orthogonal Action-Contrastive Loss L_adv(psi) on Monolithic HL-Gauss Q_psi +
#    Independent Per-Critic Expected-SARSA(lambda) Targets + hl_vmax=20 + M_v=8 + AdamW(wd=1e-4):
#    L_adv = MSE((Q(s,a) - mean_4 Q(s,a'))/std_A, (G^Q - V_bar)/std_A) is 100% invariant to state shifts c(s)
#    and boosts dQ/da gradient share from 0.4% to ~25% without a separate dueling head.
# 4. True Zero-Wireheading Dual Learner-Time W = J + R:
#    phi_m maximizes pessimistic J_LCB = E[Q_mean - kappa*sigma_Q];
#    phi_c maximizes Epistemic Value-of-Information W_spread = E[Q_mean + beta_R*sigma_Q] (zero mean bias!).
# 5. Optional K=4 Quarter-Holdout Critics (75% data/critic, 100% OOF) + Cross-Fold Double-Robust PG (`g_DR`).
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
from torch.distributions import Beta, kl_divergence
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
    """parallel environments (must be divisible by num_critics)"""
    num_steps: int = 128
    """steps per environment per strictly on-policy rollout (B=2048 default = 2x update rate)"""
    gamma: float = 0.99
    """discount factor gamma"""
    q_lambda: float = 0.80
    """Expected-SARSA(lambda) trace decay"""
    minibatch_size: int = 256
    """minibatch size for critic updates"""
    max_grad_norm: float = 0.5
    """per-component gradient clip norm"""

    # Log-Precision Mean-Orthogonal Unimodal Beta Actor (nu = exp(zc), d mu / d zc === 0)
    actor_mode_dim: int = 256
    """hidden width of host-mirrorable LN+SiLU actor_mode"""
    actor_prec_dim: int = 128
    """hidden width of host-mirrorable LN+SiLU actor_prec"""
    zm_bound: float = 4.0
    """soft mode-logit bound (mu reaches +-0.964 at any zc)"""
    zc_min: float = -3.0
    """minimum log-precision logit z_c (nu_min = 0.05)"""
    zc_max: float = 5.2
    """maximum log-precision logit z_c (nu_max = 181.3 -> std(zm=0) = 0.074)"""
    zc_init: float = 0.7
    """initial log-precision logit (nu_init = 2.01)"""

    # Dual Exact FP64 Beta Fisher CG-NPG + Quadratic-Peak Line Search
    delta_mu_start: float = 0.035
    """initial exact Beta mean-KL trust region"""
    delta_mu_end: float = 0.018
    """final cosine-scheduled Beta mean-KL trust region"""
    delta_prec_start: float = 0.015
    """initial exact Beta precision-KL trust region (0 disables phi_c update)"""
    delta_prec_end: float = 0.008
    """final cosine-scheduled Beta precision-KL trust region"""
    cg_iters: int = 12
    """conjugate gradient iterations for exact Beta Fisher solve"""
    cg_damping: float = 0.10
    """Levenberg-Marquardt Fisher damping"""
    line_search_steps: int = 8
    """backtracking line search attempts"""
    quad_ls: bool = True
    """enable 1-D quadratic-peak curvature interpolation to eliminate ridge overshoot"""
    actor_mc_samples: int = 4
    """Beta.rsample() draws per state for pathwise gradients & CRN line search"""
    kappa_lcb: float = 0.5
    """epistemic pessimism on phi_m: Q_mean - kappa * sigma_Q"""
    beta_r: float = 0.0
    """Learner-Time Epistemic VOI on phi_c: W_spread = Q_mean + beta_r * sigma_Q (0 = pure Q_mean)"""
    beta_r_decay_tail: float = 0.15
    """linearly decay beta_r to 0 over the final fraction of training (0 = no decay)"""
    mom_beta: float = 0.0
    """restarted Fisher momentum on phi_m (0 disables; e.g. 0.4)"""
    adaptive_delta: bool = False
    """modulate delta_mu smoothly by rho_persist EMA"""
    w_res: float = 0.0
    """Cross-Fold Double-Robust residual PG weight on phi_m (0 disables; e.g. 0.30 with K=4)"""

    # Ensemble HL-Gauss Distributional Q(s, a) Critic + Orthogonal Action-Contrastive Loss L_adv
    num_critics: int = 2
    """K independent fast nn.Linear Pre-LN ResNet HL-Gauss critics (2 or 4)"""
    fold_main_weight: float = 1.6
    """primary fold weight when K=2 (secondary = 2 - w_main; ignored for K=4 strict quarter-holdout)"""
    independent_targets: bool = False
    """use per-critic independent Expected-SARSA(lambda) targets (no shared-target contagion)"""
    w_adv: float = 0.0
    """weight on orthogonal action-contrastive loss L_adv(psi) (0 disables; e.g. 0.5)"""
    adv_mc_samples: int = 4
    """reference Beta draws per minibatch sample for orthogonal A_pred = Q(s,a) - mean Q(s,a')"""
    critic_dim: int = 256
    """hidden width of Pre-LN Residual HL-Gauss Q(s, a) critics"""
    critic_lr: float = 1e-3
    """critic AdamW learning rate"""
    critic_weight_decay: float = 1e-4
    """critic AdamW weight decay to stop 16-trajectory memorization"""
    critic_epochs: int = 8
    """strictly on-policy critic epochs on current rollout D_i"""
    target_tau: float = 0.35
    """EMA update rate for target Q_bar"""
    v_mc_samples: int = 8
    """Beta draws per next-state for low-jitter Expected-SARSA V_bar(s')"""
    hl_num_bins: int = 101
    """HL-Gauss symlog categorical bins"""
    hl_vmax: float = 20.0
    """max normalized return support in symlog (20 gives 30% finer action resolution than 50)"""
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
    def __init__(self, obs_dim, act_dim, hidden_dim=256, num_bins=101):
        super().__init__()
        self.in_proj = layer_init(nn.Linear(obs_dim + act_dim, hidden_dim))
        self.block1 = PreLNResBlock(hidden_dim)
        self.block2 = PreLNResBlock(hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = layer_init(nn.Linear(hidden_dim, num_bins), std=0.01)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(F.silu(self.out_ln(h)))


class EnsembleHLGaussQCritic(nn.Module):
    """K independent fast nn.Linear 256-wide Pre-LN Residual HL-Gauss Q(s, a) critics (never bmm!)."""

    def __init__(self, obs_dim, act_dim, num_critics=2, hidden_dim=256, num_bins=101, vmax=20.0):
        super().__init__()
        self.num_critics = num_critics
        self.num_bins = num_bins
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
            [SingleHLGaussQNet(obs_dim, act_dim, hidden_dim, num_bins) for _ in range(num_critics)]
        )

    def q_values(self, obs, act):
        x = torch.cat((obs, act), dim=-1)
        vals = []
        for net in self.nets:
            p = F.softmax(net(x), dim=-1)
            vals.append((p * self.symexp_centers).sum(dim=-1))
        return torch.stack(vals, dim=0)

    def hl_gauss_and_adv_loss(
        self,
        obs,
        act,
        target_q_k,
        weights_k,
        w_adv=0.0,
        act_ref=None,
        a_targ_n_k=None,
        inv_std_a_k=None,
    ):
        """Fused HL-Gauss cross-entropy + Orthogonal Action-Contrastive Advantage MSE (1 forward per net!)."""
        mb = obs.shape[0]
        use_adv = (w_adv > 0.0) and (act_ref is not None)
        if use_adv:
            M = act_ref.shape[0]
            obs_all = torch.cat((obs, obs.unsqueeze(0).expand(M, -1, -1).reshape(M * mb, -1)), dim=0)
            act_all = torch.cat((act, act_ref.reshape(M * mb, -1)), dim=0)
            x_all = torch.cat((obs_all, act_all), dim=-1)
        else:
            x_all = torch.cat((obs, act), dim=-1)

        z = symlog(target_q_k).clamp(self.z_min, self.z_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.view(1, 1, -1) - z) * self.inv_hl_scale))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        hl_total = obs.new_zeros(())
        adv_total = obs.new_zeros(())
        for k, net in enumerate(self.nets):
            logits_all = net(x_all)
            logits_main = logits_all[:mb]
            logp = F.log_softmax(logits_main, dim=-1)
            ce = -(probs[k] * logp).sum(dim=-1)
            hl_total = hl_total + (ce * weights_k[k]).mean()

            if use_adv:
                p_all = F.softmax(logits_all, dim=-1)
                q_all = (p_all * self.symexp_centers).sum(dim=-1)
                q_main = q_all[:mb]
                v_ref = q_all[mb:].view(M, mb).mean(dim=0)
                a_pred_n = (q_main - v_ref) * inv_std_a_k[k]
                adv_mse = ((a_pred_n - a_targ_n_k[k]).pow(2) * weights_k[k]).mean()
                adv_total = adv_total + adv_mse

        inv_k = 1.0 / self.num_critics
        hl_mean = hl_total * inv_k
        adv_mean = adv_total * inv_k
        return hl_mean + w_adv * adv_mean, hl_mean.detach(), adv_mean.detach()


def _functional_actor_mode(obs, params, zm_bound):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return zm_bound * torch.tanh(raw / zm_bound)


def _functional_actor_prec(obs, params, zc_min, zc_span):
    h = F.linear(obs, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    raw = F.linear(h, params[4], params[5])
    return zc_min + zc_span * torch.sigmoid(raw)


def _log_mo_beta_params(zm, zc):
    """Log-Precision Mean-Orthogonal Unimodal Beta: d(mu)/d(zc) === 0 identically."""
    p = torch.sigmoid(zm)
    nu = torch.exp(zc)
    S = 1.0 + 2.0 * torch.cosh(zm) + nu
    alpha = (p * S).clamp(min=1.0001)
    beta = ((1.0 - p) * S).clamp(min=1.0001)
    return alpha, beta, S, p, nu


def _log_mo_beta_fisher_mm_cc(zm, zc):
    """Exact FP64 analytical Beta Fisher diagonals I_mm and I_cc (zero catastrophic cancellation!)."""
    zm64 = zm.double()
    zc64 = zc.double()
    p = torch.sigmoid(zm64)
    nu = torch.exp(zc64)
    S = 1.0 + 2.0 * torch.cosh(zm64) + nu
    alpha = (p * S).clamp(min=1.0001)
    beta = ((1.0 - p) * S).clamp(min=1.0001)

    psi1_a = torch.special.polygamma(1, alpha)
    psi1_b = torch.special.polygamma(1, beta)
    psi1_s = torch.special.polygamma(1, S)

    dp = p * (1.0 - p)
    dS_m = 2.0 * torch.sinh(zm64)
    da_m = dp * S + p * dS_m
    db_m = -dp * S + (1.0 - p) * dS_m
    I_mm = (da_m.pow(2) * psi1_a + db_m.pow(2) * psi1_b - dS_m.pow(2) * psi1_s).clamp(min=1e-6)

    I_SS = p.pow(2) * psi1_a + (1.0 - p).pow(2) * psi1_b - psi1_s
    I_cc = (nu.pow(2) * I_SS).clamp(min=1e-6)
    return I_mm.float(), I_cc.float()


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("LTW-Q-Beta v6 requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.zm_bound = float(args.zm_bound)
        self.zc_min = float(args.zc_min)
        self.zc_max = float(args.zc_max)
        self.zc_span = self.zc_max - self.zc_min

        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_high + self.action_low))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        am = args.actor_mode_dim
        self.actor_mode = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, am)),
            nn.LayerNorm(am, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(am, self.action_dim), std=0.01),
        )

        init_frac = (args.zc_init - self.zc_min) / self.zc_span
        init_frac = min(max(init_frac, 0.02), 0.98)
        zc_bias = math.log(init_frac / (1.0 - init_frac))
        ap = args.actor_prec_dim
        self.actor_prec = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ap)),
            nn.LayerNorm(ap, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ap, ap)),
            nn.LayerNorm(ap, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ap, self.action_dim), std=0.01, bias_const=zc_bias),
        )

        self.critic = EnsembleHLGaussQCritic(
            self.obs_dim,
            self.action_dim,
            num_critics=args.num_critics,
            hidden_dim=args.critic_dim,
            num_bins=args.hl_num_bins,
            vmax=args.hl_vmax,
        )

    def get_zm(self, obs):
        raw = self.actor_mode(obs)
        return self.zm_bound * torch.tanh(raw / self.zm_bound)

    def get_zc(self, obs):
        raw = self.actor_prec(obs)
        return self.zc_min + self.zc_span * torch.sigmoid(raw)

    def beta_params(self, obs):
        return _log_mo_beta_params(self.get_zm(obs), self.get_zc(obs))

    def rsample_action(self, alpha, beta, n_samples=1):
        dist = Beta(alpha, beta)
        u = dist.rsample((n_samples,)) if n_samples > 1 else dist.rsample()
        return self.action_mid + self.action_half * (2.0 * u - 1.0)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _ensemble_mean_and_sigma(q_k):
    """Returns (q_mean, sigma_q) across K critics cleanly for K=2 or K>=3."""
    q_mean = q_k.mean(dim=0)
    if q_k.shape[0] == 2:
        sigma_q = torch.sqrt(0.25 * (q_k[0] - q_k[1]).pow(2) + 1e-10)
    else:
        sigma_q = torch.sqrt(q_k.var(dim=0, unbiased=True) + 1e-10)
    return q_mean, sigma_q


def solve_fisher_cg(fn_of_params, I_diag, params, rhs, cg_iters, damping, batch_size):
    """Exact analytical Fisher-vector CG solver via JVP + autograd VJP."""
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
def expected_q_per_critic(critic, obs, alpha, beta, action_mid, action_half, n_samples):
    """Monte Carlo E_{a ~ Beta(alpha, beta)}[Q_k(s, a)] returning shape (K, B)."""
    M = n_samples
    B = obs.shape[0]
    u = Beta(alpha, beta).sample((M,))
    act = action_mid + action_half * (2.0 * u - 1.0)
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, act.shape[-1])
    q_k = critic.q_values(obs_rep, act_rep).view(critic.num_critics, M, B)
    return q_k.mean(dim=1)


@torch.no_grad()
def expected_q_objective(critic, obs, alpha, beta, action_mid, action_half, n_samples, sigma_coef=0.0):
    """CRN-compatible E[Q_mean + sigma_coef * sigma_Q] using Beta.rsample() (same RNG stream as grad!)."""
    M = n_samples
    B = obs.shape[0]
    u = Beta(alpha, beta).rsample((M,))
    act = action_mid + action_half * (2.0 * u - 1.0)
    obs_rep = obs.unsqueeze(0).expand(M, -1, -1).reshape(M * B, obs.shape[-1])
    act_rep = act.reshape(M * B, act.shape[-1])
    q_k = critic.q_values(obs_rep, act_rep).view(critic.num_critics, M, B)
    q_mean, sigma_q = _ensemble_mean_and_sigma(q_k)
    return (q_mean + sigma_coef * sigma_q).mean()


def run_quadratic_peak_line_search(
    params,
    d_dir,
    alpha0,
    delta_kl,
    dist_old,
    eval_fn,
    f_before,
    slope_0,
    line_search_steps,
    quad_ls,
    device,
    ls_rng_state,
):
    """CRN backtracking line search with 1-D Quadratic-Peak Curvature Interpolation."""
    old_params = [p.data.clone() for p in params]
    best_step = 0.0
    best_kl = dist_old.concentration0.new_zeros(())
    best_gain = dist_old.concentration0.new_zeros(())
    accepted = 0.0

    def _try_step(step_size):
        for p, p0, di in zip(params, old_params, d_dir):
            p.data.copy_(p0 + step_size * di)
        torch.cuda.set_rng_state(ls_rng_state, device)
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
            # Quadratic-peak interpolation if curving past half-way on the concave ridge!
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
                        # Restore best_step = s_try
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
    args.batch_size = int(args.num_envs * args.num_steps)
    args.num_minibatches = args.batch_size // args.minibatch_size
    if not torch.cuda.is_available() or not args.cuda:
        raise RuntimeError("LTW-Q-Beta v6 requires CUDA")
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
        print(f"[ltw_qbeta_v6] Warning: {args.env_id} is outside native tasks {sorted(NATIVE_TASKS)}")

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
        ).to(device)
        critic_bar.load_state_dict(agent.critic.state_dict())
        for p in critic_bar.parameters():
            p.requires_grad_(False)

        actor_mode_params = list(agent.actor_mode.parameters())
        actor_prec_params = list(agent.actor_prec.parameters())
        critic_params = list(agent.critic.parameters())
        critic_optimizer = optim.AdamW(
            critic_params, lr=args.critic_lr, eps=1e-5, weight_decay=args.critic_weight_decay
        )

        # Precompute fold weights & OOF indices (100% strictly on-policy)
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
            oof_critic_idx = torch.empty((args.num_steps, args.num_envs), dtype=torch.long, device=device)
            oof_critic_idx[:, :half] = 1
            oof_critic_idx[:, half:] = 0
        else:
            # K == 4 strict quarter-holdout: each critic trains on 12/16 (75%) envs, 0% on its held-out 4!
            oof_critic_idx = torch.empty((args.num_steps, args.num_envs), dtype=torch.long, device=device)
            for e in range(args.num_envs):
                held = e % 4
                oof_critic_idx[:, e] = held
                for k in range(4):
                    fold_w_tn[k, :, e] = 0.0 if (k == held) else (4.0 / 3.0)
        b_fold_w = fold_w_tn.reshape(K, args.batch_size)
        b_oof_idx = oof_critic_idx.reshape(args.batch_size)
        b_arange = torch.arange(args.batch_size, device=device)

        obs_shape = envs.single_observation_space.shape
        act_dim = agent.action_dim
        host_actor_mode = make_host_mirror(agent.actor_mode, args.num_envs)
        host_actor_prec = make_host_mirror(agent.actor_prec, args.num_envs)
        rng = np.random.default_rng(args.seed)
        act_low_np = agent.action_low.cpu().numpy()
        act_span_np = (agent.action_high - agent.action_low).cpu().numpy()
        zm_bound = agent.zm_bound
        zc_min = agent.zc_min
        zc_span = agent.zc_span

        def act(observations):
            raw_m = host_actor_mode(observations)
            zm = (zm_bound * np.tanh(raw_m / zm_bound)).astype(np.float32)
            raw_c = host_actor_prec(observations)
            sig_c = 1.0 / (1.0 + np.exp(-np.clip(raw_c, -20.0, 20.0)))
            zc = (zc_min + zc_span * sig_c).astype(np.float32)
            p = 1.0 / (1.0 + np.exp(-np.clip(zm, -20.0, 20.0)))
            nu = np.exp(zc)
            S = 1.0 + 2.0 * np.cosh(zm) + nu
            alpha = np.maximum(p * S, 1.0001).astype(np.float32)
            beta = np.maximum((1.0 - p) * S, 1.0001).astype(np.float32)
            native = np.clip(rng.beta(alpha, beta).astype(np.float32), 1e-6, 1.0 - 1e-6)
            action = (act_low_np + act_span_np * native).astype(np.float32)
            if not np.isfinite(action).all():
                raise FloatingPointError("LTW-Q-Beta v6 policy produced nonfinite actions")
            return action.reshape((args.num_envs,) + agent.action_shape), native

        fields = {"observations": obs_shape, "actions": (act_dim,)}
        if args.w_res > 0.0:
            fields["natives"] = (act_dim,)
        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields=fields,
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

        host_actor_mode.refresh()
        host_actor_prec.refresh()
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
        mom_m = None
        rho_ema = 0.0

        for iteration in range(1, args.num_iterations + 1):
            progress = (iteration - 1.0) / args.num_iterations
            lr_scale = (
                args.lr_floor_frac + (1.0 - args.lr_floor_frac) * (1.0 - progress)
                if args.anneal_lr
                else 1.0
            )
            cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
            delta_mu_base = args.delta_mu_end + (args.delta_mu_start - args.delta_mu_end) * cos_w
            if args.adaptive_delta:
                delta_mu = delta_mu_base * max(0.55, min(1.35, 1.0 + 1.5 * rho_ema))
            else:
                delta_mu = delta_mu_base
            delta_prec = args.delta_prec_end + (args.delta_prec_start - args.delta_prec_end) * cos_w

            if args.beta_r > 0.0 and args.beta_r_decay_tail > 0.0 and progress > (1.0 - args.beta_r_decay_tail):
                tail_frac = (1.0 - progress) / args.beta_r_decay_tail
                beta_r_cur = args.beta_r * max(0.0, tail_frac)
            else:
                beta_r_cur = args.beta_r

            critic_optimizer.param_groups[0]["lr"] = lr_scale * args.critic_lr

            bootstraps.reset()
            host_actor_mode.refresh()
            host_actor_prec.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    host_action, native_step = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    push_kw = dict(
                        observations=obs_step,
                        actions=host_action.reshape(args.num_envs, act_dim),
                    )
                    if args.w_res > 0.0:
                        push_kw["natives"] = native_step
                    transfer.push(step, reward, terms, truncs, **push_kw)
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

            # Stage 1: Strictly On-Policy Expected-SARSA(lambda) Q-Targets on D_i!
            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                obs_tn = batch.fields["observations"]
                act_tn = batch.fields["actions"]
                b_obs = obs_tn.flatten(0, 1)
                b_act = act_tn.flatten(0, 1)

                zm_old = agent.get_zm(b_obs)
                zc_old = agent.get_zc(b_obs)
                a_old, b_old, _, _, _ = _log_mo_beta_params(zm_old, zc_old)

                q_bar_sa_k = critic_bar.q_values(b_obs, b_act)  # (K, B)
                v_bar_k = expected_q_per_critic(
                    critic_bar, b_obs, a_old, b_old, agent.action_mid, agent.action_half, args.v_mc_samples
                )  # (K, B)

                tail_obs = transfer.observation(next_obs_np)
                ta, tb, _, _, _ = agent.beta_params(tail_obs)
                tail_v_k = expected_q_per_critic(
                    critic_bar, tail_obs, ta, tb, agent.action_mid, agent.action_half, args.v_mc_samples
                )  # (K, E)

                trunc_v_k = torch.zeros((K, args.num_steps, args.num_envs), device=device)
                if len(bootstraps) > 0:
                    t_obs, flat_slots = bootstraps.entries(device)
                    tra, trb, _, _, _ = agent.beta_params(t_obs)
                    tv_k = expected_q_per_critic(
                        critic_bar, t_obs, tra, trb, agent.action_mid, agent.action_half, args.v_mc_samples
                    )  # (K, n_trunc)
                    for k in range(K):
                        trunc_v_k[k].view(-1).index_copy_(0, flat_slots, tv_k[k])

                nt_tn = 1.0 - batch.terminations
                trace_nb_tn = 1.0 - torch.maximum(batch.terminations, batch.truncations)
                disc_tn = (args.gamma * args.q_lambda) * trace_nb_tn

                if args.independent_targets:
                    b_q_targ_k = torch.empty((K, args.batch_size), device=device)
                    b_a_targ_k = torch.empty((K, args.batch_size), device=device)
                    for k in range(K):
                        q_sa_tn = q_bar_sa_k[k].view(args.num_steps, args.num_envs)
                        v_tn = v_bar_k[k].view(args.num_steps, args.num_envs)
                        nv_tn = torch.empty_like(v_tn)
                        nv_tn[:-1] = v_tn[1:]
                        nv_tn[-1] = tail_v_k[k]
                        nv_tn = torch.where(batch.truncations > 0.5, trunc_v_k[k], nv_tn)
                        dq_tn = batch.rewards + args.gamma * nt_tn * nv_tn - q_sa_tn
                        aq_tn = reverse_linear_scan(dq_tn, disc_tn)
                        qt_tn = q_sa_tn + aq_tn
                        b_q_targ_k[k] = qt_tn.flatten()
                        b_a_targ_k[k] = (qt_tn - v_tn).flatten()
                else:
                    q_sa_mean_tn = q_bar_sa_k.mean(dim=0).view(args.num_steps, args.num_envs)
                    v_mean_tn = v_bar_k.mean(dim=0).view(args.num_steps, args.num_envs)
                    nv_tn = torch.empty_like(v_mean_tn)
                    nv_tn[:-1] = v_mean_tn[1:]
                    nv_tn[-1] = tail_v_k.mean(dim=0)
                    nv_tn = torch.where(batch.truncations > 0.5, trunc_v_k.mean(dim=0), nv_tn)
                    dq_tn = batch.rewards + args.gamma * nt_tn * nv_tn - q_sa_mean_tn
                    aq_tn = reverse_linear_scan(dq_tn, disc_tn)
                    qt_flat = (q_sa_mean_tn + aq_tn).flatten()
                    at_flat = (q_sa_mean_tn + aq_tn - v_mean_tn).flatten()
                    b_q_targ_k = qt_flat.unsqueeze(0).expand(K, -1).contiguous()
                    b_a_targ_k = at_flat.unsqueeze(0).expand(K, -1).contiguous()

                # Winsorized standardized advantage targets for orthogonal L_adv(psi)
                std_a_k = b_a_targ_k.std(dim=1).clamp(min=1e-4)
                inv_std_a_k = 1.0 / std_a_k
                b_a_targ_n_k = (b_a_targ_k * inv_std_a_k.unsqueeze(1)).clamp(-6.0, 6.0)

                q_bar_mean, q_bar_sigma = _ensemble_mean_and_sigma(q_bar_sa_k)
                ev_q = explained_variance(q_bar_mean, b_q_targ_k.mean(dim=0))
                q_epistemic_std = q_bar_sigma.mean()

            # Stage 2: Strictly On-Policy Ensemble HL-Gauss + Orthogonal L_adv(psi) Critic Training!
            with timer.span("update"):
                hl_loss_last = b_obs.new_zeros(())
                adv_loss_last = b_obs.new_zeros(())
                for _ in range(args.critic_epochs):
                    for idx in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.w_adv > 0.0:
                            u_ref = Beta(a_old[idx], b_old[idx]).sample((args.adv_mc_samples,))
                            act_ref = agent.action_mid + agent.action_half * (2.0 * u_ref - 1.0)
                        else:
                            act_ref = None
                        closs, hl_l, adv_l = agent.critic.hl_gauss_and_adv_loss(
                            b_obs[idx],
                            b_act[idx],
                            b_q_targ_k[:, idx],
                            b_fold_w[:, idx],
                            w_adv=args.w_adv,
                            act_ref=act_ref,
                            a_targ_n_k=b_a_targ_n_k[:, idx],
                            inv_std_a_k=inv_std_a_k,
                        )
                        critic_optimizer.zero_grad(set_to_none=True)
                        closs.backward()
                        nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                        critic_optimizer.step()
                        hl_loss_last = hl_l
                        adv_loss_last = adv_l

                # Stage 3: Dual Exact FP64 Beta Fisher CG-NPG + Quadratic-Peak Line Search
                kl_mu_real = b_obs.new_zeros(())
                q_gain = b_obs.new_zeros(())
                ls_accepted_m = 0.0
                ls_ratio_m = 0.0
                kl_prec_real = b_obs.new_zeros(())
                w_prec_gain = b_obs.new_zeros(())
                ls_accepted_c = 0.0
                ls_ratio_c = 0.0
                grad_fold_cos = b_obs.new_zeros(())
                rho_persist = b_obs.new_zeros(())
                snr_q = b_obs.new_zeros(())
                res_cos = b_obs.new_zeros(())

                if iteration > 1:
                    for p in critic_params:
                        p.requires_grad_(False)

                    # ---- Stage 3a: Mode (phi_m) maximizing J_LCB (+ optional OOF Double-Robust residual) ----
                    with torch.no_grad():
                        I_mm, _ = _log_mo_beta_fisher_mm_cc(zm_old, zc_old)

                    zm_var = agent.get_zm(b_obs)
                    a_p, b_p, _, _, _ = _log_mo_beta_params(zm_var, zc_old)
                    M = args.actor_mc_samples
                    act_rs = agent.rsample_action(a_p, b_p, n_samples=M)
                    o_rep = b_obs.unsqueeze(0).expand(M, -1, -1).reshape(M * args.batch_size, agent.obs_dim)
                    a_rep = act_rs.reshape(M * args.batch_size, act_dim)
                    q_k_rep = agent.critic.q_values(o_rep, a_rep).view(K, M, args.batch_size)
                    q_mean_rep, sigma_q_rep = _ensemble_mean_and_sigma(q_k_rep)
                    q_lcb_s = (q_mean_rep - args.kappa_lcb * sigma_q_rep).mean(dim=0)

                    # Diagnostics from critic 0 vs critic 1 (or halves for K=4)
                    q0_s = q_k_rep[0].mean(dim=0)
                    q1_s = q_k_rep[1].mean(dim=0)
                    g_zm_0 = torch.autograd.grad(q0_s.sum(), zm_var, retain_graph=True)[0].detach()
                    g_zm_1 = torch.autograd.grad(q1_s.sum(), zm_var, retain_graph=True)[0].detach()
                    g_mode_path = torch.autograd.grad(q_lcb_s.mean(), actor_mode_params)

                    if args.w_res > 0.0:
                        with torch.no_grad():
                            q_fresh_k = agent.critic.q_values(b_obs, b_act)
                            q_oof = q_fresh_k[b_oof_idx, b_arange]
                            q_targ_oof = b_q_targ_k[b_oof_idx, b_arange]
                            e_oof = q_targ_oof - q_oof
                            e_oof = e_oof - e_oof.mean()
                            e_std = e_oof.std().clamp(min=1e-4)
                            e_oof = e_oof.clamp(-6.0 * e_std, 6.0 * e_std)
                        b_nat = batch.fields["natives"].flatten(0, 1).clamp(1e-6, 1.0 - 1e-6)
                        zm_res = agent.get_zm(b_obs)
                        a_r, b_r, _, _, _ = _log_mo_beta_params(zm_res, zc_old)
                        logp_res = Beta(a_r, b_r).log_prob(b_nat).sum(dim=-1)
                        g_mode_res = torch.autograd.grad((e_oof * logp_res).mean(), actor_mode_params)
                        with torch.no_grad():
                            res_cos = _flat_dot(g_mode_path, g_mode_res) / (
                                torch.sqrt(_flat_dot(g_mode_path, g_mode_path) * _flat_dot(g_mode_res, g_mode_res) + 1e-12)
                            )
                        g_mode_all = tuple(gp + args.w_res * gr for gp, gr in zip(g_mode_path, g_mode_res))
                    else:
                        g_mode_all = g_mode_path

                    mode_fn = lambda params: _functional_actor_mode(b_obs, params, zm_bound)
                    d_nat_m = solve_fisher_cg(
                        mode_fn, I_mm, actor_mode_params, g_mode_all, args.cg_iters, args.cg_damping, args.batch_size
                    )

                    p_m_det = tuple(p.detach() for p in actor_mode_params)
                    with torch.no_grad():
                        cross_prod = (g_zm_0 * g_zm_1) / (I_mm + 1e-6)
                        S_hat = F.relu(cross_prod.mean())
                        Total_hat = 0.5 * ((g_zm_0.pow(2) + g_zm_1.pow(2)) / (I_mm + 1e-6)).mean()
                        N_hat = (0.5 * (Total_hat - S_hat)).clamp(min=1e-8)
                        snr_q = S_hat / N_hat
                        grad_fold_cos = (g_zm_0 * g_zm_1).sum() / (
                            torch.sqrt(g_zm_0.pow(2).sum() * g_zm_1.pow(2).sum() + 1e-12)
                        )

                        _, dzm_raw = torch.func.jvp(mode_fn, (p_m_det,), (d_nat_m,))
                        d_F_d_raw = (I_mm * dzm_raw.pow(2)).sum(dim=-1).mean()
                        if prev_d_nat_m is not None:
                            _, dzm_prev = torch.func.jvp(mode_fn, (p_m_det,), (prev_d_nat_m,))
                            f_p0 = (I_mm * dzm_prev * dzm_raw).sum(dim=-1).mean()
                            f_pp = (I_mm * dzm_prev.pow(2)).sum(dim=-1).mean()
                            rho_persist = f_p0 / (torch.sqrt(f_pp * d_F_d_raw + 1e-12) + 1e-12)
                            rho_ema = 0.85 * rho_ema + 0.15 * float(rho_persist)
                        prev_d_nat_m = tuple(d.detach().clone() for d in d_nat_m)

                        # Optional Restarted Fisher Momentum (O'Donoghue-Candes restart if g^T m <= 0)
                        if args.mom_beta > 0.0:
                            if mom_m is None or float(_flat_dot(g_mode_all, mom_m)) <= 0.0:
                                mom_m = tuple(d.clone() for d in d_nat_m)
                            else:
                                mb_c = args.mom_beta
                                mom_m = tuple(mb_c * m + (1.0 - mb_c) * d for m, d in zip(mom_m, d_nat_m))
                            d_dir_m = mom_m
                            _, dzm_dir = torch.func.jvp(mode_fn, (p_m_det,), (d_dir_m,))
                            d_F_d_m = (I_mm * dzm_dir.pow(2)).sum(dim=-1).mean()
                        else:
                            d_dir_m = d_nat_m
                            d_F_d_m = d_F_d_raw

                        g_dot_d_m = _flat_dot(g_mode_path, d_dir_m)
                        if float(g_dot_d_m) > 1e-12 and float(d_F_d_m) > 1e-12:
                            alpha0_m = math.sqrt(2.0 * delta_mu / (float(d_F_d_m) + 1e-12))
                            ls_rng_m = torch.cuda.get_rng_state(device)
                            q_before = expected_q_objective(
                                agent.critic,
                                b_obs,
                                a_old,
                                b_old,
                                agent.action_mid,
                                agent.action_half,
                                M,
                                sigma_coef=-args.kappa_lcb,
                            )
                            dist_old_m = Beta(a_old, b_old)

                            def _eval_mode():
                                zm_c = agent.get_zm(b_obs)
                                ac, bc, _, _, _ = _log_mo_beta_params(zm_c, zc_old)
                                kl_c = kl_divergence(dist_old_m, Beta(ac, bc)).sum(dim=-1).mean()
                                q_c = expected_q_objective(
                                    agent.critic,
                                    b_obs,
                                    ac,
                                    bc,
                                    agent.action_mid,
                                    agent.action_half,
                                    M,
                                    sigma_coef=-args.kappa_lcb,
                                )
                                return kl_c, q_c

                            kl_mu_real, q_gain, ls_accepted_m, ls_ratio_m = run_quadratic_peak_line_search(
                                actor_mode_params,
                                d_dir_m,
                                alpha0_m,
                                delta_mu,
                                dist_old_m,
                                _eval_mode,
                                q_before,
                                g_dot_d_m,
                                args.line_search_steps,
                                args.quad_ls,
                                device,
                                ls_rng_m,
                            )

                    # ---- Stage 3b: Log-Precision (phi_c) maximizing W_spread = E[Q_mean + beta_R * sigma_Q] ----
                    if delta_prec > 0.0:
                        with torch.no_grad():
                            zm_new = agent.get_zm(b_obs).detach()
                            _, I_cc = _log_mo_beta_fisher_mm_cc(zm_new, zc_old)
                            a_mnew, b_mnew, _, _, _ = _log_mo_beta_params(zm_new, zc_old)

                        zc_var = agent.get_zc(b_obs)
                        a_pc, b_pc, _, _, _ = _log_mo_beta_params(zm_new, zc_var)
                        act_rs_c = agent.rsample_action(a_pc, b_pc, n_samples=M)
                        a_rep_c = act_rs_c.reshape(M * args.batch_size, act_dim)
                        q_kc_rep = agent.critic.q_values(o_rep, a_rep_c).view(K, M, args.batch_size)
                        qm_c, sq_c = _ensemble_mean_and_sigma(q_kc_rep)
                        w_spread_obj = (qm_c + beta_r_cur * sq_c).mean()
                        g_prec = torch.autograd.grad(w_spread_obj, actor_prec_params)

                        prec_fn = lambda params: _functional_actor_prec(b_obs, params, zc_min, zc_span)
                        d_nat_c = solve_fisher_cg(
                            prec_fn, I_cc, actor_prec_params, g_prec, args.cg_iters, args.cg_damping, args.batch_size
                        )

                        p_c_det = tuple(p.detach() for p in actor_prec_params)
                        with torch.no_grad():
                            _, dzc_dir = torch.func.jvp(prec_fn, (p_c_det,), (d_nat_c,))
                            d_F_d_c = (I_cc * dzc_dir.pow(2)).sum(dim=-1).mean()
                            g_dot_d_c = _flat_dot(g_prec, d_nat_c)
                            if float(g_dot_d_c) > 1e-12 and float(d_F_d_c) > 1e-12:
                                alpha0_c = math.sqrt(2.0 * delta_prec / (float(d_F_d_c) + 1e-12))
                                ls_rng_c = torch.cuda.get_rng_state(device)
                                w_before = expected_q_objective(
                                    agent.critic,
                                    b_obs,
                                    a_mnew,
                                    b_mnew,
                                    agent.action_mid,
                                    agent.action_half,
                                    M,
                                    sigma_coef=beta_r_cur,
                                )
                                dist_old_c = Beta(a_mnew, b_mnew)

                                def _eval_prec():
                                    zc_c = agent.get_zc(b_obs)
                                    ac, bc, _, _, _ = _log_mo_beta_params(zm_new, zc_c)
                                    kl_c = kl_divergence(dist_old_c, Beta(ac, bc)).sum(dim=-1).mean()
                                    w_c = expected_q_objective(
                                        agent.critic,
                                        b_obs,
                                        ac,
                                        bc,
                                        agent.action_mid,
                                        agent.action_half,
                                        M,
                                        sigma_coef=beta_r_cur,
                                    )
                                    return kl_c, w_c

                                kl_prec_real, w_prec_gain, ls_accepted_c, ls_ratio_c = run_quadratic_peak_line_search(
                                    actor_prec_params,
                                    d_nat_c,
                                    alpha0_c,
                                    delta_prec,
                                    dist_old_c,
                                    _eval_prec,
                                    w_before,
                                    g_dot_d_c,
                                    args.line_search_steps,
                                    args.quad_ls,
                                    device,
                                    ls_rng_c,
                                )

                    for p in critic_params:
                        p.requires_grad_(True)

                with torch.no_grad():
                    tau = 1.0 if iteration == 1 else args.target_tau
                    for pb, p in zip(critic_bar.parameters(), critic_params):
                        pb.data.lerp_(p.data, tau)

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                with torch.no_grad():
                    zm_now = agent.get_zm(b_obs)
                    zc_now = agent.get_zc(b_obs)
                    an, bn, Sn, pn, nun = _log_mo_beta_params(zm_now, zc_now)
                    mu_now = 2.0 * pn - 1.0
                    std_now = 2.0 * torch.sqrt((pn * (1.0 - pn)) / (Sn + 1.0))
                    ent_now = Beta(an, bn).entropy().sum(dim=-1).mean()
                    torque_sat_frac = (mu_now.abs() > 0.90).float().mean()
                    interior_mask = mu_now.abs() < 0.70
                    interior_std = std_now[interior_mask].mean() if interior_mask.any() else std_now.mean()

                logged = gather_metrics(
                    {
                        "losses/value_loss": hl_loss_last,
                        "losses/adv_loss": adv_loss_last,
                        "losses/explained_variance": ev_q,
                        "losses/entropy": ent_now,
                        "losses/kl_mu": kl_mu_real,
                        "losses/kl_prec": kl_prec_real,
                        "ltw/q_gain": q_gain,
                        "ltw/w_prec_gain": w_prec_gain,
                        "ltw/q_epistemic_std": q_epistemic_std,
                        "ltw/grad_fold_cos": grad_fold_cos,
                        "ltw/rho_persist": rho_persist,
                        "ltw/snr_q": snr_q,
                        "ltw/res_cos": res_cos,
                        "ltw/S_mean": Sn.mean(),
                        "ltw/nu_mean": nun.mean(),
                        "ltw/zc_mean": zc_now.mean(),
                        "ltw/std_mean": std_now.mean(),
                        "ltw/interior_std": interior_std,
                        "ltw/torque_sat_frac": torque_sat_frac,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW-Q-Beta v6 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/delta_mu", delta_mu, global_step)
                writer.add_scalar("ltw/delta_prec", delta_prec, global_step)
                writer.add_scalar("ltw/beta_r", beta_r_cur, global_step)
                writer.add_scalar("ltw/ls_accepted_m", ls_accepted_m, global_step)
                writer.add_scalar("ltw/ls_ratio_m", ls_ratio_m, global_step)
                writer.add_scalar("ltw/ls_accepted_c", ls_accepted_c, global_step)
                writer.add_scalar("ltw/ls_ratio_c", ls_ratio_c, global_step)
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
