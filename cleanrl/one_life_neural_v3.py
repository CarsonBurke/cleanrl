"""Unpatched Every-Step Whole-Life Neural Agent on HalfCheetah-v4 (v3 = v2 + AstraBoxWrite box projection, no tanh).

Change from v2 (49026):
  Replace tanh(v) in ActorNet with un-squashed box projection m = clip(v, -1, 1) and exact outward-blocked
  gradient (AstraBoxWrite: a limit is part of the body, tanh is an artificial shape we put in):
    outward = ((v >= 1) & (g_m < 0)) | ((v <= -1) & (g_m > 0))
    g_v = where(outward, 0, g_m),   g_m = d loss_a / d m
  Outward pushes past +-1 are zero by the write itself (no post-hoc clamp on v), while inward pulls off a face
  pass at full unsquashed strength 1.0 instead of being crushed by 1 - tanh^2 (measured 0.030 on B ep 5 back).
  Also logs per-episode back-only diagnostics (|pitch| >= 1.57): back_frac, back_lim, back_act_std, back_body_rmse,
  plus raw v diagnostics (raw_v_rms, raw_v_max, frac_v_over_1).

OPEN HAND-SET CHOICES (identical to v2, named explicitly):
  - act_std = 0.1 (fresh Gaussian action variation each turn; declared temporary control)
  - learning rates & optimizers: lr_body=1e-3 (AdamW, wd=1e-4), lr_h=3e-4 (Adam betas=(0.0,0.999)),
    lr_rho=3e-3, lr_act=3e-4 (Adam), eps=1e-8, max_grad_norm=0.5
  - update counts & batch size per turn: u_body=8, u_h=4, u_act=4 (Arm B budget), batch_size=256
  - network widths, init & norms: body 23->256->256->256->18, value 17->256->256->1, actor 17->128->128->6
    (LayerNorm + SiLU, hidden orthogonal_(sqrt(2)), body/value zero_last=True, actor last_gain=0.05,
    online Welford min_std=1e-2, input z-score clamp [-10, 10])
"""
import math
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = "one_life_neural_v3"
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 20000
    act_std: float = 0.1
    batch_size: int = 256
    u_body: int = 8
    u_h: int = 4
    u_act: int = 4
    lr_body: float = 1e-3
    wd_body: float = 1e-4
    lr_h: float = 3e-4
    lr_rho: float = 3e-3
    lr_act: float = 3e-4
    max_grad_norm: float = 0.5
    body_width: int = 256
    h_width: int = 256
    act_width: int = 128
    box_actor: bool = True
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    save_dir: str = "/var/tmp/oab/neon/one_life_neural_v3"


def make_mlp(d_in: int, widths: tuple[int, ...], d_out: int, zero_last: bool = False, last_gain: float = 1.0):
    layers: list[nn.Module] = []
    prev = d_in
    for w in widths:
        lin = nn.Linear(prev, w)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.extend([lin, nn.LayerNorm(w), nn.SiLU()])
        prev = w
    out = nn.Linear(prev, d_out)
    if zero_last:
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
    else:
        nn.init.orthogonal_(out.weight, gain=last_gain)
        nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class BodyNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim + act_dim, (width, width, width), obs_dim + 1, zero_last=True)

    def forward_norm(self, s: torch.Tensor, a: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        s_n = ((s - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return self.net(torch.cat([s_n, a], dim=-1))

    def predict(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        y_mean: torch.Tensor,
        y_std: torch.Tensor,
    ):
        y_n = self.forward_norm(s, a, obs_mean, obs_std)
        y = y_n * y_std + y_mean
        return y[..., -1], s + y[..., :-1]


class ValueNet(nn.Module):
    def __init__(self, obs_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim, (width, width), 1, zero_last=True)

    def forward(self, s: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        s_n = ((s - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return self.net(s_n)[..., 0]


class BoxActorNet(nn.Module):
    """Un-squashed raw actor v = net(s), mean command m = clip(v, -1, 1) (no tanh)."""

    def __init__(self, obs_dim: int, act_dim: int, width: int):
        super().__init__()
        self.net = make_mlp(obs_dim, (width, width), act_dim, zero_last=False, last_gain=0.05)

    def raw(self, s: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        s_n = ((s - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return self.net(s_n)

    def forward(self, s: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        return self.raw(s, obs_mean, obs_std).clamp(-1.0, 1.0)


class TensorAdamState:
    """Graph-capturable Adam/AdamW state (pre-allocated tensors, zero dict mutations, zero .item())."""

    def __init__(self, params: list[nn.Parameter], lr: float, beta1: float, beta2: float, wd: float = 0.0):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.wd = wd
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.step = torch.zeros((), device=params[0].device, dtype=torch.float32)

    def apply(self, grads: tuple[torch.Tensor, ...], max_grad_norm: float) -> torch.Tensor:
        with torch.no_grad():
            total_sq = torch.zeros((), device=self.step.device, dtype=torch.float32)
            for g in grads:
                total_sq = total_sq + g.square().sum()
            gnorm = total_sq.sqrt()
            clip = (max_grad_norm / (gnorm + 1e-6)).clamp(max=1.0)
            self.step.add_(1.0)
            bc1 = (1.0 - self.beta1 ** self.step) if self.beta1 > 0.0 else 1.0
            bc2 = 1.0 - self.beta2 ** self.step
            step_size = self.lr / bc1
            inv_sqrt_bc2 = bc2.rsqrt()
            for p, m, v, g in zip(self.params, self.m, self.v, grads):
                gc = g * clip
                if self.wd != 0.0:
                    p.mul_(1.0 - self.lr * self.wd)
                if self.beta1 > 0.0:
                    m.mul_(self.beta1).add_(gc, alpha=1.0 - self.beta1)
                    m_use = m
                else:
                    m_use = gc
                v.mul_(self.beta2).addcmul_(gc, gc, value=1.0 - self.beta2)
                denom = v.sqrt() * inv_sqrt_bc2 + 1e-8
                p.addcdiv_(m_use, denom, value=-step_size)
            return gnorm


class GpuRunningStats:
    """Exact online Welford mean/std on GPU (float64 accumulators -> float32 view), zero host sync."""

    def __init__(self, dim: int, device: torch.device, min_std: float = 1e-2):
        self.min_std = min_std
        self.n = torch.zeros((), device=device, dtype=torch.float64)
        self.mean64 = torch.zeros(dim, device=device, dtype=torch.float64)
        self.m2_64 = torch.zeros(dim, device=device, dtype=torch.float64)
        self.mean_t = torch.zeros(dim, device=device, dtype=torch.float32)
        self.std_t = torch.ones(dim, device=device, dtype=torch.float32)

    def update(self, x: torch.Tensor):
        with torch.no_grad():
            x64 = x.double()
            self.n.add_(1.0)
            delta = x64 - self.mean64
            self.mean64.add_(delta / self.n)
            self.m2_64.add_(delta * (x64 - self.mean64))
            self.mean_t.copy_(self.mean64.float())
            denom = (self.n - 1.0).clamp(min=1.0)
            std = (self.m2_64 / denom).clamp(min=0.0).sqrt().clamp(min=self.min_std)
            std_use = torch.where(self.n >= 2.0, std, torch.ones_like(std))
            self.std_t.copy_(std_use.float())


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("HalfCheetah-v4 only (no early termination; buf_sn bootstraps every physical step)")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    assert obs_dim == 17 and act_dim == 6

    run_name = f"{args.env_id}__{args.exp_name}__s{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    ckpt_dir = f"{args.save_dir}_s{args.seed}_std{args.act_std}"
    os.makedirs(ckpt_dir, exist_ok=True)
    audit_eps = {2, 5, 10, 15, 19, 29, 39, 49}

    body = BodyNet(obs_dim, act_dim, args.body_width).to(device)
    value = ValueNet(obs_dim, args.h_width).to(device)
    actor = BoxActorNet(obs_dim, act_dim, args.act_width).to(device)

    body_params = list(body.parameters())
    value_params = list(value.parameters())
    actor_params = list(actor.parameters())

    opt_body = TensorAdamState(body_params, lr=args.lr_body, beta1=0.9, beta2=0.999, wd=args.wd_body)
    opt_h = TensorAdamState(value_params, lr=args.lr_h, beta1=0.0, beta2=0.999, wd=0.0)
    opt_act = TensorAdamState(actor_params, lr=args.lr_act, beta1=0.9, beta2=0.999, wd=0.0)

    rho = torch.zeros((), device=device, dtype=torch.float32)
    obs_stats = GpuRunningStats(obs_dim, device)
    y_stats = GpuRunningStats(obs_dim + 1, device)

    T = args.total_timesteps
    buf_s = torch.empty((T, obs_dim), device=device, dtype=torch.float32)
    buf_a = torch.empty((T, act_dim), device=device, dtype=torch.float32)
    buf_r = torch.empty((T,), device=device, dtype=torch.float32)
    buf_sn = torch.empty((T, obs_dim), device=device, dtype=torch.float32)
    buf_y = torch.empty((T, obs_dim + 1), device=device, dtype=torch.float32)
    # Causal per-step unseen body squared error (17-dim state delta mean sq) for back vs upright breakdown
    buf_unseen_mse = torch.zeros((T,), device=device, dtype=torch.float32)

    ep_acc = torch.zeros(13, device=device, dtype=torch.float64)

    def turn_update(
        s_t: torch.Tensor,
        a_t: torch.Tensor,
        r_t: torch.Tensor,
        sn_t: torch.Tensor,
        y_t: torch.Tensor,
        slot: torch.Tensor,
        has_prev: torch.Tensor,
        idx_body: torch.Tensor,
        idx_h: torch.Tensor,
        idx_act: torch.Tensor,
        eps_h: torch.Tensor,
        eps_act: torch.Tensor,
        eps_new: torch.Tensor,
    ):
        # 0. Causal unseen-row body error AND newest-row TD miss BEFORE updating on step t
        with torch.no_grad():
            om0, osd0 = obs_stats.mean_t, obs_stats.std_t
            ym0, ysd0 = y_stats.mean_t, y_stats.std_t
            pred_n0 = body.forward_norm(s_t[None], a_t[None], om0, osd0)
            pred_y0 = (pred_n0 * ysd0 + ym0)[0]
            err0 = pred_y0 - y_t
            unseen_d = err0[:-1].square().sum() * has_prev
            unseen_r = err0[-1].square() * has_prev
            buf_unseen_mse.index_copy_(0, slot, (unseen_d / obs_dim)[None])

            h_s0 = value(s_t[None], om0, osd0)[0]
            h_sn0 = value(sn_t[None], om0, osd0)[0]
            raw_miss = (r_t + h_sn0 - h_s0 - rho) * has_prev
            ap0 = (actor(s_t[None], om0, osd0) + eps_new[None]).clamp(-1.0, 1.0)
            rm0, fm0 = body.predict(s_t[None], ap0, om0, osd0, ym0, ysd0)
            ra0, fa0 = body.predict(s_t[None], a_t[None], om0, osd0, ym0, ysd0)
            corr0 = (rm0[0] + value(fm0, om0, osd0)[0]) - (ra0[0] + value(fa0, om0, osd0)[0])
            corr_miss = raw_miss + corr0 * has_prev

            obs_stats.update(s_t)
            y_stats.update(y_t)
            buf_s.index_copy_(0, slot, s_t[None])
            buf_a.index_copy_(0, slot, a_t[None])
            buf_r.index_copy_(0, slot, r_t[None])
            buf_sn.index_copy_(0, slot, sn_t[None])
            buf_y.index_copy_(0, slot, y_t[None])

        om, osd = obs_stats.mean_t, obs_stats.std_t
        ym, ysd = y_stats.mean_t, y_stats.std_t

        # 1. Body updates
        dyn_mse_acc = torch.zeros((), device=device)
        rew_mse_acc = torch.zeros((), device=device)
        for u in range(args.u_body):
            ib = idx_body[u]
            sb, ab, yb = buf_s[ib], buf_a[ib], buf_y[ib]
            yn_tgt = (yb - ym) / ysd
            yn_pred = body.forward_norm(sb, ab, om, osd)
            err2 = (yn_pred - yn_tgt).square()
            grads_b = torch.autograd.grad(err2.mean(), body_params)
            opt_body.apply(grads_b, args.max_grad_norm)
            dyn_mse_acc = dyn_mse_acc + err2[:, :-1].mean().detach()
            rew_mse_acc = rew_mse_acc + err2[:, -1].mean().detach()

        # 2. Value h(s) + rho updates (scores played act a' = clip(clip(v) + eps), semi-gradient)
        td_rmse_acc = torch.zeros((), device=device)
        corr_rms_acc = torch.zeros((), device=device)
        h_std_acc = torch.zeros((), device=device)
        h_mean_acc = torch.zeros((), device=device)
        for u in range(args.u_h):
            ih = idx_h[u]
            sh, ah, rh, snh = buf_s[ih], buf_a[ih], buf_r[ih], buf_sn[ih]
            with torch.no_grad():
                ap_h = (actor(sh, om, osd) + eps_h[u]).clamp(-1.0, 1.0)
                rm, fm = body.predict(sh, ap_h, om, osd, ym, ysd)
                ra, fa = body.predict(sh, ah, om, osd, ym, ysd)
                h_sp = value(snh, om, osd)
                h_fm = value(fm, om, osd)
                h_fa = value(fa, om, osd)
                corr = (rm + h_fm) - (ra + h_fa)
            h_s = value(sh, om, osd)
            with torch.no_grad():
                h_bar = h_s.mean()
                delta = rh + h_sp + corr - rho - h_s
                target = h_s + delta - h_bar
                rho.add_(args.lr_rho * delta.mean())
            loss_h = 0.5 * (h_s - target).square().mean()
            grads_h = torch.autograd.grad(loss_h, value_params)
            opt_h.apply(grads_h, args.max_grad_norm)
            td_rmse_acc = td_rmse_acc + delta.square().mean().sqrt()
            corr_rms_acc = corr_rms_acc + corr.square().mean().sqrt()
            h_std_acc = h_std_acc + h_s.detach().std()
            h_mean_acc = h_mean_acc + h_bar

        # 3. Actor updates: exact outward-blocked box write on raw v (no tanh squash, zero outward drift)
        act_gnorm_acc = torch.zeros((), device=device)
        for u in range(args.u_act):
            ia = idx_act[u]
            sa = buf_s[ia]
            v_a = actor.raw(sa, om, osd)
            m_a = v_a.clamp(-1.0, 1.0).detach().requires_grad_(True)
            ap_a = (m_a + eps_act[u]).clamp(-1.0, 1.0)
            rm, fm = body.predict(sa, ap_a, om, osd, ym, ysd)
            loss_a = -(rm + value(fm, om, osd)).mean()
            (g_m,) = torch.autograd.grad(loss_a, (m_a,))
            v_det = v_a.detach()
            outward = ((v_det >= 1.0) & (g_m < 0.0)) | ((v_det <= -1.0) & (g_m > 0.0))
            g_v = torch.where(outward, torch.zeros_like(g_m), g_m)
            grads_a = torch.autograd.grad(v_a, actor_params, grad_outputs=g_v)
            gnorm = opt_act.apply(grads_a, args.max_grad_norm)
            act_gnorm_acc = act_gnorm_acc + gnorm

        with torch.no_grad():
            step_vec = torch.stack([
                dyn_mse_acc / args.u_body,
                rew_mse_acc / args.u_body,
                td_rmse_acc / args.u_h,
                corr_rms_acc / args.u_h,
                h_std_acc / args.u_h,
                h_mean_acc / args.u_h,
                act_gnorm_acc / args.u_act,
                unseen_d,
                unseen_r,
                raw_miss,
                raw_miss.square(),
                corr_miss,
                corr_miss.square(),
            ]).double()
            ep_acc.add_(step_vec)

    compiled_turn = torch.compile(turn_update, mode=args.compile_mode) if args.compile else turn_update

    def slope_split_diag(s_eval: torch.Tensor):
        om, osd = obs_stats.mean_t, obs_stats.std_t
        ym, ysd = y_stats.mean_t, y_stats.std_t
        with torch.no_grad():
            v0 = actor.raw(s_eval, om, osd)
            m0 = v0.clamp(-1.0, 1.0)
        a_v = m0.detach().clone().requires_grad_(True)
        rm, fm = body.predict(s_eval, a_v, om, osd, ym, ysd)
        g_pay = torch.autograd.grad(rm.sum(), a_v, retain_graph=True)[0].detach()
        g_h = torch.autograd.grad(value(fm, om, osd).sum(), a_v)[0].detach()
        rms_p = float(g_pay.square().mean().sqrt().item())
        rms_h = float(g_h.square().mean().sqrt().item())
        cos_ph = float(nn.functional.cosine_similarity(g_pay.flatten(), g_h.flatten(), dim=0).item()) if rms_p > 0 and rms_h > 0 else 0.0
        v_rms = float(v0.square().mean().sqrt().item())
        v_max = float(v0.abs().max().item())
        v_over = float((v0.abs() > 1.0).float().mean().item())
        return rms_p, rms_h, cos_ph, v_rms, v_max, v_over

    obs, _ = env.reset(seed=args.seed)
    timer = PhaseTimer()
    t0 = time.perf_counter()
    ep_ret, ep_len, ep_idx = 0.0, 0, 0
    ep_returns = []
    unseen_dyn_y2, unseen_rew_y2 = 0.0, 0.0
    unseen_dyn_ysum = np.zeros(obs_dim, dtype=np.float64)
    unseen_rew_ysum = 0.0
    at_limit_cnt = 0
    prev_ep_actor_state = None
    prev_ep_obs_norm = None
    rng_gpu = torch.Generator(device=device).manual_seed(args.seed + 100)

    B = args.batch_size
    s_in = torch.zeros(obs_dim, device=device, dtype=torch.float32)
    a_in = torch.zeros(act_dim, device=device, dtype=torch.float32)
    r_in = torch.zeros((), device=device, dtype=torch.float32)
    sn_in = torch.zeros(obs_dim, device=device, dtype=torch.float32)
    y_in = torch.zeros(obs_dim + 1, device=device, dtype=torch.float32)
    slot_in = torch.zeros(1, device=device, dtype=torch.long)
    has_prev_in = torch.zeros((), device=device, dtype=torch.float32)
    ib_in = torch.zeros((args.u_body, B), device=device, dtype=torch.long)
    ih_in = torch.zeros((args.u_h, B), device=device, dtype=torch.long)
    ia_in = torch.zeros((args.u_act, B), device=device, dtype=torch.long)
    eps_h_in = torch.zeros((args.u_h, B, act_dim), device=device, dtype=torch.float32)
    eps_a_in = torch.zeros((args.u_act, B, act_dim), device=device, dtype=torch.float32)
    eps_n_in = torch.zeros((act_dim,), device=device, dtype=torch.float32)

    print(
        f"== Starting {args.exp_name} (seed={args.seed}, T={T}, act_std={args.act_std}, box_actor=True, "
        f"u={args.u_body}/{args.u_h}/{args.u_act}, compile={args.compile}:{args.compile_mode}) ==",
        flush=True,
    )
    for t in range(T):
        with timer.span("env", use_cuda=False):
            s_in.copy_(torch.from_numpy(obs.astype(np.float32)), non_blocking=False)
            with torch.no_grad():
                m_t = actor(s_in[None], obs_stats.mean_t, obs_stats.std_t)[0]
                if args.act_std > 0.0:
                    a_t = (m_t + args.act_std * torch.randn(act_dim, device=device, generator=rng_gpu)).clamp(-1.0, 1.0)
                else:
                    a_t = m_t.clamp(-1.0, 1.0)
                a_in.copy_(a_t)
            a_np = a_in.cpu().numpy()
            if np.any(np.abs(a_np) >= 0.999):
                at_limit_cnt += int(np.sum(np.abs(a_np) >= 0.999))
            next_obs, rew, terminated, truncated, _ = env.step(a_np)
            done = terminated or truncated

        ds_np = next_obs - obs
        y_np = np.concatenate([ds_np, [rew]]).astype(np.float32)
        if t > 0:
            unseen_dyn_y2 += float(np.sum(ds_np.astype(np.float64) ** 2))
            unseen_rew_y2 += float(rew ** 2)
            unseen_dyn_ysum += ds_np.astype(np.float64)
            unseen_rew_ysum += float(rew)

        with timer.span("update", use_cuda=False):
            r_in.fill_(float(rew))
            sn_in.copy_(torch.from_numpy(next_obs.astype(np.float32)))
            y_in.copy_(torch.from_numpy(y_np))
            slot_in.fill_(t)
            has_prev_in.fill_(1.0 if t > 0 else 0.0)

            n_cur = t + 1
            torch.randint(0, n_cur, (args.u_body, B), device=device, generator=rng_gpu, out=ib_in)
            torch.randint(0, n_cur, (args.u_h, B), device=device, generator=rng_gpu, out=ih_in)
            torch.randint(0, n_cur, (args.u_act, B), device=device, generator=rng_gpu, out=ia_in)
            ib_in[:, 0] = t
            ih_in[:, 0] = t
            ia_in[:, 0] = t
            if args.act_std > 0.0:
                eps_h_in.normal_(0.0, args.act_std, generator=rng_gpu)
                eps_a_in.normal_(0.0, args.act_std, generator=rng_gpu)
                eps_n_in.normal_(0.0, args.act_std, generator=rng_gpu)
            torch.compiler.cudagraph_mark_step_begin()
            compiled_turn(s_in, a_in, r_in, sn_in, y_in, slot_in, has_prev_in, ib_in, ih_in, ia_in, eps_h_in, eps_a_in, eps_n_in)

        ep_ret += float(rew)
        ep_len += 1
        if done:
            writer.add_scalar("charts/episodic_return", ep_ret, t + 1)
            writer.add_scalar("charts/episodic_length", ep_len, t + 1)
            ep_returns.append(ep_ret)

            acc_np = ep_acc.cpu().numpy()
            ep_acc.zero_()
            m_avg = acc_np[:7] / ep_len
            n_un = max(ep_len - (1 if ep_idx == 0 else 0), 1)
            dyn_var = max(unseen_dyn_y2 / n_un - float(np.sum((unseen_dyn_ysum / n_un) ** 2)), 1e-12)
            rew_var = max(unseen_rew_y2 / n_un - (unseen_rew_ysum / n_un) ** 2, 1e-12)
            dyn_r2 = 1.0 - (acc_np[7] / n_un) / dyn_var
            rew_r2 = 1.0 - (acc_np[8] / n_un) / rew_var
            new_miss_mean = acc_np[9] / n_un
            new_miss_rms = math.sqrt(max(acc_np[10] / n_un, 0.0))
            new_cmiss_mean = acc_np[11] / n_un
            new_cmiss_rms = math.sqrt(max(acc_np[12] / n_un, 0.0))
            unseen_dyn_y2 = unseen_rew_y2 = unseen_rew_ysum = 0.0
            unseen_dyn_ysum[:] = 0.0

            ep_sl = slice(t + 1 - ep_len, t + 1)
            s_ep = buf_s[ep_sl]
            a_ep = buf_a[ep_sl]
            u_ep = buf_unseen_mse[ep_sl]
            bk_mask = s_ep[:, 1].abs() >= 1.57
            back_frac = float(bk_mask.float().mean().item())
            if bk_mask.any():
                a_bk = a_ep[bk_mask]
                back_lim = float((a_bk.abs() >= 0.999).float().mean().item())
                back_act_std = float(a_bk.std(dim=0, unbiased=False).mean().item())
                back_body_rmse = float(u_ep[bk_mask].mean().sqrt().item())
            else:
                back_lim, back_act_std, back_body_rmse = 0.0, 0.0, 0.0

            rms_pay, rms_h, cos_ph, v_rms, v_max, v_over = slope_split_diag(s_ep)
            rms_move = 0.0
            if prev_ep_actor_state is not None:
                with torch.no_grad():
                    m_now = actor(s_ep, obs_stats.mean_t, obs_stats.std_t)
                    tmp_actor = BoxActorNet(obs_dim, act_dim, args.act_width).to(device)
                    tmp_actor.load_state_dict(prev_ep_actor_state)
                    m_old = tmp_actor(s_ep, prev_ep_obs_norm[0], prev_ep_obs_norm[1])
                    rms_move = float((m_now - m_old).square().mean().sqrt().item())
            prev_ep_actor_state = {k: v.detach().clone() for k, v in actor.state_dict().items()}
            prev_ep_obs_norm = (obs_stats.mean_t.detach().clone(), obs_stats.std_t.detach().clone())
            frac_lim = at_limit_cnt / (ep_len * act_dim)
            at_limit_cnt = 0

            rho_val = float(rho.item())
            real_pay = ep_ret / ep_len
            sps = int((t + 1) / (time.perf_counter() - t0))
            writer.add_scalar("charts/SPS", sps, t + 1)
            writer.add_scalar("body/dyn_mse_norm", m_avg[0], t + 1)
            writer.add_scalar("body/rew_mse_norm", m_avg[1], t + 1)
            writer.add_scalar("body/unseen_dyn_r2", dyn_r2, t + 1)
            writer.add_scalar("body/unseen_rew_r2", rew_r2, t + 1)
            writer.add_scalar("value/td_rmse", m_avg[2], t + 1)
            writer.add_scalar("value/corr_term_rms", m_avg[3], t + 1)
            writer.add_scalar("value/std_h", m_avg[4], t + 1)
            writer.add_scalar("value/mean_h", m_avg[5], t + 1)
            writer.add_scalar("value/rho", rho_val, t + 1)
            writer.add_scalar("value/real_mean_pay", real_pay, t + 1)
            writer.add_scalar("value/new_miss_mean", new_miss_mean, t + 1)
            writer.add_scalar("value/new_miss_rms", new_miss_rms, t + 1)
            writer.add_scalar("value/new_cmiss_mean", new_cmiss_mean, t + 1)
            writer.add_scalar("value/new_cmiss_rms", new_cmiss_rms, t + 1)
            writer.add_scalar("actor/grad_norm", m_avg[6], t + 1)
            writer.add_scalar("actor/rms_move_1k", rms_move, t + 1)
            writer.add_scalar("actor/act_at_limit", frac_lim, t + 1)
            writer.add_scalar("actor/grad_pay_rms", rms_pay, t + 1)
            writer.add_scalar("actor/grad_h_rms", rms_h, t + 1)
            writer.add_scalar("actor/cos_pay_h", cos_ph, t + 1)
            writer.add_scalar("actor/raw_v_rms", v_rms, t + 1)
            writer.add_scalar("actor/raw_v_max", v_max, t + 1)
            writer.add_scalar("actor/frac_v_over_1", v_over, t + 1)
            writer.add_scalar("back/frac_ep", back_frac, t + 1)
            writer.add_scalar("back/frac_at_limit", back_lim, t + 1)
            writer.add_scalar("back/act_std", back_act_std, t + 1)
            writer.add_scalar("back/unseen_body_rmse", back_body_rmse, t + 1)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], t + 1)
            timer.reset()

            elapsed = time.perf_counter() - t0
            print(
                f"ep {ep_idx:2d} (t={t+1:5d}) | ret={ep_ret:+7.1f} | rho={rho_val:+.2f} (real {real_pay:+.2f}) "
                f"| std_h={m_avg[4]:5.2f} td={m_avg[2]:4.2f} miss=({new_miss_mean:+.2f},{new_miss_rms:4.2f}) corr={m_avg[3]:4.2f} "
                f"| bodyR2(d={dyn_r2:.3f},r={rew_r2:.3f}) | v(rms={v_rms:.2f},max={v_max:.2f},>1={v_over:.2f}) "
                f"| back({100*back_frac:4.1f}%,lim={back_lim:.2f},std={back_act_std:.2f},err={back_body_rmse:.2f}) "
                f"| {elapsed:.1f}s ({sps} SPS)",
                flush=True,
            )

            if ep_idx in audit_eps:
                torch.save(
                    {
                        "ep": ep_idx,
                        "step": t + 1,
                        "args": vars(args),
                        "actor": {k: v.cpu() for k, v in actor.state_dict().items()},
                        "value": {k: v.cpu() for k, v in value.state_dict().items()},
                        "body": {k: v.cpu() for k, v in body.state_dict().items()},
                        "rho": rho_val,
                        "obs_mean": obs_stats.mean_t.cpu(),
                        "obs_std": obs_stats.std_t.cpu(),
                        "y_mean": y_stats.mean_t.cpu(),
                        "y_std": y_stats.std_t.cpu(),
                    },
                    os.path.join(ckpt_dir, f"ckpt_ep{ep_idx:02d}.pt"),
                )

            ep_ret, ep_len = 0.0, 0
            ep_idx += 1
            obs, _ = env.reset()
        else:
            obs = next_obs

    torch.save(
        {
            "S": buf_s.cpu(),
            "A": buf_a.cpu(),
            "R": buf_r.cpu(),
            "Sn": buf_sn.cpu(),
            "ep_returns": ep_returns,
            "args": vars(args),
        },
        os.path.join(ckpt_dir, "life_rows.pt"),
    )
    mean_1_9 = float(np.mean(ep_returns[1:10])) if len(ep_returns) >= 10 else float("nan")
    mean_10_19 = float(np.mean(ep_returns[10:20])) if len(ep_returns) >= 20 else float("nan")
    print(
        f"\n== Summary ({args.exp_name}, seed={args.seed}, act_std={args.act_std}): "
        f"ep returns = {[round(x) for x in ep_returns]}\n"
        f"   mean eps 1..9 = {mean_1_9:+.1f} | mean eps 10..19 = {mean_10_19:+.1f} | "
        f"best ep = {max(ep_returns):+.1f} | total {time.perf_counter()-t0:.1f}s | saved to {ckpt_dir} ==",
        flush=True,
    )
    writer.close()
    env.close()


if __name__ == "__main__":
    main()
